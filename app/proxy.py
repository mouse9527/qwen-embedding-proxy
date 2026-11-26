"""OpenAI-compatible /v1/embeddings proxy that splits large batches for Model Studio (DashScope).

Model Studio's compatible-mode embeddings endpoint accepts at most 20 inputs per request and answers 400 above that.
Clients such as Mem0 send up to 100. LiteLLM forwards the batch unchanged (it can only refuse it), so this proxy sits
between LiteLLM and Model Studio:

  input is a string, or a list of at most MAX_BATCH items, or anything but a list of strings
      -> forwarded unchanged; the upstream status and body come back unchanged
  input is a list of more than MAX_BATCH strings
      -> split into consecutive chunks of at most MAX_BATCH, sent one after another with the other request fields
         unchanged; data[] concatenated with each index shifted by its chunk's offset; usage summed
      -> the first chunk that does not answer 200 ends the request: its status and body are returned as they are,
         so the caller sees the upstream error it would have seen without the proxy (no partial results)

The proxy holds no credentials: the caller's Authorization header is forwarded unchanged and calls without a bearer
token are refused with 401. Input texts, embeddings and keys are never logged; only counts, statuses and latencies.
"""
import json
import logging
import os
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

log = logging.getLogger("qwen-embedding-proxy")

CFG = web.AppKey("cfg", dict)
HTTP = web.AppKey("http", ClientSession)
MAX_BODY = 32 * 1024 * 1024  # aiohttp's default 1 MiB would refuse a 100-text batch of long memories


def _bearer(request):
    header = request.headers.get("Authorization", "")
    return header if header.startswith("Bearer ") and len(header) > len("Bearer ") else None


def _error(status, message, code):
    """An OpenAI-style error body, for failures the proxy itself detects."""
    body = {"error": {"message": message, "type": "proxy_error", "param": None, "code": code}}
    return web.json_response(body, status=status)


def _error_fields(body):
    """Upstream error code and type for the log; never the message (it could quote an input)."""
    try:
        err = json.loads(body).get("error") or {}
        return err.get("code"), err.get("type")
    except (ValueError, AttributeError):
        return None, None


def count_inputs(payload):
    """How many inputs a request carries, for the log (None when it is not an embeddings request body)."""
    items = payload.get("input") if isinstance(payload, dict) else None
    if isinstance(items, str):
        return 1
    return len(items) if isinstance(items, list) else None


def chunks_of(payload, max_batch):
    """The input chunks to send, or None when the request is forwarded unchanged."""
    if not isinstance(payload, dict):
        return None
    items = payload.get("input")
    if not isinstance(items, list) or len(items) <= max_batch:
        return None
    if not all(isinstance(item, str) for item in items):
        return None  # token arrays and mixed input are not split; Model Studio takes text only
    return [items[i:i + max_batch] for i in range(0, len(items), max_batch)]


def merge(responses, sizes):
    """One response from the chunk responses, in input order. Raises ValueError on a malformed chunk."""
    data = []
    usage = {}
    offset = 0
    for response, size in zip(responses, sizes):
        items = response.get("data")
        if not isinstance(items, list) or len(items) != size or not all(isinstance(i, dict) for i in items):
            raise ValueError(f"chunk returned {len(items) if isinstance(items, list) else 'no'} items for {size} inputs")
        ordered = sorted(items, key=lambda item: item.get("index", 0))
        if [item.get("index", n) for n, item in enumerate(ordered)] != list(range(size)):
            raise ValueError("chunk indexes are not 0..n-1")
        for n, item in enumerate(ordered):
            data.append({**item, "index": offset + n})
        for key, value in (response.get("usage") or {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                usage[key] = usage.get(key, 0) + value
        offset += size
    merged = {key: value for key, value in responses[0].items() if key not in ("data", "usage")}
    merged["data"] = data
    if usage:
        merged["usage"] = usage
    return merged


async def _post(session, url, authorization, body, timeout):
    async with session.post(url, data=body, timeout=timeout,
                            headers={"Authorization": authorization, "Content-Type": "application/json"}) as r:
        return r.status, await r.read(), r.headers.get("Content-Type", "application/json")


async def embeddings(request):
    cfg = request.app[CFG]
    authorization = _bearer(request)
    if authorization is None:
        return _error(401, "missing bearer token", "missing_bearer")
    raw = await request.read()
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    parts = chunks_of(payload, cfg["max_batch"])
    session = request.app[HTTP]
    url = cfg["upstream"] + "/embeddings"
    timeout = ClientTimeout(total=cfg["timeout"])
    started = time.monotonic()
    inputs = count_inputs(payload)

    try:
        if parts is None:
            status, body, content_type = await _post(session, url, authorization, raw, timeout)
            if status != 200:
                code, kind = _error_fields(body)
                log.info("pass inputs=%s status=%d code=%s type=%s ms=%d", inputs, status, code, kind,
                         (time.monotonic() - started) * 1000)
            else:
                log.info("pass inputs=%s status=200 ms=%d", inputs, (time.monotonic() - started) * 1000)
            return web.Response(status=status, body=body, headers={"Content-Type": content_type})

        responses = []
        for n, part in enumerate(parts):
            body_out = json.dumps({**payload, "input": part}, ensure_ascii=False).encode()
            status, body, content_type = await _post(session, url, authorization, body_out, timeout)
            if status != 200:
                code, kind = _error_fields(body)
                log.info("split inputs=%d chunks=%d failed_chunk=%d status=%d code=%s type=%s ms=%d", inputs,
                         len(parts), n, status, code, kind, (time.monotonic() - started) * 1000)
                return web.Response(status=status, body=body, headers={"Content-Type": content_type})
            responses.append(json.loads(body))
        merged = merge(responses, [len(p) for p in parts])
    except (ClientError, TimeoutError) as exc:  # the exception type only; its text could echo request headers
        log.warning("upstream unreachable inputs=%s error=%s ms=%d", inputs, type(exc).__name__,
                    (time.monotonic() - started) * 1000)
        return _error(504 if isinstance(exc, TimeoutError) else 502, "upstream unreachable", "upstream_unreachable")
    except ValueError as exc:  # a 200 chunk that is not a well-formed embeddings response
        log.warning("upstream response malformed inputs=%d reason=%s", inputs, exc)
        return _error(502, "upstream returned a malformed embeddings response", "upstream_malformed")
    log.info("split inputs=%d chunks=%d status=200 ms=%d", inputs, len(parts), (time.monotonic() - started) * 1000)
    return web.json_response(merged)


async def health(_):
    return web.Response(text="ok")


def make_app(cfg):
    app = web.Application(client_max_size=MAX_BODY)
    app[CFG] = cfg

    async def http(app):
        app[HTTP] = ClientSession(auto_decompress=True)
        yield
        await app[HTTP].close()

    app.cleanup_ctx.append(http)
    for path in ("/v1/embeddings", "/embeddings"):
        app.router.add_post(path, embeddings)
    app.router.add_get("/healthz", health)
    return app


REQUIRED = ("UPSTREAM_URL",)


def config_from_env(env=os.environ):
    missing = [name for name in REQUIRED if not env.get(name, "").strip()]
    if missing:
        # Names only; values are never printed.
        raise SystemExit(f"missing required environment variables: {', '.join(missing)}")
    upstream = env["UPSTREAM_URL"].strip().rstrip("/")
    if not upstream.startswith(("https://", "http://")):
        raise SystemExit("UPSTREAM_URL must start with https:// or http://")
    try:
        max_batch = int(env.get("MAX_BATCH", "20"))
        timeout = float(env.get("UPSTREAM_TIMEOUT_SECONDS", "30"))
    except ValueError:
        raise SystemExit("MAX_BATCH must be an integer and UPSTREAM_TIMEOUT_SECONDS a number") from None
    if max_batch < 1 or timeout <= 0:
        raise SystemExit("MAX_BATCH and UPSTREAM_TIMEOUT_SECONDS must be positive")
    return {
        "upstream": upstream,  # https://<workspace>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
        "max_batch": max_batch,
        "timeout": timeout,
    }


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    cfg = config_from_env()
    web.run_app(make_app(cfg), access_log=None, host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8080")))
