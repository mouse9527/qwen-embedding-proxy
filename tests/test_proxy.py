"""Proxy tests against a fake Model Studio embeddings endpoint (limit 20, like the real one)."""
import asyncio
import json
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app.proxy import chunks_of, config_from_env, make_app, merge

AUTH = "Bearer " + "caller-key"  # test-only dummy credential; never a real value
LIMIT = 20


def number(text):
    return float(text[1:]) if text[:1] == "t" and text[1:].isdigit() else -1.0


class FakeUpstream:
    """Records each request; answers like Model Studio: the embedding of text 't<n>' is [n, n + 0.5]."""

    def __init__(self, fail_on_call=None, fail_status=429, reverse=False, drop_one=False, delay=0.0, index_mode=None):
        self.calls = []
        self.delay = delay
        self.index_mode = index_mode  # None, "missing", "duplicate" or "string": a malformed index in each answer
        self.fail_on_call = fail_on_call
        self.fail_status = fail_status
        self.reverse = reverse
        self.drop_one = drop_one

    async def handle(self, request):
        raw = await request.read()
        body = json.loads(raw)
        self.calls.append({"auth": request.headers.get("Authorization"), "raw": raw, "body": body})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            return web.json_response({"error": {"message": "slow down", "type": "rate_limit", "code": "Throttling"}},
                                     status=self.fail_status)
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        if len(texts) > LIMIT:
            return web.json_response({"error": {"message": "batch size is invalid, it should not be larger than 20.",
                                                "type": "invalid_request_error", "code": "invalid_parameter_error"}},
                                     status=400)
        data = [{"object": "embedding", "index": i, "embedding": [number(t), number(t) + 0.5]}
                for i, t in enumerate(texts)]
        if self.index_mode == "missing":
            for item in data:
                del item["index"]
        elif self.index_mode == "duplicate":
            data[-1]["index"] = 0
        elif self.index_mode == "string":
            data[0]["index"] = "0"
        if self.reverse:
            data.reverse()
        if self.drop_one:
            data = data[:-1]
        return web.json_response({"object": "list", "model": body["model"], "data": data,
                                  "usage": {"prompt_tokens": 2 * len(texts), "total_tokens": 2 * len(texts)},
                                  "id": f"req-{len(self.calls)}"})


async def start(fake, timeout=5, deadline=10):
    up_app = web.Application()
    up_app.router.add_post("/compatible-mode/v1/embeddings", fake.handle)
    up = TestServer(up_app)
    await up.start_server()
    cfg = {"upstream": str(up.make_url("/compatible-mode/v1")), "max_batch": LIMIT, "timeout": timeout,
           "deadline": deadline}
    client = TestClient(TestServer(make_app(cfg)))
    await client.start_server()
    return up, client


def texts(n):
    return [f"t{i}" for i in range(n)]


@pytest.mark.asyncio
@pytest.mark.parametrize("inputs", [texts(1), texts(20), "t7"])
async def test_up_to_the_limit_is_forwarded_byte_for_byte(inputs):
    fake = FakeUpstream()
    up, client = await start(fake)
    try:
        sent = json.dumps({"model": "qwen3.7-text-embedding", "input": inputs, "encoding_format": "float"}).encode()
        r = await client.post("/v1/embeddings", data=sent, headers={"Authorization": AUTH})
        assert r.status == 200
        assert len(fake.calls) == 1 and fake.calls[0]["raw"] == sent
        body = await r.json()
        assert body["id"] == "req-1"  # the upstream body itself, not a rebuilt one
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_over_the_limit_is_split_in_order_and_merged():
    fake = FakeUpstream()
    up, client = await start(fake)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "qwen3.7-text-embedding", "input": texts(45), "encoding_format": "float",
                                    "dimensions": 1024})
        assert r.status == 200
        assert [len(c["body"]["input"]) for c in fake.calls] == [20, 20, 5]
        assert [c["body"]["input"][0] for c in fake.calls] == ["t0", "t20", "t40"]
        for call in fake.calls:  # every other field travels with each chunk, and the caller's key with it
            assert call["auth"] == AUTH
            assert {k: v for k, v in call["body"].items() if k != "input"} == {
                "model": "qwen3.7-text-embedding", "encoding_format": "float", "dimensions": 1024}
        body = await r.json()
        assert [d["index"] for d in body["data"]] == list(range(45))
        assert [d["embedding"] for d in body["data"]] == [[float(i), i + 0.5] for i in range(45)]
        assert body["usage"] == {"prompt_tokens": 90, "total_tokens": 90}
        assert body["object"] == "list" and body["model"] == "qwen3.7-text-embedding"
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_chunk_data_out_of_order_is_put_back_in_index_order():
    fake = FakeUpstream(reverse=True)
    up, client = await start(fake)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "m", "input": texts(21)})
        body = await r.json()
        assert [d["embedding"][0] for d in body["data"]] == [float(i) for i in range(21)]
        assert [d["index"] for d in body["data"]] == list(range(21))
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_a_failing_chunk_returns_its_upstream_error_and_stops():
    fake = FakeUpstream(fail_on_call=2, fail_status=429)
    up, client = await start(fake)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "m", "input": texts(60)})
        assert r.status == 429
        assert (await r.json())["error"]["code"] == "Throttling"
        assert len(fake.calls) == 2  # the third chunk is never sent
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_a_chunk_with_missing_items_is_a_502_not_a_short_result():
    fake = FakeUpstream(drop_one=True)
    up, client = await start(fake)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "m", "input": texts(25)})
        assert r.status == 502
        assert (await r.json())["error"]["code"] == "upstream_malformed"
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("index_mode", ["missing", "duplicate", "string"])
async def test_a_chunk_without_exact_integer_indexes_is_a_502(index_mode):
    # Out of order as well, so a guessed index would bind vectors to the wrong texts.
    fake = FakeUpstream(index_mode=index_mode, reverse=True)
    up, client = await start(fake)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "m", "input": texts(25)})
        assert r.status == 502
        assert (await r.json())["error"]["code"] == "upstream_malformed"
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_one_deadline_covers_all_chunks_and_stops_sending_when_spent():
    # Each chunk (0.3 s) is well inside the per-call limit (1 s); together they are not inside the 0.5 s deadline.
    fake = FakeUpstream(delay=0.3)
    up, client = await start(fake, timeout=1, deadline=0.5)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH},
                              json={"model": "m", "input": texts(60)})
        assert r.status == 504
        assert (await r.json())["error"]["code"] == "upstream_timeout"
        await asyncio.sleep(0.5)
        assert len(fake.calls) == 2  # chunk 2 got only the 0.2 s left; chunk 3 is never sent
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_a_forwarded_request_is_bound_by_the_deadline_too():
    fake = FakeUpstream(delay=0.4)
    up, client = await start(fake, timeout=5, deadline=0.2)
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH}, json={"model": "m", "input": texts(3)})
        assert r.status == 504
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_no_bearer_is_refused_before_any_upstream_call():
    fake = FakeUpstream()
    up, client = await start(fake)
    try:
        for headers in ({}, {"Authorization": "Bearer "}, {"Authorization": "Basic abc"}):
            r = await client.post("/v1/embeddings", headers=headers, json={"model": "m", "input": texts(3)})
            assert r.status == 401
        assert fake.calls == []
    finally:
        await client.close(); await up.close()


@pytest.mark.asyncio
async def test_unreachable_upstream_is_a_502():
    cfg = {"upstream": "http://127.0.0.1:9/compatible-mode/v1", "max_batch": LIMIT, "timeout": 2, "deadline": 5}
    client = TestClient(TestServer(make_app(cfg)))
    await client.start_server()
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH}, json={"model": "m", "input": texts(3)})
        assert r.status == 502
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_log_has_counts_but_no_text_key_or_vector(caplog):
    caplog.set_level(logging.INFO, logger="qwen-embedding-proxy")
    fake = FakeUpstream(fail_on_call=5, fail_status=400)  # call 5 = first chunk of the third request
    up, client = await start(fake)
    private = "家里的私人记忆xyzzy"
    try:
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH}, json={"model": "m", "input": [private] * 3})
        assert r.status == 200
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH}, json={"model": "m", "input": texts(45)})
        assert r.status == 200
        r = await client.post("/v1/embeddings", headers={"Authorization": AUTH}, json={"model": "m", "input": [private] * 25})
        assert r.status == 400
    finally:
        await client.close(); await up.close()
    text = caplog.text
    assert "pass inputs=3 status=200" in text
    assert "split inputs=45 chunks=3 status=200" in text
    assert "split inputs=25 chunks=2 failed_chunk=0 status=400 code=Throttling" in text
    assert "caller-key" not in text and "xyzzy" not in text and "slow down" not in text
    assert "t44" not in text and "44.5" not in text


def test_chunks_of_only_splits_lists_of_strings_over_the_limit():
    assert chunks_of({"input": texts(20)}, 20) is None
    assert chunks_of({"input": "t1"}, 20) is None
    assert chunks_of({"input": [[1, 2]] * 21}, 20) is None  # token arrays: forwarded unchanged
    assert chunks_of({"input": list(range(30))}, 20) is None  # one token array, not 30 inputs
    assert chunks_of(None, 20) is None
    assert [len(c) for c in chunks_of({"input": texts(41)}, 20)] == [20, 20, 1]


def test_merge_rejects_wrong_counts_and_bad_indexes():
    good = {"data": [{"index": 0, "embedding": [1.0]}], "usage": {"total_tokens": 1}}
    assert merge([good, good], [1, 1])["data"][1]["index"] == 1
    with pytest.raises(ValueError):
        merge([{"data": []}], [1])
    with pytest.raises(ValueError):
        merge([{"data": [{"index": 3, "embedding": [1.0]}]}], [1])
    with pytest.raises(ValueError):
        merge([{"data": ["x"]}], [1])
    two = [{"embedding": [1.0]}, {"embedding": [2.0]}]
    for bad in ([{**two[0]}, {**two[1]}],  # no index at all
                [{**two[0], "index": 1}, {**two[1]}],  # one missing
                [{**two[0], "index": 0}, {**two[1], "index": 0}],  # duplicate
                [{**two[0], "index": "0"}, {**two[1], "index": 1}],  # not an integer
                [{**two[0], "index": False}, {**two[1], "index": True}]):  # bools are not indexes
        with pytest.raises(ValueError):
            merge([{"data": bad}], [2])
    with pytest.raises(ValueError):
        merge([["not", "an", "object"]], [3])
    swapped = merge([{"data": [{**two[0], "index": 1}, {**two[1], "index": 0}]}], [2])
    assert [d["embedding"] for d in swapped["data"]] == [[2.0], [1.0]]


def test_config_requires_only_upstream_url_and_holds_no_credentials():
    with pytest.raises(SystemExit) as exc:
        config_from_env({"UPSTREAM_URL": "  "})
    assert str(exc.value) == "missing required environment variables: UPSTREAM_URL"
    with pytest.raises(SystemExit):
        config_from_env({"UPSTREAM_URL": "wss://x"})
    with pytest.raises(SystemExit):
        config_from_env({"UPSTREAM_URL": "https://x", "MAX_BATCH": "0"})
    with pytest.raises(SystemExit):
        config_from_env({"UPSTREAM_URL": "https://x", "REQUEST_DEADLINE_SECONDS": "0"})
    assert config_from_env({"UPSTREAM_URL": "https://x/compatible-mode/v1/"}) == {
        "upstream": "https://x/compatible-mode/v1", "max_batch": 20, "timeout": 30.0, "deadline": 100.0}
