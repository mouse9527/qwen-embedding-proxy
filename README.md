# qwen-embedding-proxy

给阿里云百炼（Model Studio）OpenAI 兼容 embeddings 接口用的拆批代理。百炼一次最多接受 **20** 条输入，超过直接 400；Mem0 等客户端一次会发最多 100 条，LiteLLM 只能原样转发或拒绝（实测见 home 项目 M-310）。这个代理放在 LiteLLM 和百炼之间：

```
调用方 ──► LiteLLM（凭据 api_base = http://qwen-embedding-proxy.app.svc:8080/v1）──► 本代理 ──► 百炼 compatible-mode/v1/embeddings
```

## 行为
| 请求 | 处理 |
|---|---|
| `input` 是字符串、≤ `MAX_BATCH` 条的列表，或不是字符串列表（token 数组等） | **原样转发**：请求体逐字节不变，上游的状态码和响应体原样返回 |
| `input` 是 > `MAX_BATCH` 条的字符串列表 | 按 `MAX_BATCH` 条一块**依次**发给上游，其它字段（`model`、`encoding_format`、`dimensions` …）每块原样带上；`data` 按块拼接，`index` 加上块的偏移；`usage` 各整数字段求和；其余字段取第一块 |
| 任一块非 200 | 立刻停止，**原样返回该块的状态码和响应体**（不返回部分结果）——调用方看到的错误和直连百炼时一样，Mem0 的逐条退化照常工作 |
| 某块 200 但条数不对，或 `index` 不是恰好 `0..n-1` 的整数（缺失、重复、类型不对都算） | 502 `upstream_malformed`——index 是向量和文本的唯一对应关系，不猜 |
| 上游连不上 | 502 `upstream_unreachable` |
| 单次上游调用超过 `UPSTREAM_TIMEOUT_SECONDS`，或整个请求超过 `REQUEST_DEADLINE_SECONDS` | 504 `upstream_timeout`；整体截止时间覆盖所有块，用完就不再发后续块（调用方已经放弃时不再白白计费） |
| 没有 `Authorization: Bearer …` | 401，不连上游 |

- **不持有任何凭据**：调用方（LiteLLM）的 `Authorization` 原样转发给百炼。谁能访问本代理，必须靠 NetworkPolicy 限制（部署里只放行 `app=lite-llm`）。
- **日志不记原文**：只记条数、块数、状态码、上游错误的 `code` / `type`、耗时；不记输入文本、向量、Authorization，也不记上游错误的 message（它可能引用输入）。
- 不截断超长文本：单条长度上限按条计，和批大小无关，超长照常由上游报 400。
- 不重试：重试交给 LiteLLM（`num_retries`）。注意 LiteLLM 重试时整个请求重发，已成功的块会再计费一次。

## 配置
| 变量 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `UPSTREAM_URL` | 是 | — | 百炼 OpenAI 兼容基址，到 `/compatible-mode/v1` 为止（代理拼上 `/embeddings`） |
| `MAX_BATCH` | 否 | `20` | 每块最多条数 |
| `UPSTREAM_TIMEOUT_SECONDS` | 否 | `30` | 单次上游调用的超时 |
| `REQUEST_DEADLINE_SECONDS` | 否 | `100` | 整个请求（所有块合计）的截止时间；要小于调用方的超时（LiteLLM `timeout: 120`） |
| `PORT` / `HOST` / `LOG_LEVEL` | 否 | `8080` / `0.0.0.0` / `INFO` | |

路由：`POST /v1/embeddings`（同 `/embeddings`）、`GET /healthz`。

## 开发与发布
- 测试只在 GitHub Actions 里跑（`pytest -q`，假上游，限 20 条，和真实百炼一致）。
- 每次 push：测试 → 仓库凭据扫描 → 构建 → 冒烟（缺 `UPSTREAM_URL` 拒绝启动、只读根文件系统 uid 1000、无 token 401、上游不通 502 且日志里没有 token 和原文）→ 推送 `ghcr.io/mouse9527/qwen-embedding-proxy:sha-<short>`（任何分支）；`main` 另推 `latest`。
- 部署：`mouse9527/k8s` `deployment/app/qwen-embedding-proxy.yaml`，经 Nexus 按 digest 拉取（digest 见 CI run summary）。
- 参照：同模式的 `mouse9527/qwen-realtime-proxy`。
