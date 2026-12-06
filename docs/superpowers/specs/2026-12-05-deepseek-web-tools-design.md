# 联网工具改用 DeepSeek Search / Fetch 接口（简短设计）

日期：2026-12-05 · 范围：`mini_agent/tools/builtin/web_tool.py`

## 为什么改

1. **DDG 已经不可用**：`web_search` 抓的是 DuckDuckGo 的非官方 HTML 端点，实测搜不到结果（限流或页面结构变化）。
2. **`web_fetch` 太重，面试讲不清**：SSRF 四道闸（scheme 白名单、逐 IP 校验、重定向逐跳复检、响应体上限）加上 HTML 正文抽取，约 400 行。

## 目标 / 非目标

- 目标：两个工具都能稳定工作；文件缩到约 100 行，结构一句话讲得清楚。
- 非目标：多搜索引擎切换、DDG 兜底、重试与退避、结果缓存。
- 反目标：工具名或参数 schema 变化导致模型侧的行为跟着变（`web_search` / `web_fetch` 的名字和参数保持不变）。

## 方案对比（已选 A）

| 方案 | 做法 | 取舍 |
|---|---|---|
| **A（选定）** | 两个工具分别调 `POST /v1/tools/search`、`POST /v1/tools/fetch` | 抓网页在 DeepSeek 一侧完成，本地 SSRF 面消失，四道闸可以整块删掉；代价是按次计费，网页内容会经过 DeepSeek |
| B | 只换搜索，`web_fetch` 留在本地、只保留两道闸 | 两道闸有已知绕过（公网 302 跳到内网），面试被追问时还是绕回四道闸 |
| C | DeepSeek 搜索，失败时退回 DDG | DDG 已确认不可用，留着是死代码 |
| 排除 | 内置 `deepseek_web_search`（写进 tools 数组，由服务端执行） | 官方说明它暂时不能和其他工具一起声明（返回 400）；结果放在非标准字段 `server_tool_calls` 里，我们的 Message、持久化、恢复流程都接不住 |

## 设计

- **共用出口 `_call_deepseek(path, body) -> dict`**
  - 用标准库 urllib 发 POST 到 `settings.base_url + path`，请求头带 `Authorization: Bearer <DEEPSEEK_API_KEY>`，超时沿用 `TIMEOUT_SECONDS`。不引入新依赖：httpx 只是 dev 依赖。
  - 失败统一抛 `WebToolError(message)`：HTTP 错误会解析 `{"error":{"message"}}` 并带上状态码；网络错误和超时单独转换。
  - 不在这里重试：失败原样告诉模型，由模型决定是否换关键词或换 URL。
- **`web_search(query, max_results=5)`**
  - 调 `/v1/tools/search`，参数为 `{"query", "count"}`，`count` 夹在 1–10 之间。
  - query 超过 128 字符时在本地直接返回错误，不浪费一次请求。
  - 返回 `{query, count, results:[{title, url, snippet, date}]}`，只挑这四个字段，其余（summary、site_icon、rerank_score 等）丢掉以省 token。
- **`web_fetch(url, max_chars=8000)`**
  - 调 `/v1/tools/fetch`，参数为 `{"url"}`；返回 `{url, title, truncated, chars, text}`，其中 text 就是接口给的 Markdown。
  - 按 `max_chars` 截断这一步保留，它管的是 token 预算，跟 SSRF 无关。
- **错误契约不变**：handler 永远返回 JSON 字符串，可预期的失败都包成 `{"error": ...}`。402（余额不足）、403（抓取被安全策略拒绝）、404（取不到正文）给模型可读的提示。
- **门控**：两个工具都挂 `check_fn=_web_enabled`，由 `ALLOW_WEB` 控制，默认关。门控的理由从"防 SSRF"改成"会花钱，需显式开启"。
- **删除**：`_check_url`、`_check_host_is_public`、`_GuardedRedirectHandler`、`_opener`、`_guarded_get`、`_TextExtractor`、`_html_to_text`、`_looks_textual`、`_charset_of`、DDG 相关全部代码。

## 已知影响

- 工具 schema 的 description 会变，所有已存的 usage 锚点 fingerprint 会**失效一次**，下一次请求退回全量估算。这是一次性成本，不影响正确性（同 CLAUDE.md 里"改工具定义"那一条）。
- `web_search` 从"默认可用"变成"默认关闭"，要在 `.env` 里设 `ALLOW_WEB=1`。
- 计费：Search 和 Fetch 各按每 1000 次成功请求 0.75 美元收取，空结果和失败不计费。

## 测试（不联网）

新增 `tests/test_web_tool.py`，用 monkeypatch 替换 `urllib.request.urlopen`，覆盖：
- 请求的 URL、Authorization 头、JSON body 形状；
- 成功时的字段挑选与截断；
- 两种 HTTP 错误体（带 / 不带 `error.message`）、网络超时都转成 `{"error"}`；
- query 过长时在本地拒绝；
- 没开 `ALLOW_WEB` 时，两个工具都不出现在 `get_definitions()` 里。

## 文档

更新 `README.md` 工具一行、`.env.example` 的 ALLOW_WEB 说明，以及模块 docstring。

## 分工（按 CLAUDE.md 的协作规则）

- `_call_deepseek` 是全文件唯一碰网络、做错误映射的地方，也是面试最可能被问的部分，**建议由你来写**，我来 review。
- 其余部分（两个 handler、schema、测试、文档）交给 Sonnet 子 Agent 生成，我负责 review 和最终验证。
