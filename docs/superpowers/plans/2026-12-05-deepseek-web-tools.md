# DeepSeek 联网工具 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** `web_search` / `web_fetch` 改调 DeepSeek 的 `/v1/tools/search`、`/v1/tools/fetch`，删除 DDG 和本地 SSRF 防护。

**Architecture：** 两个工具共用一个出口 `_call_deepseek(path, body) -> dict`。它是全文件唯一访问网络的地方，失败统一抛 `WebToolError`。handler 只负责拼参数、挑字段、把 `WebToolError` 转成 `{"error": ...}`。两个工具都由 `ALLOW_WEB` 门控。

**Tech Stack：** Python 标准库 urllib + json；pytest + monkeypatch（不联网）。

**Spec：** `docs/superpowers/specs/2026-12-05-deepseek-web-tools-design.md`

## Global Constraints

- 不新增运行时依赖（httpx 只是 dev 依赖）：只用 `urllib.request`。
- 必须写成 `urllib.request.urlopen(...)` 按属性调用，不能写 `from urllib.request import urlopen`，否则测试的 monkeypatch 打不进去。
- `settings` 用 `from mini_agent.config import settings` 引入，在函数内按 `settings.xxx` 读取，测试通过 `monkeypatch.setattr(web_tool, "settings", dataclasses.replace(...))` 替换。
- 绝对导入（`from mini_agent.xxx import ...`）。
- 工具名 `web_search` / `web_fetch`、toolset `"web"`、参数名 `query/max_results`、`url/max_chars` 保持不变。
- handler 永远返回 JSON 字符串（`ensure_ascii=False`），可预期的失败都是 `{"error": ...}`。
- API key 不得出现在任何错误信息或日志里。

## Review Focus

1. **错误信息泄露 key**：错误信息里不能出现 `Authorization` 头或 key 原文。测试见 Task 1 `test_call_deepseek_error_never_contains_key`。
2. **错误体不是 JSON**（网关返回 HTML 502）：不能在错误处理路径上再抛异常，要退回 `e.reason`。测试见 `test_call_deepseek_http_error_non_json_body`。
3. **成功响应不是 JSON / `results` 不是列表**：转成 `{"error"}`，不能让 handler 崩。测试见 `test_call_deepseek_invalid_json_response`、`test_web_search_malformed_results`。
4. **没配 API key**：本地直接报错，不发请求（否则会收到一个让人摸不着头脑的 401）。测试见 `test_call_deepseek_missing_key_does_not_send`。
5. **`base_url` 带尾斜杠**（`https://api.deepseek.com/`）：拼出的 URL 不能出现 `//v1`。测试见 `test_call_deepseek_request_shape` 的参数化。

---

### Task 1：重写 web_tool.py（`_call_deepseek` 留桩）+ 全部测试

**Files：**
- Rewrite：`mini_agent/tools/builtin/web_tool.py`
- Create：`tests/test_web_tool.py`

**Interfaces（Produces）：**
- `class WebToolError(Exception)`
- `TIMEOUT_SECONDS = 10`，`DEFAULT_MAX_CHARS = 8000`，`MAX_QUERY_CHARS = 128`，`MAX_RESULTS = 10`
- `_HTTP_HINTS: dict[int, str] = {402: "DeepSeek 账户余额不足", 403: "目标网页被安全策略拒绝抓取", 404: "取不到该网页的可用正文", 429: "请求太频繁，稍后再试"}`
- `_call_deepseek(path: str, body: dict) -> dict`：**桩**，函数体只有 `raise NotImplementedError("TODO: 由用户实现")`，docstring 写清下面的契约（用户照着实现）：
  1. `settings.deepseek_api_key` 为空 → `raise WebToolError("未配置 DEEPSEEK_API_KEY")`，**不发请求**。
  2. URL = `settings.base_url.rstrip("/") + path`；POST；头为 `Authorization: Bearer <key>`、`Content-Type: application/json`；body 为 `json.dumps(body).encode("utf-8")`；`urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS)`。
  3. 成功 → `json.loads(resp.read())`，结果不是 dict 或解析失败 → `WebToolError("DeepSeek 响应不是合法 JSON 对象")`。
  4. `urllib.error.HTTPError e` → 尝试 `json.loads(e.read())["error"]["message"]`，任何一步失败就退回 `e.reason`；`raise WebToolError(f"HTTP {e.code}: {msg}" + (f"（{hint}）" if hint else ""))`，其中 hint 取 `_HTTP_HINTS.get(e.code)`。
  5. `urllib.error.URLError` / `TimeoutError` / `socket.timeout` → `WebToolError(f"请求失败: {type(e).__name__}: {e}")`。
  6. 注意 `HTTPError` 是 `URLError` 的子类，必须先捕获它。
- `web_search(query: str, max_results: int = 5) -> str`
  - `query.strip()` 为空 → error；长度 > `MAX_QUERY_CHARS` → error（信息里写明上限 128），**不调用** `_call_deepseek`
  - `count = max(1, min(int(max_results), MAX_RESULTS))`
  - 调 `_call_deepseek("/v1/tools/search", {"query": query, "count": count})`
  - `data.get("results")` 不是 list → error "DeepSeek 搜索响应格式异常"
  - 每条结果只保留 `{"title", "url", "snippet", "date"}`（缺失时取 `"" / "" / "" / None`），丢掉 url 为空的条目，最多 `count` 条
  - 返回 `{"query", "count", "results"}`；结果为空时额外加 `"note": "没有搜到结果，换个关键词试试"`
- `web_fetch(url: str, max_chars: int = DEFAULT_MAX_CHARS) -> str`
  - url 不以 `http://` / `https://` 开头 → error（只是让提示更清楚，不是安全边界）
  - `max_chars = max(1, min(int(max_chars), DEFAULT_MAX_CHARS * 4))`
  - 调 `_call_deepseek("/v1/tools/fetch", {"url": url})`
  - `content = data.get("content") or ""`，不是 str → error
  - 返回 `{"url", "title", "truncated", "chars", "text"}`，`text = content[:max_chars]`，`truncated = len(content) > max_chars`
- 两个工具都 `registry.register(..., toolset="web", check_fn=_web_enabled, is_async=False)`；`_web_enabled` 原样保留。
- Schema description：
  - `web_search`："搜索互联网，返回排名靠前的网页（标题、URL、摘要、发布日期）。需要查最新信息时用它；拿到具体 URL 后想读全文，用 web_fetch。"
  - `web_fetch`："读取一个公网网页的正文（Markdown 格式）。只支持 http/https。内容过长会被截断，truncated 字段会标明。"

- [ ] **Step 1：写测试 `tests/test_web_tool.py`**
  - 通用夹具：`fake_urlopen`，用 monkeypatch 替换 `urllib.request.urlopen`，记录 `(req, timeout)`，返回一个支持 `read()` 和上下文管理器的对象，或者抛出预设的异常。`settings` 用 `dataclasses.replace(settings, deepseek_api_key="sk-test-SECRET", base_url=...)` 替换。
  - `_call_deepseek` 契约测试（Step 2 时应 **FAIL**，NotImplementedError）：
    - `test_call_deepseek_request_shape`，参数化 `base_url ∈ {"https://api.deepseek.com", "https://api.deepseek.com/"}`：`req.full_url == "https://api.deepseek.com/v1/tools/search"`，`req.get_method() == "POST"`，`req.get_header("Authorization") == "Bearer sk-test-SECRET"`，`json.loads(req.data) == {"query": "q", "count": 3}`，`timeout == TIMEOUT_SECONDS`
    - `test_call_deepseek_missing_key_does_not_send`：key 为 `""` → `WebToolError`，并且 urlopen 未被调用
    - `test_call_deepseek_http_error_with_json_body`：402，body 为 `{"error":{"message":"Insufficient Balance"}}` → 错误信息包含 `"HTTP 402"`、`"Insufficient Balance"`、`"余额不足"`
    - `test_call_deepseek_http_error_non_json_body`：502，body 为 `b"<html>bad gateway</html>"`，reason 为 `"Bad Gateway"` → 错误信息包含 `"HTTP 502"`、`"Bad Gateway"`
    - `test_call_deepseek_network_error`：抛 `urllib.error.URLError("timed out")` → 错误信息包含 `"请求失败"`
    - `test_call_deepseek_invalid_json_response`：返回 `b"not json"` → `WebToolError`
    - `test_call_deepseek_error_never_contains_key`：对上面三种错误都断言 `"sk-test-SECRET" not in str(err)`
  - handler 测试（monkeypatch `web_tool._call_deepseek`，Step 4 前就应 **PASS**）：
    - `test_web_search_picks_fields_and_clamps_count`：`max_results=99` → 发出的 body 里 `count == 10`；返回的每条结果的键集合 `== {"title","url","snippet","date"}`；url 为空的条目被丢弃
    - `test_web_search_rejects_long_query_locally`：`"x"*129` → 返回值有 `"error"`，并且 `_call_deepseek` 未被调用
    - `test_web_search_empty_results_has_note`
    - `test_web_search_malformed_results`：`{"results": "oops"}` → `"error"`
    - `test_web_search_wraps_web_tool_error`：`_call_deepseek` 抛 `WebToolError("HTTP 429: x")` → `{"error": "HTTP 429: x"}`
    - `test_web_fetch_truncates`：content 长 100、`max_chars=10` → `truncated is True`、`chars == 10`
    - `test_web_fetch_rejects_non_http_scheme`：`"file:///etc/passwd"` → `"error"`，并且未调用
  - 门控测试：
    - `test_web_tools_hidden_without_allow_web`：`monkeypatch.delenv("ALLOW_WEB", raising=False)` → `registry.get_definitions({"web"})` 的工具名里没有 `web_search` / `web_fetch`；设 `ALLOW_WEB=1` 后两个都出现。实现前先看 `registry.get_definitions` 的真实签名，按真实签名调用。

- [ ] **Step 2：运行**
  `.venv/Scripts/python.exe -m pytest tests/test_web_tool.py -q`
  预期：`_call_deepseek` 的 7 个契约测试 FAIL（NotImplementedError），handler 测试和门控测试 PASS。

- [ ] **Step 3：全量回归**
  `.venv/Scripts/python.exe -m pytest -m "not slow" -q -k "not call_deepseek"`。全部 PASS。

### Task 2：用户实现 `_call_deepseek`，我来 review

- [ ] **Step 1**：用户按 Task 1 docstring 里的契约写函数体。
- [ ] **Step 2**：`pytest tests/test_web_tool.py -q` → 全部 PASS。
- [ ] **Step 3**：review（重点看 Review Focus 第 1、2、4 条，以及异常捕获的顺序）。

### Task 3：文档 + 提交 + PR

**Files：** `README.md:35`（工具一行）、`.env.example`（ALLOW_WEB 说明改为"两个联网工具都受它控制，理由是会计费"）。

- [ ] **Step 1**：更新两处文档。
- [ ] **Step 2**：`pytest -m "not slow" -q` 全部 PASS。
- [ ] **Step 3**：真机冒烟（需要 `ALLOW_WEB=1` 和真实 key）：分别直接调用 `web_search("DeepSeek V4", 3)` 和 `web_fetch("https://api-docs.deepseek.com/")`，确认有结果。
- [ ] **Step 4**：只 `git add` 本计划涉及的文件（工作区里有别的未提交改动，不要带上），提交，然后开 PR。
