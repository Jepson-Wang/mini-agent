"""联网工具：web_search / web_fetch，都转发给 DeepSeek 的 Search / Fetch REST 接口。

为什么删掉了本地 SSRF 防护：抓取发生在 DeepSeek 的服务器上，模型给的内网 URL
碰不到我们自己的网络；攻击面转移给了第三方，不再是我们的问题。

为什么两个工具都受 ALLOW_WEB 门控：每次请求都会计费，默认关闭。

为什么不用内置的 deepseek_web_search：它不能和其它 function 工具同时声明
（会 400），而且结果走非标准的 server_tool_calls 字段返回。

两个工具共用 _call_deepseek 这一个网络出口；handler 只拼参数、挑字段，
可预期的失败一律转成 {"error": ...}。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from mini_agent.config import settings
from mini_agent.log import get_logger
from mini_agent.tools.registry import registry

logger = get_logger(__name__)

TIMEOUT_SECONDS = 10
DEFAULT_MAX_CHARS = 8000
MAX_QUERY_CHARS = 128
MAX_RESULTS = 10

_HTTP_HINTS: dict[int, str] = {
    402: "DeepSeek 账户余额不足",
    403: "目标网页被安全策略拒绝抓取",
    404: "取不到该网页的可用正文",
    429: "请求太频繁，稍后再试",
}


class WebToolError(Exception):
    """可预期的联网失败。会被 handler 转成 {"error": ...} 回给模型。"""


def _call_deepseek(path: str, body: dict) -> dict:
    """POST DeepSeek 工具接口，返回解析后的 JSON 对象。全文件唯一访问网络的地方。

    契约：
      1. settings.deepseek_api_key 为空 -> raise WebToolError("未配置 DEEPSEEK_API_KEY")，不发请求。
      2. URL = settings.base_url.rstrip("/") + path；POST；头为
         Authorization: Bearer <key>、Content-Type: application/json；
         body 为 json.dumps(body).encode("utf-8")；
         用 urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) 按属性调用
         （不要 from urllib.request import urlopen，否则测试 monkeypatch 打不进去）。
      3. 成功 -> json.loads(resp.read())；解析失败或结果不是 dict ->
         WebToolError("DeepSeek 响应不是合法 JSON 对象")。
      4. urllib.error.HTTPError e -> 尝试 json.loads(e.read())["error"]["message"]，
         任何一步失败就退回 e.reason；
         raise WebToolError(f"HTTP {e.code}: {msg}" + (f"（{hint}）" if hint else ""))，
         hint 取 _HTTP_HINTS.get(e.code)。
      5. urllib.error.URLError / TimeoutError / socket.timeout ->
         WebToolError(f"请求失败: {type(e).__name__}: {e}")。
      6. HTTPError 是 URLError 的子类，必须先捕获它。
    错误信息和日志里绝不能出现 API key。
    """
    key = settings.deepseek_api_key
    if not key:
        raise WebToolError("未配置 DEEPSEEK_API_KEY")
    req = urllib.request.Request(
        settings.base_url.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:  # 必须先于 URLError：HTTPError 是它的子类
        try:
            msg = json.loads(e.read())["error"]["message"]
        except Exception:  # 响应体不是预期的 JSON 结构，退回状态短语
            msg = e.reason
        hint = _HTTP_HINTS.get(e.code)
        raise WebToolError(f"HTTP {e.code}: {msg}" + (f"（{hint}）" if hint else "")) from e
    except (urllib.error.URLError, TimeoutError) as e:  # 3.10+ socket.timeout 即 TimeoutError
        raise WebToolError(f"请求失败: {type(e).__name__}: {e}") from e

    try:
        data = json.loads(raw)
    except ValueError as e:
        raise WebToolError("DeepSeek 响应不是合法 JSON 对象") from e
    if not isinstance(data, dict):
        raise WebToolError("DeepSeek 响应不是合法 JSON 对象")
    return data


def _web_enabled() -> bool:
    """check_fn：没开 ALLOW_WEB 就不把联网工具暴露给模型（会计费，默认关闭）。"""
    return os.getenv("ALLOW_WEB", "").lower() in {"1", "true", "yes"}


def _err(message: str) -> str:
    """web 工具的错误出口：永远是 {"error": ...} 的合法 JSON 字符串。"""
    return json.dumps({"error": message}, ensure_ascii=False)


def web_search(query: str, max_results: int = 5) -> str:
    """搜索互联网，返回 {"query", "count", "results"}；失败返回 {"error": ...}。"""
    if not query.strip():
        return _err("query 不能为空")
    if len(query) > MAX_QUERY_CHARS:
        return _err(f"query 过长（上限 {MAX_QUERY_CHARS} 字符）")
    count = max(1, min(int(max_results), MAX_RESULTS))

    try:
        data = _call_deepseek("/v1/tools/search", {"query": query, "count": count})
    except WebToolError as e:
        return _err(str(e))

    raw = data.get("results")
    if not isinstance(raw, list):
        return _err("DeepSeek 搜索响应格式异常")

    results = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        results.append({
            "title": item.get("title") or "",
            "url": item["url"],
            "snippet": item.get("snippet") or "",
            "date": item.get("date"),
        })
    results = results[:count]

    out = {"query": query, "count": len(results), "results": results}
    if not results:
        out["note"] = "没有搜到结果，换个关键词试试"
    return json.dumps(out, ensure_ascii=False)


def web_fetch(url: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """读取网页正文，返回 {"url", "title", "truncated", "chars", "text"}。"""
    if not url.startswith(("http://", "https://")):
        # 只是让提示更清楚，不是安全边界（抓取发生在 DeepSeek 那边）
        return _err("url 必须以 http:// 或 https:// 开头")
    max_chars = max(1, min(int(max_chars), DEFAULT_MAX_CHARS * 4))

    try:
        data = _call_deepseek("/v1/tools/fetch", {"url": url})
    except WebToolError as e:
        return _err(str(e))

    content = data.get("content") or ""
    if not isinstance(content, str):
        return _err("DeepSeek 抓取响应格式异常")

    text = content[:max_chars]
    return json.dumps(
        {
            "url": url,
            "title": data.get("title") or "",
            "truncated": len(content) > max_chars,
            "chars": len(text),
            "text": text,
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 自注册（必须在模块顶层——discover_builtin_tools 靠 AST 扫的就是这一句）
# ---------------------------------------------------------------------------

WEB_SEARCH_SCHEMA = {
    "name": "web_search",
    "description": (
        "搜索互联网，返回排名靠前的网页（标题、URL、摘要、发布日期）。"
        "需要查最新信息时用它；拿到具体 URL 后想读全文，用 web_fetch。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "max_results": {
                "type": "integer",
                "description": f"返回结果条数，默认 5，最多 {MAX_RESULTS}",
            },
        },
        "required": ["query"],
    },
}

registry.register(
    name="web_search",
    toolset="web",
    schema=WEB_SEARCH_SCHEMA,
    handler=web_search,
    check_fn=_web_enabled,
    is_async=False,
    description=WEB_SEARCH_SCHEMA["description"],
)

WEB_FETCH_SCHEMA = {
    "name": "web_fetch",
    "description": (
        "读取一个公网网页的正文（Markdown 格式）。只支持 http/https。"
        "内容过长会被截断，truncated 字段会标明。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "要读取的完整 URL，必须以 http:// 或 https:// 开头",
            },
            "max_chars": {
                "type": "integer",
                "description": f"返回正文的最大字符数，默认 {DEFAULT_MAX_CHARS}",
            },
        },
        "required": ["url"],
    },
}

registry.register(
    name="web_fetch",
    toolset="web",
    schema=WEB_FETCH_SCHEMA,
    handler=web_fetch,
    check_fn=_web_enabled,
    is_async=False,
    description=WEB_FETCH_SCHEMA["description"],
)
