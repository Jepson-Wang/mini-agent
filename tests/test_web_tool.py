"""web_search / web_fetch 测试：全部不联网。

  1. _call_deepseek 的契约测试（urlopen 被替换）——这个函数由用户手写，测试即规格
  2. handler 测试（_call_deepseek 被替换）
  3. ALLOW_WEB 门控
"""
from __future__ import annotations

import dataclasses
import io
import json
import urllib.error
import urllib.request

import pytest

from mini_agent.tools import registry as registry_mod
from mini_agent.tools.builtin import web_tool
from mini_agent.tools.registry import registry

KEY = "sk-test-SECRET"
BASE = "https://api.deepseek.com"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Urlopen:
    """记录 (req, timeout)；按预设返回响应或抛异常。"""

    def __init__(self):
        self.calls: list[tuple] = []
        self.response: bytes = b"{}"
        self.exc: Exception | None = None

    def __call__(self, req, timeout=None):
        self.calls.append((req, timeout))
        if self.exc is not None:
            raise self.exc
        return _FakeResp(self.response)


@pytest.fixture
def fake_urlopen(monkeypatch):
    fake = _Urlopen()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def _set_settings(monkeypatch, **kw):
    monkeypatch.setattr(
        web_tool, "settings", dataclasses.replace(web_tool.settings, **kw)
    )


@pytest.fixture(autouse=True)
def _default_settings(monkeypatch):
    _set_settings(monkeypatch, deepseek_api_key=KEY, base_url=BASE)


def _http_error(code: int, reason: str, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        f"{BASE}/v1/tools/search", code, reason, {}, fp=io.BytesIO(body)
    )


# ---------------------------------------------------------------------------
# 1. _call_deepseek 契约（Task 1 时应 FAIL: NotImplementedError）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("base_url", ["https://api.deepseek.com", "https://api.deepseek.com/"])
def test_call_deepseek_request_shape(monkeypatch, fake_urlopen, base_url):
    _set_settings(monkeypatch, base_url=base_url)
    fake_urlopen.response = b'{"results": []}'
    web_tool._call_deepseek("/v1/tools/search", {"query": "q", "count": 3})

    (req, timeout), = fake_urlopen.calls
    assert req.full_url == "https://api.deepseek.com/v1/tools/search"
    assert req.get_method() == "POST"
    assert req.get_header("Authorization") == f"Bearer {KEY}"
    # urllib 会把头名规范成首字母大写其余小写，所以是 "Content-type"
    assert req.get_header("Content-type") == "application/json"
    assert json.loads(req.data) == {"query": "q", "count": 3}
    assert timeout == web_tool.TIMEOUT_SECONDS


def test_call_deepseek_missing_key_does_not_send(monkeypatch, fake_urlopen):
    _set_settings(monkeypatch, deepseek_api_key="")
    with pytest.raises(web_tool.WebToolError):
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
    assert fake_urlopen.calls == []


def test_call_deepseek_http_error_with_json_body(fake_urlopen):
    fake_urlopen.exc = _http_error(
        402, "Payment Required", b'{"error":{"message":"Insufficient Balance"}}'
    )
    with pytest.raises(web_tool.WebToolError) as ei:
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
    msg = str(ei.value)
    assert "HTTP 402" in msg
    assert "Insufficient Balance" in msg
    assert "余额不足" in msg


def test_call_deepseek_http_error_non_json_body(fake_urlopen):
    fake_urlopen.exc = _http_error(502, "Bad Gateway", b"<html>bad gateway</html>")
    with pytest.raises(web_tool.WebToolError) as ei:
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
    msg = str(ei.value)
    assert "HTTP 502" in msg
    assert "Bad Gateway" in msg


def test_call_deepseek_network_error(fake_urlopen):
    fake_urlopen.exc = urllib.error.URLError("timed out")
    with pytest.raises(web_tool.WebToolError) as ei:
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
    assert "请求失败" in str(ei.value)


def test_call_deepseek_bare_timeout(fake_urlopen):
    # 读响应体时超时抛的是裸 TimeoutError，不会被包成 URLError
    fake_urlopen.exc = TimeoutError("The read operation timed out")
    with pytest.raises(web_tool.WebToolError) as ei:
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
    assert "请求失败" in str(ei.value)


# b"[]" 是合法 JSON 但不是 dict —— handler 会对它调 .get()，必须在出口挡掉
@pytest.mark.parametrize("body", [b"not json", b"[]"])
def test_call_deepseek_invalid_json_response(fake_urlopen, body):
    fake_urlopen.response = body
    with pytest.raises(web_tool.WebToolError):
        web_tool._call_deepseek("/v1/tools/search", {"query": "q"})


def test_call_deepseek_error_never_contains_key(fake_urlopen):
    excs = [
        _http_error(402, "Payment Required", b'{"error":{"message":"Insufficient Balance"}}'),
        _http_error(502, "Bad Gateway", b"<html>bad gateway</html>"),
        urllib.error.URLError("timed out"),
    ]
    for exc in excs:
        fake_urlopen.exc = exc
        with pytest.raises(web_tool.WebToolError) as ei:
            web_tool._call_deepseek("/v1/tools/search", {"query": "q"})
        assert KEY not in str(ei.value)


# ---------------------------------------------------------------------------
# 2. handler
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_call(monkeypatch):
    """替换 _call_deepseek：记录调用，返回 fake_call.response 或抛 fake_call.exc。"""
    class _Call:
        calls: list[tuple] = []
        response: dict = {}
        exc: Exception | None = None

    c = _Call()
    c.calls = []

    def _fake(path, body):
        c.calls.append((path, body))
        if c.exc is not None:
            raise c.exc
        return c.response

    monkeypatch.setattr(web_tool, "_call_deepseek", _fake)
    return c


def test_web_search_picks_fields_and_clamps_count(fake_call):
    fake_call.response = {"results": [
        {"title": "A", "url": "https://a.com", "snippet": "sa", "date": "2026-01-01", "extra": "x"},
        {"title": "B", "url": "", "snippet": "dropped"},
        {"url": "https://c.com"},
    ]}
    out = json.loads(web_tool.web_search("hello", max_results=99))

    (path, body), = fake_call.calls
    assert path == "/v1/tools/search"
    assert body["count"] == 10
    assert out["count"] == 2
    for r in out["results"]:
        assert set(r) == {"title", "url", "snippet", "date"}
    assert [r["url"] for r in out["results"]] == ["https://a.com", "https://c.com"]


def test_web_search_rejects_long_query_locally(fake_call):
    out = json.loads(web_tool.web_search("x" * 129))
    assert "error" in out
    assert "128" in out["error"]
    assert fake_call.calls == []


def test_web_search_empty_results_has_note(fake_call):
    fake_call.response = {"results": []}
    out = json.loads(web_tool.web_search("hello"))
    assert out["results"] == []
    assert out["count"] == 0
    assert out["note"]


def test_web_search_malformed_results(fake_call):
    fake_call.response = {"results": "oops"}
    assert "error" in json.loads(web_tool.web_search("hello"))


def test_web_search_wraps_web_tool_error(fake_call):
    fake_call.exc = web_tool.WebToolError("HTTP 429: x")
    assert json.loads(web_tool.web_search("hello")) == {"error": "HTTP 429: x"}


def test_web_fetch_truncates(fake_call):
    fake_call.response = {"title": "T", "content": "a" * 100}
    out = json.loads(web_tool.web_fetch("https://example.com", max_chars=10))
    assert out["truncated"] is True
    assert out["chars"] == 10
    assert out["text"] == "a" * 10
    assert fake_call.calls[0][0] == "/v1/tools/fetch"


def test_web_fetch_rejects_non_http_scheme(fake_call):
    out = json.loads(web_tool.web_fetch("file:///etc/passwd"))
    assert "error" in out
    assert fake_call.calls == []


# ---------------------------------------------------------------------------
# 3. 门控
# ---------------------------------------------------------------------------

def test_web_tools_hidden_without_allow_web(monkeypatch):
    registry_mod.discover_builtin_tools()
    snapshot = dict(registry._tools)
    try:
        def names():
            return {d["function"]["name"] for d in registry.get_definitions({"web"})}

        monkeypatch.delenv("ALLOW_WEB", raising=False)
        assert not names() & {"web_search", "web_fetch"}

        monkeypatch.setenv("ALLOW_WEB", "1")
        assert {"web_search", "web_fetch"} <= names()
    finally:
        registry._tools.clear()
        registry._tools.update(snapshot)
