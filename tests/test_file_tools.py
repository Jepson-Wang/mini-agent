"""[M1] 文件工具测试 —— 重点是沙箱：模型不能读写工作区之外。

直接 import handler 调用（绕过 dispatch），因为要测的是工具本身的逻辑。
每个测试把 MINI_AGENT_WORKSPACE 指到临时目录，绝不碰真实文件系统。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mini_agent.tools.builtin import file_tools
from mini_agent.tools.builtin.file_tools import list_dir, read_file, write_file
from mini_agent.tools.registry import registry


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """把工作区根目录钉在一个临时目录。"""
    monkeypatch.setenv("MINI_AGENT_WORKSPACE", str(tmp_path))
    return tmp_path


@pytest.fixture
def page_budget(monkeypatch):
    """钉住 read_file 的一页 token 上限（默认由 context_window 推出，这里要小值才分页）。"""
    def _set(tokens: int):
        monkeypatch.setenv("MINI_AGENT_FILE_PAGE_MAX_TOKENS", str(tokens))
    return _set


# ---------------------------------------------------------------------------
# 正常读写
# ---------------------------------------------------------------------------

def test_write_then_read_roundtrip(ws):
    w = json.loads(write_file("notes/hello.txt", "你好，世界"))
    assert w["ok"] is True
    assert w["path"] == "notes/hello.txt"      # 相对工作区，正斜杠
    assert (ws / "notes" / "hello.txt").exists()   # 父目录被自动创建

    r = json.loads(read_file("notes/hello.txt"))
    assert r["text"] == "你好，世界"
    assert r["truncated"] is False


def test_read_missing_file(ws):
    assert "不存在" in json.loads(read_file("nope.txt"))["error"]


def test_read_directory_is_error(ws):
    (ws / "sub").mkdir()
    assert "目录" in json.loads(read_file("sub"))["error"]


def test_read_non_utf8_is_error(ws):
    (ws / "bin.dat").write_bytes(b"\xff\xfe\x00\x01\x80")
    assert "UTF-8" in json.loads(read_file("bin.dat"))["error"]


def test_list_dir(ws):
    (ws / "a.txt").write_text("x", encoding="utf-8")
    (ws / "sub").mkdir()
    out = json.loads(list_dir("."))
    names = {e["name"]: e["type"] for e in out["entries"]}
    assert names == {"a.txt": "file", "sub": "dir"}


def test_write_rejects_non_string_content(ws):
    assert "字符串" in json.loads(write_file("x.txt", 123))["error"]


# ---------------------------------------------------------------------------
# 分页：大文件必须能读到后面，且多页拼起来与原文逐字节相等
# ---------------------------------------------------------------------------

def test_small_file_is_returned_whole_with_no_pagination(ws, page_budget):
    """小文件一次读完，truncated/has_more 都是 false。"""
    page_budget(10_000)
    # ★ 用 write_bytes 而不是 write_text：Windows 的文本模式会把 \n 写成 \r\n，
    #   文件内容随平台而变，断言就没法钉死"逐字节还原"这条契约了。
    (ws / "small.txt").write_bytes("第一行\n第二行\n第三行".encode("utf-8"))

    out = json.loads(read_file("small.txt"))
    assert out["text"] == "第一行\n第二行\n第三行"
    assert out["truncated"] is False
    assert out["has_more"] is False
    assert out["total_lines"] == 3
    assert out["offset"] == 1
    assert "next_offset" not in out


def test_big_file_is_paged_and_can_be_read_to_the_end(ws, page_budget):
    """★ 核心用例：多页读完整个文件，拼起来与原文**逐字节**相等。

    这是分页存在的全部意义：以前 read_file 截断到 256KB 就结束了，后面那部分
    模型永远拿不到 —— 截断 + 不可续读 = 信息永久丢失。
    """
    page_budget(500)
    lines = [f"第 {i} 行 " + "内容" * 20 for i in range(1, 121)]
    original = "\n".join(lines) + "\n"   # 带结尾换行 —— 正常文件长这样
    (ws / "big.txt").write_bytes(original.encode("utf-8"))

    pages = []
    offset = 1
    for _ in range(100):                  # 最多 100 页，够读完
        out = json.loads(read_file("big.txt", offset=offset))
        pages.append(out)
        assert out["total_lines"] == 120
        if not out["has_more"]:
            break
        offset = out["next_offset"]

    assert len(pages) > 1, "预算这么小，不可能一页读完"
    assert pages[-1]["has_more"] is False
    # 无重叠、无缺口：拼起来与原文逐字节相等。
    # ★ 用 "".join —— 每行自带行尾 \n，再 join 就会多插换行。
    assert "".join(p["text"] for p in pages) == original


def test_next_offset_points_at_the_first_unread_line(ws, page_budget):
    page_budget(400)
    lines = [f"第 {i} 行 " + "内容" * 20 for i in range(1, 121)]
    (ws / "big.txt").write_bytes(("\n".join(lines)).encode("utf-8"))

    first = json.loads(read_file("big.txt"))
    assert first["has_more"] is True
    assert first["next_offset"] > 1

    second = json.loads(read_file("big.txt", offset=first["next_offset"]))
    assert second["offset"] == first["next_offset"]
    # 第二页的第一行就是第一页之后的那一行（无重叠、无缺口）
    assert second["text"].splitlines()[0] == lines[first["next_offset"] - 1]


def test_explicit_limit_returns_exactly_that_many_lines(ws, page_budget):
    page_budget(10_000)
    (ws / "n.txt").write_text("\n".join(f"行{i}" for i in range(1, 11)), encoding="utf-8")

    out = json.loads(read_file("n.txt", limit=3))
    assert out["text"].splitlines() == ["行1", "行2", "行3"]
    assert out["has_more"] is True
    assert out["next_offset"] == 4
    assert out["limit"] == 3


def test_offset_beyond_end_returns_empty_page(ws, page_budget):
    page_budget(10_000)
    (ws / "s.txt").write_text("只有一行", encoding="utf-8")

    out = json.loads(read_file("s.txt", offset=99))
    assert out["text"] == ""
    assert out["has_more"] is False
    assert out["total_lines"] == 1


@pytest.mark.parametrize("bad", ["abc", 0, -1, True, None])
def test_invalid_offset_is_an_error_json(ws, page_budget, bad):
    page_budget(10_000)
    (ws / "s.txt").write_text("x", encoding="utf-8")

    out = json.loads(read_file("s.txt", offset=bad))
    assert "error" in out
    assert "offset" in out["error"]


@pytest.mark.parametrize("bad", ["abc", 0, -1, True])
def test_invalid_limit_is_an_error_json(ws, page_budget, bad):
    page_budget(10_000)
    (ws / "s.txt").write_text("x", encoding="utf-8")

    out = json.loads(read_file("s.txt", limit=bad))
    assert "error" in out
    assert "limit" in out["error"]


def test_pagination_metadata_comes_before_the_text(ws, page_budget):
    """元数据必须在正文**前面**。

    运行时的工具输出截断保留 75% 头 / 25% 尾：元数据若在尾部会被切掉，
    模型就不知道自己还能翻页 —— 那等于没有分页。
    """
    page_budget(400)
    (ws / "big.txt").write_bytes(("\n".join(f"第 {i} 行 " + "内容" * 20
                                           for i in range(1, 121))).encode("utf-8"))

    raw = read_file("big.txt")
    parsed = json.loads(raw)
    keys = list(parsed.keys())
    assert keys.index("next_offset") < keys.index("text")
    assert keys.index("has_more") < keys.index("text")
    # 原始字节序里也是元数据在前（json.loads 保序）
    assert raw.index('"next_offset"') < raw.index('"text"')


def test_page_budget_comes_from_the_environment(ws, page_budget):
    """分页上限走环境变量，测试才能构造"一页有多小"的场景。"""
    page_budget(400)
    (ws / "big.txt").write_bytes(("\n".join(f"第 {i} 行 " + "内容" * 20
                                           for i in range(1, 121))).encode("utf-8"))
    small = json.loads(read_file("big.txt"))
    assert small["has_more"] is True

    page_budget(100_000)
    big = json.loads(read_file("big.txt"))
    assert big["has_more"] is False


def test_page_budget_never_exceeds_the_runtime_tool_output_cap(ws, page_budget,
                                                               monkeypatch):
    """★ 一页永远不超过运行时的单次上限。

    一页若比单次上限大，运行时会在 read_file 说"这就是全部"（has_more=false）
    **之后**把它截短 —— 模型收到自相矛盾的信号："没有下一页了，可内容明显被截了"，
    于是去猜 offset、翻并不存在的页。这是真机跑出来的教训。
    """
    page_budget(100_000)
    monkeypatch.setenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", "500")

    from mini_agent.config import file_page_max_tokens

    assert file_page_max_tokens() == 500      # 被单次上限压住


def test_page_budget_is_not_capped_when_it_is_already_smaller(ws, page_budget,
                                                               monkeypatch):
    """分页上限比单次上限小的时候，原样保留（两个旋钮仍然是独立的）。"""
    page_budget(200)
    monkeypatch.setenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", "5000")

    from mini_agent.config import file_page_max_tokens

    assert file_page_max_tokens() == 200


# ===========================================================================
# 下面这些是"分页 / 工具输出预算"链路的回归用例。
#
# 它们的共同主题：**工具输出不能超出自己声明的额度**。一旦超出，模型就会收到
# "没有下一页了，可内容明显被截"这种自相矛盾的信号，转而去翻不存在的页 ——
# 这正是分页要消灭的失败模式。
# ===========================================================================

# ---------------------------------------------------------------------------
# #1 页预算必须按**最终 JSON**算，不能按原文算
# ---------------------------------------------------------------------------

def test_quote_dense_content_does_not_break_the_page_budget(ws, page_budget):
    """★ 引号密集的文件：转义会让实际输出膨胀，页预算不能被击穿。

    输出是 JSON，引号/反斜杠都变成两个字符。按原文估会低估最多一倍 ——
    实测引号密集的内容膨胀 1.2x，于是"预算 10538 token 的页"实际产出
    13005 token，超过单次上限，运行时会在 has_more=false 之后又截一刀。
    """
    page_budget(1000)
    # 引号密集：每行 20 个 "key": "value",
    body = 'key": "value", ' * 20
    (ws / "q.json").write_bytes(("\n".join([body] * 200)).encode("utf-8"))

    raw = read_file("q.json")
    parsed = json.loads(raw)                      # 必须是合法 JSON
    from mini_agent.context.tokens import estimate_text

    assert estimate_text(raw) <= 1000, "最终 JSON 超出了页预算"
    assert parsed["has_more"] is True
    # 转义确实让内容膨胀了 —— 这正是要守住预算的原因
    assert estimate_text(raw) > estimate_text(parsed["text"])


def test_the_page_never_exceeds_the_runtime_per_call_cap(ws, page_budget,
                                                         monkeypatch):
    """页的有效额度不得越过运行时的单次上限（否则运行时事后截断）。"""
    page_budget(100_000)
    monkeypatch.setenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", "800")
    (ws / "f.txt").write_bytes(("行\n" * 5000).encode("utf-8"))

    from mini_agent.context.tokens import estimate_text

    raw = read_file("f.txt")
    assert estimate_text(raw) <= 800
    json.loads(raw)


# ---------------------------------------------------------------------------
# #2 单个长行不能绕过 token 预算
# ---------------------------------------------------------------------------

def test_a_single_huge_line_is_still_bounded(ws, page_budget):
    """★ 一行 100KB：不能因为"是第一行"就整行放行。

    以前首行是无条件入选的（`if picked and ...`），于是 100KB 的一行能撑出
    3 万 token，而 has_more 照样是 false —— 模型拿着一个被截断的"完整文件"。
    """
    page_budget(1000)
    (ws / "big.js").write_bytes(("x" * 100_000).encode("utf-8"))

    from mini_agent.context.tokens import estimate_text

    raw = read_file("big.js")
    parsed = json.loads(raw)
    assert estimate_text(raw) <= 1000
    assert parsed["has_more"] is False
    assert "note" in parsed, "超长的行被截短了，要说明"
    assert "截短" in parsed["note"]


# ---------------------------------------------------------------------------
# #3 扫描上限切到多字节字符中间时，只丢尾巴，不判二进制
# ---------------------------------------------------------------------------

def test_a_file_cut_in_the_middle_of_a_multibyte_char_is_still_readable(
        ws, page_budget, monkeypatch):
    """★ 切点落在汉字中间时，整个文件不该被判成"不是 UTF-8"。

    以前 raw[:SCAN_MAX] 可能把一个汉字劈成两半 → 解码失败 → 直接报
    "不是 UTF-8 文本文件"，一个 9MB 的中文文件就这么读不了。
    """
    page_budget(10_000)
    monkeypatch.setattr(file_tools, "FILE_SCAN_MAX_BYTES", 1001)
    # 1001 字节 = 333 个汉字(999 字节) + 半个汉字 → 切点落在多字节字符中间
    (ws / "cn.txt").write_bytes(("中" * 400).encode("utf-8"))

    out = json.loads(read_file("cn.txt"))
    assert "error" not in out, out
    assert "中" in out["text"]
    assert "note" in out and "扫描上限" in out["note"]


def test_a_genuinely_binary_file_is_still_rejected(ws, page_budget):
    """二进制文件照旧报错 —— 容错不能把"二进制"也放进来。"""
    page_budget(10_000)
    (ws / "bin.dat").write_bytes(b"\xff\xfe\x00\x01\x80\x81")

    out = json.loads(read_file("bin.dat"))
    assert "error" in out
    assert "UTF-8" in out["error"]


# ---------------------------------------------------------------------------
# #4 只按 \n 切行；多页拼接逐字节还原
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content", [
    "a\r\nb\r\nc\r\n",       # CRLF：\r 必须留在行尾，不能被吃掉
    "a\nb\n",               # 末尾换行：不能丢
    "a\nb",                 # 没有末尾换行
    "x" * 100 + "\n" + "y" * 50 + "\n",
])
def test_pages_reproduce_the_file_byte_for_byte(ws, page_budget, content):
    """★ 多页拼起来必须与原文**逐字节**相等（含 CRLF 与末尾换行）。"""
    page_budget(400)
    (ws / "f.txt").write_bytes(content.encode("utf-8"))

    pages = []
    offset = 1
    for _ in range(200):
        out = json.loads(read_file("f.txt", offset=offset))
        pages.append(out)
        if not out["has_more"]:
            break
        offset = out["next_offset"]

    assert "".join(p["text"] for p in pages) == content


def test_line_numbers_match_grep(ws, page_budget):
    """行号只数 \\n —— 与 grep / 编辑器一致。

    str.splitlines() 还会在 \\v \\f \\x1c-\\x1e \\x85 \\u2028 \\u2029 处切分，
    那些字符在 grep 眼里根本不是换行。
    """
    page_budget(10_000)
    # 每个"伪换行"分隔符之间都是同一行
    (ws / "odd.txt").write_bytes("a b c\x0cd\x85e".encode("utf-8"))

    out = json.loads(read_file("odd.txt"))
    assert out["total_lines"] == 1, "只有真正的 \\n 才是换行"
    assert out["text"] == "a b c\x0cd\x85e"


def test_crlf_file_keeps_its_carriage_returns(ws, page_budget):
    """CRLF 文件的行内容保留 \\r —— 拼接后才是原文。"""
    page_budget(10_000)
    (ws / "crlf.txt").write_bytes(b"a\r\nb\r\n")

    out = json.loads(read_file("crlf.txt"))
    assert out["text"] == "a\r\nb\r\n"
    assert out["total_lines"] == 2


# ---------------------------------------------------------------------------
# #5 工具感知本轮剩余额度
# ---------------------------------------------------------------------------

def test_page_shrinks_to_fit_the_injected_round_budget(ws, page_budget):
    """注入的剩余额度更小时，页面跟着缩小，且结果仍是合法 JSON。"""
    page_budget(10_000)
    (ws / "f.txt").write_bytes(("行\n" * 5000).encode("utf-8"))

    from mini_agent.context.tokens import estimate_text

    raw = read_file("f.txt", _budget_tokens=500)
    parsed = json.loads(raw)
    assert estimate_text(raw) <= 500
    assert parsed["has_more"] is True
    assert parsed["next_offset"] > 1


def test_budget_too_small_returns_a_valid_page_pointing_at_the_same_page(
        ws, page_budget):
    """额度小到连最小的一页都放不下：不读内容，但返回**合法 JSON**。

    指向**同一页**（不是下一页）—— 这一轮一个字都没读，下一轮额度重置后重来。
    """
    page_budget(10_000)
    (ws / "f.txt").write_bytes(("行\n" * 100).encode("utf-8"))

    out = json.loads(read_file("f.txt", offset=7, _budget_tokens=10))
    assert out["text"] == ""
    assert out["has_more"] is True
    assert out["next_offset"] == 7
    assert "预算不足" in out["note"]


def test_the_tools_own_marker_is_distinguishable_from_the_runtime_one(
        ws, page_budget):
    """★ read_file 自己的标记必须和运行时的截断标记**分得开**。

    两者说的是完全不同的两件事：
      "分页截断"    —— 工具按预算收窄了页面，这是**设计**：模型按 note 里的
                       offset=N 续读即可。
      "运行时截断"  —— 运行时在工具背后截了一刀，这是**事故**：JSON 被截成两半，
                       而且工具刚对模型承诺过"这就是全部"，信号自相矛盾。

    两者混用同一个词，就会有人说不出到底是谁干的 —— e2e 的分层断言
    （"工具自己的分页说明存在" 与 "运行时截断未发生"）也就无从判别。
    """
    page_budget(10_000)
    (ws / "f.txt").write_bytes(("行\n" * 5000).encode("utf-8"))

    raw = read_file("f.txt", _budget_tokens=500)
    parsed = json.loads(raw)
    assert parsed.get("note"), "页面被收窄了就该有 note"
    assert "分页截断" in parsed["note"]
    assert "运行时截断" not in raw, "工具自己的标记不能冒充运行时的截断标记"

    # 运行时那一侧用的确实是另一套文案（防止两边哪天又撞回一起）
    from mini_agent.context.tokens import truncate_tool_output

    out = truncate_tool_output("字" * 5000, 100, reason="per_call")
    assert "运行时截断" in out
    assert "分页截断" not in out


# ---------------------------------------------------------------------------
# #7a 参数解析
# ---------------------------------------------------------------------------

def test_as_int_accepts_integral_floats():
    """模型偶尔把 offset 填成 5.0 —— 那是 5，直接拒绝等于让它原样重试。"""
    from mini_agent.tools.builtin.file_tools import _as_int

    assert _as_int(5, "offset") == 5
    assert _as_int("5", "offset") == 5
    assert _as_int(5.0, "offset") == 5
    assert _as_int("5.0", "offset") == 5
    assert _as_int(True, "offset") is None      # bool 是 int 的子类，要单独排掉
    assert _as_int(5.5, "offset") is None
    assert _as_int("abc", "offset") is None


def test_error_message_names_the_offending_argument(ws, page_budget):
    page_budget(10_000)
    (ws / "s.txt").write_bytes(b"x")

    out = json.loads(read_file("s.txt", offset="abc"))
    assert "offset" in out["error"]


# ---------------------------------------------------------------------------
# #7c 行索引缓存
# ---------------------------------------------------------------------------

def test_paging_the_same_file_reads_it_from_disk_only_once(ws, page_budget,
                                                           monkeypatch):
    """★ 翻同一个文件的多页，全程只读盘一次。

    没有缓存的话，每翻一页都要重读最多 8MB 并对整个文件 split 一遍 ——
    翻完一个 1MB 的文件就是 N × 8MB 的 I/O。
    """
    page_budget(400)
    (ws / "f.txt").write_bytes(("行\n" * 5000).encode("utf-8"))

    reads = {"n": 0}
    real_open = Path.open

    def counting_open(self, *a, **kw):
        reads["n"] += 1
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", counting_open)

    offset = 1
    for _ in range(5):
        out = json.loads(read_file("f.txt", offset=offset))
        if not out["has_more"]:
            break
        offset = out["next_offset"]

    assert reads["n"] == 1, f"读了 {reads['n']} 次盘，应该只读 1 次"


def test_cache_is_invalidated_when_the_file_changes(ws, page_budget):
    """文件改了（mtime/size 变）→ 缓存失效 → 读到新内容。"""
    page_budget(10_000)
    target = ws / "f.txt"
    target.write_bytes(b"old\n")
    assert json.loads(read_file("f.txt"))["text"] == "old\n"

    target.write_bytes(b"new content\n")
    out = json.loads(read_file("f.txt"))
    assert out["text"] == "new content\n"


def test_registered_schema_exposes_the_pagination_parameters():
    """模型要看得见 offset/limit —— schema 里没有，模型就不会用。"""
    from mini_agent.tools import registry as registry_mod

    registry_mod.discover_builtin_tools()
    defs = registry.get_definitions(toolset={"file"})
    read_def = next(d for d in defs if d["function"]["name"] == "read_file")
    props = read_def["function"]["parameters"]["properties"]
    assert "offset" in props
    assert "limit" in props
    assert read_def["function"]["parameters"]["required"] == ["path"]


# ---------------------------------------------------------------------------
# 沙箱：越界一律拒（安全关键）
# ---------------------------------------------------------------------------

def test_read_rejects_parent_traversal(ws):
    """../ 逃出工作区 → 拒。模型不能用 ../../ 读到工作区外的文件。"""
    secret = ws.parent / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")

    out = json.loads(read_file("../secret.txt"))
    assert "工作区外" in out["error"]
    assert "TOP-SECRET" not in json.dumps(out, ensure_ascii=False)


def test_read_rejects_absolute_path_escape(ws):
    """绝对路径逃出工作区 → 拒。read_file('/etc/passwd') 这类要被挡住。"""
    secret = ws.parent / "abs_secret.txt"
    secret.write_text("SECRET", encoding="utf-8")

    out = json.loads(read_file(str(secret)))
    assert "工作区外" in out["error"]


def test_write_rejects_parent_traversal(ws):
    """写操作同样受沙箱约束：不能往工作区外覆盖文件。"""
    out = json.loads(write_file("../escaped.txt", "x"))
    assert "工作区外" in out["error"]
    assert not (ws.parent / "escaped.txt").exists()   # 确实没写出去


def test_empty_path_rejected(ws):
    assert "不能为空" in json.loads(read_file(""))["error"]


# ---------------------------------------------------------------------------
# 沙箱根目录本身（这一层出过事：边界对，根选错了）
# ---------------------------------------------------------------------------

def test_default_root_is_not_cwd(tmp_path, monkeypatch):
    """没设 MINI_AGENT_WORKSPACE 时，沙箱根**不能**是当前目录。

    这条是回归测试，护的是一个真实漏洞：根目录曾经默认 os.getcwd()，而进程
    通常就是从仓库根启动的，于是 .env 落在沙箱内 —— 模型一句 read_file('.env')
    就能把 API key 读出来并跟着回答回显给用户，正好是 file_tools 模块开头
    声称要防的那件事。边界（resolve + is_relative_to）一直是对的，错的是根。
    """
    from mini_agent.config import workspace_root

    monkeypatch.delenv("MINI_AGENT_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-should-not-be-readable",
                                   encoding="utf-8")

    assert workspace_root() != tmp_path.resolve()

    out = json.loads(read_file(".env"))
    assert "error" in out                       # 不存在 或 越界，都行
    assert "sk-should-not-be-readable" not in json.dumps(out, ensure_ascii=False)


def test_default_root_lives_under_home(monkeypatch):
    """默认沙箱挂在 <home>/workspace 下，和 state.db 是兄弟而不是祖先。

    是兄弟很关键：settings.home 本身当沙箱根的话，模型能直接 read_file('state.db')
    （虽然会因为不是 UTF-8 被挡回来）和 write_file('state.db', ...) 把库写坏。
    """
    from mini_agent.config import settings, workspace_root

    monkeypatch.delenv("MINI_AGENT_WORKSPACE", raising=False)
    root = workspace_root()
    assert root.parent == settings.home.resolve()
    assert root != settings.home.resolve()


def test_unusable_workspace_reports_json_not_raw_exception(tmp_path, monkeypatch):
    """工作区根目录建不出来时，三个工具都要给 {"error": ...}，且不带绝对路径。

    护的是一条真实的泄露路径：workspace_root() 内部会 mkdir，失败抛的是裸
    OSError。不接住的话它会穿过 read_file —— registry.dispatch 兜得住不至于
    打死 agent，但它会把异常文本包成 "Tool failed: ..." 回给模型，而那段文本
    里带着**绝对路径**，跟着 tool_result 事件流到 Go、写进任务详情、回显给用户。

    `_rel()` 存在的全部理由就是不让绝对路径漏给模型，这条路等于从后门送出去。
    """
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("我是个文件，不是目录", encoding="utf-8")
    monkeypatch.setenv("MINI_AGENT_WORKSPACE", str(blocker / "sub"))

    for label, call in [
        ("read_file", lambda: read_file("a.txt")),
        ("write_file", lambda: write_file("a.txt", "x")),
        ("list_dir", lambda: list_dir(".")),
    ]:
        out = call()                       # 不抛就是第一关过了
        parsed = json.loads(out)           # 一定是合法 JSON
        assert "error" in parsed, label
        assert str(tmp_path) not in out, f"{label} 把绝对路径漏出去了"
        assert "工作区根目录不可用" in parsed["error"], label
