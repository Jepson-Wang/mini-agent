"""[M1] 文件工具：read_file / write_file / list_dir。

和 web_fetch 一样，这是安全边界——**路径由模型说了算**。放任不管的话，模型
一句 read_file('.env') 就能把你的 API key 读出来，write_file('/etc/hosts', ...)
就能改系统文件。所以这个文件的核心不是「读写」，而是「把读写关进一个工作区沙箱」：

  所有路径都先 resolve()（会展开 .. 和符号链接），再校验它没有逃出工作区根目录。
  越界的一律拒绝。这就是 web_fetch 那套「解析后校验目标」在文件系统上的翻版。

工作区根目录由 config.workspace_root() 给出：环境变量 MINI_AGENT_WORKSPACE，
默认 <home>/workspace ——**不是启动时的当前目录**。这一条至关重要：沙箱边界
再严，根目录设成 cwd 也白搭，因为项目通常就是从仓库根启动的，.env 正好落在
沙箱里，上面那句 read_file('.env') 会原样成立。理由详见 config.DEFAULT_WORKSPACE_NAME。

读写只用标准库（pathlib），不引入任何依赖。
"""
from __future__ import annotations

import json
import threading
from array import array
from collections import OrderedDict
from pathlib import Path

from mini_agent.config import file_page_max_tokens, workspace_root
from mini_agent.context.tokens import (
    estimate_text,
    json_string_counts,
    tokens_from_counts,
)
from mini_agent.log import get_logger
from mini_agent.tools.registry import registry

logger = get_logger(__name__)

# ★ 扫描上限：建行号索引时最多读多少字节。分页的前提是"能读到后面"，所以这个
#   上限必须**大于**单页能返回的体量，否则大文件的后半段永远够不着。
#   8MB 是"够读完一个正常源码仓库里的单个文件"与"绝不把一个 10GB 日志读进内存"
#   之间的折中。超过它的文件：只有前 8MB 可分页，报告里会写明。
FILE_SCAN_MAX_BYTES = 8 * 1024 * 1024
# list_dir 一次最多列多少条
LIST_MAX_ENTRIES = 200

# 一页的**最小**额度：小于它，连元数据（路径/行号/note）都放不下，那就别读内容。
_MIN_PAGE_TOKENS = 256
# 元数据预留：路径、offset、total_lines、note 这些也要占 token，从正文预算里扣掉。
# 真正的保证由组装后的"精确复核"兜底（见 read_file）—— 预留只是让正文别选太多。
_META_RESERVE_TOKENS = 256

# 单行被按 token 截短时插在行内的标记。★ 这一行**不参与**逐字节还原
# （它替代了原文的一部分），所以"多页拼接 == 原文"这条承诺要排除它。
_LINE_TRUNCATED_MARKER = "…[单行超预算，已按 token 截短；该行剩余部分读不到]…"

# 头尾截短时，头部占多少（与 context.tokens.truncate_tool_output 同一取向：
# 长行的头通常是结构、尾通常是结尾，两头都比中间值钱）。
_HEAD_RATIO = 0.75

# 精确复核时最多丢几行。正常情况下 0 轮就够（逐行计费已经偏保守），
# 这个上限只是防止"元数据比预留还大"时无限循环。
_MAX_FIT_ROUNDS = 8


class FileToolError(Exception):
    """策略拒绝（越界、路径为空……）。会被转成 {"error": ...} 回给模型。"""


class _ReadFailure(Exception):
    """读文件阶段的失败（消息直接回给模型）。"""


def _err(message: str) -> str:
    """文件工具的错误出口：永远是 {"error": ...} 的合法 JSON 字符串。"""
    return json.dumps({"error": message}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 沙箱：所有路径都必须落在工作区根目录内
# ---------------------------------------------------------------------------

def _root() -> Path:
    """工作区根目录，失败翻成 FileToolError。

    config.workspace_root() 会 mkdir，而 mkdir 会抛 OSError（父路径是个文件、
    权限不足、磁盘满……）。不翻的话这个裸异常会一路穿过 read_file ——
    而本模块的契约是"错误一律是 {"error": ...} 的合法 JSON"。

    更要紧的是**错误信息里那条绝对路径**。registry.dispatch 会把异常文本包成
    Tool failed: ... 回给模型，那段文本跟着 tool_result 事件流到 Go、写进任务
    详情、最后回显给用户。`_rel()` 存在的全部理由就是不让绝对路径漏给模型，
    这条路径等于从后门把它送了出去。所以对外只给一句不含路径的话，
    真实原因（含路径）只进本地日志。
    """
    try:
        return workspace_root()
    except OSError as e:
        logger.error("工作区根目录不可用: %s: %s", type(e).__name__, e)
        raise FileToolError(
            f"工作区根目录不可用（{type(e).__name__}）。这是部署环境的问题，"
            f"不是这次调用的参数问题，换个路径重试没有用。"
        ) from e


def _resolve_in_workspace(path: str) -> Path:
    """把模型给的 path 解析成绝对路径，并确认它没逃出工作区。越界就抛 FileToolError。

    关键是 resolve()：它会把 '../../etc/passwd'、绝对路径、符号链接**全部展开**成
    真实路径，我们再用 is_relative_to 判断真实路径在不在根目录里。所以：
      - '../x'（相对越界）→ 展开后在根外 → 拒
      - '/etc/passwd'（绝对路径）→ root / 绝对路径 = 绝对路径 → 在根外 → 拒
      - 指向根外的符号链接 → 展开后在根外 → 拒
    """
    if not path or not str(path).strip():
        raise FileToolError("path 不能为空")
    root = _root()
    candidate = (root / path).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise FileToolError(
            f"拒绝访问工作区外的路径: {path!r}。文件工具只能在工作区内读写。"
        )
    return candidate


def _rel(p: Path) -> str:
    """把绝对路径显示成相对工作区的形式，不向模型泄露绝对路径。

    兜底返回文件名而不是 str(p)：走到这里说明这个路径**算不出**相对形式
    （根目录没了、或者它压根不在根下面），那正是最不该把绝对路径吐出去的时候。
    只给个文件名，模型认得出是哪个文件，也不会知道它在磁盘的哪儿。
    """
    try:
        return str(p.relative_to(_root())).replace("\\", "/")
    except (ValueError, FileToolError):
        return p.name


# ---------------------------------------------------------------------------
# 行索引 + 缓存
# ---------------------------------------------------------------------------

def _line_offsets(raw: bytes) -> array:
    """每行**起始**的字节偏移。只按 \\n 切。

    ★ 不用 str.splitlines()。 它还会在 \\v \\f \\x1c-\\x1e \\x85 \\u2028 \\u2029
      处切分，于是行号和编辑器 / grep 对不上（grep 只数 \\n）。而且 splitlines()
      会丢掉 \\r 和末尾的换行，"多页拼起来 == 原文"这条承诺当场不成立。

    ★ 行尾（\\n）属于该行。 保留它，拼接才能逐字节还原原文。

    ★ 字节偏移必是字符边界。 \\n 是 ASCII，不可能出现在多字节序列内部 —— 所以
      按字节切出来的行切片可以单独解码，不会把一个汉字劈成两半。

    文件以 \\n 结尾时，最后那个偏移指向文件尾（一个空行）—— 不算一行，
    否则行号会比 grep 多 1。
    """
    if not raw:
        return array("q")
    offs = array("q", [0])
    start = 0
    n = len(raw)
    while True:
        i = raw.find(b"\n", start)
        if i < 0:
            break
        offs.append(i + 1)
        start = i + 1
    if len(offs) > 1 and offs[-1] >= n:
        offs.pop()
    return offs


# 行索引缓存：键 = (绝对路径, mtime_ns, size)，值 = (原始字节, 行偏移, 是否超扫描上限, 末行是否残缺)
#
# ★ 为什么要有。 没有它，翻完一个 8MB 文件要把 8MB 读 N 次（N = 页数），
#   还要每次对整个文件 splitlines()。修完"预算按转义后算"之后页面变小、
#   页数变多，这笔开销被放大得更明显。
#
# ★ 键里带 mtime_ns 和 size，文件一改就自动失效。假设：同一纳秒内被改写
#   **且**大小不变的编辑不会被察觉 —— 实际不可能发生，但这是个明确假设。
#
# ★ 内存。 最多 4 份，每份的原始字节 ≤ 8MB，加上行偏移数组（array('q')，
#   8 字节/行）。工作区文件本来就完全暴露给模型，所以这不引入新的泄露类别，
#   但文件内容在内存里活得更久了 —— 这是有意的权衡，写在这里以免被忘掉。
_CACHE_LOCK = threading.Lock()
_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_CACHE_MAX_ENTRIES = 4


def _load_index(target: Path, display_path: str) -> tuple[bytes, array, bool, bool]:
    """读文件并建行索引。返回 (raw, offsets, scan_truncated, partial_last)。

    ★ 容错解码。 文件超过扫描上限时，切点可能落在一个多字节字符中间 ——
      那时整份 raw 解不出 UTF-8。以前这会被当成"这是二进制文件"，整个文件
      都读不了（一个 9MB 的中文文件直接被判死刑）。现在区分两种情况：
        - 错误在**尾巴**（unexpected end of data 且正好到 raw 末尾）且确实
          超了扫描上限 → 只丢掉被切碎的尾巴（e.start 必是字符边界），文件照读；
        - 其它解码失败 → 照旧报"不是 UTF-8 文本文件"。
    """
    try:
        st = target.stat()
    except OSError as e:
        raise _ReadFailure(f"读取失败: {type(e).__name__}: {e}") from e

    key = (str(target), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit

    try:
        with target.open("rb") as f:
            raw = f.read(FILE_SCAN_MAX_BYTES + 1)   # 多读 1 字节判断是否超扫描上限
    except OSError as e:
        raise _ReadFailure(f"读取失败: {type(e).__name__}: {e}") from e

    scan_truncated = len(raw) > FILE_SCAN_MAX_BYTES
    raw = raw[:FILE_SCAN_MAX_BYTES]

    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as e:
        tail_cut = (
            scan_truncated
            and e.reason == "unexpected end of data"
            and e.end == len(raw)
        )
        if not tail_cut:
            raise _ReadFailure(
                f"不是 UTF-8 文本文件（可能是二进制）: {display_path}"
            ) from e
        raw = raw[:e.start]        # e.start 必是字符边界

    offsets = _line_offsets(raw)
    # 文件被扫描上限切在行中间时，最后一行是不完整的。
    partial_last = bool(scan_truncated and offsets and not raw.endswith(b"\n"))

    value = (raw, offsets, scan_truncated, partial_last)
    with _CACHE_LOCK:
        _CACHE[key] = value
        while len(_CACHE) > _CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return value


def _decode_line(raw: bytes, offsets: array, idx: int) -> str:
    """第 idx 行（0 起）的文本。

    ★ 行切片以 \\n 结尾（\\n 是 ASCII，必是字符边界），单独解码不会切碎多字节
      字符。唯一没有行尾的是**最后一行** —— 而它在建索引时已经做过容错处理
      （被切碎的尾巴丢掉了），所以这里也安全。
    """
    start = offsets[idx]
    end = offsets[idx + 1] if idx + 1 < len(offsets) else len(raw)
    return raw[start:end].decode("utf-8")


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

def _as_int(value, name: str) -> int | None:
    """把模型给的参数转成 int；转不了（或 bool）返回 None，调用方回 error JSON。

    ★ 接受**整数值的浮点**（5.0 / "5.0"）：模型偶尔这么填，直接拒绝等于让它
      原样重试 —— 而它给的就是 5，里面没有可改的信息。

    ★ bool 要单独排掉：它是 int 的子类，True 会被当成 1（offset=1，恰好合法但
      完全不是模型的意思），False 会被当成 0 → offset < 1 → 报错。

    ★ name 用来定位是哪个参数坏了（debug 级日志）：模型填的参数五花八门，
      出错时要能一眼看出是 offset 还是 limit。
    """
    n = _to_int(value)
    if n is None:
        logger.debug("工具参数 %s 不是整数: %r", name, value)
    return n


def _to_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except ValueError:
            pass
        try:
            f = float(s)
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def _fit_line_to_budget(line: str, budget_tokens: int) -> tuple[str, bool]:
    """把一行压到预算内（按 **JSON 转义后** 的代价计）。返回 (行文本, 是否被截短)。

    ★ 按转义后的代价二分：引号/反斜杠会膨胀，按原文估会低估。

    ★ 头尾各留一半：长行（压缩过的 JS、单行 JSON）通常头是结构、尾是结尾，
      两头都比中间值钱。

    ★ 这一行被截短后**不可还原** —— 它的剩余部分没有任何分页入口能拿到
      （分页是按行的）。note 里会说明。
    """
    marker = _LINE_TRUNCATED_MARKER

    def cost(text: str) -> int:
        cjk, other = json_string_counts(text)
        return tokens_from_counts(cjk, other)

    if cost(line) <= budget_tokens:
        return line, False

    marker_cost = cost(marker)
    if marker_cost >= budget_tokens:
        # 连标记都放不下 —— 没有更小的表达方式了。
        return marker, True

    def build(k: int) -> str:
        head = int(k * _HEAD_RATIO)
        tail = k - head
        return line[:head] + marker + (line[len(line) - tail:] if tail else "")

    lo, hi = 0, len(line)      # 不变式：build(lo) 放得下
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(build(mid)) <= budget_tokens:
            lo = mid
        else:
            hi = mid - 1
    return build(lo), True


def _compose_page(
    *,
    display_path: str,
    offset: int,
    limit: int | None,
    total_lines: int,
    start: int,
    picked: list[str],
    trimmed: bool,
    scan_truncated: bool,
    partial_last: bool,
    cut_by_budget: bool,
) -> dict:
    """把"这一页读到了哪些行"组装成最终 JSON 的各个字段。

    ★ 正文用 "".join(picked) —— 每行自带行尾 \\n，所以拼起来就是原文。
    ★ 元数据排在正文**前面**：运行时的工具输出截断保留 75% 头 / 25% 尾，
      元数据若在尾部会被切掉，模型就不知道自己还能翻页 —— 那等于没有分页。
    """
    consumed = len(picked)
    has_more = (start + consumed) < total_lines
    next_offset = (start + consumed + 1) if has_more else None
    body = "".join(picked)

    out: dict = {
        "path": display_path,
        "offset": offset,
        "limit": limit,
        "total_lines": total_lines,
        "has_more": has_more,
        "chars": len(body),
        "truncated": bool(has_more or scan_truncated or trimmed),
    }
    if next_offset is not None:
        out["next_offset"] = next_offset

    notes: list[str] = []
    if cut_by_budget and has_more and next_offset is not None:
        notes.append(
            f"…[分页截断：本页读到此为止（原文件第 {next_offset} 行起还有内容），"
            f"用 offset={next_offset} 继续读取]…"
        )
    if trimmed:
        notes.append(
            "…[分页截断：本页有一行超过单页预算，该行已按 token 截短，"
            "它的剩余部分读不到（分页按行进行，没有更细的入口）]…"
        )
    if partial_last:
        notes.append(
            "…[分页截断：文件超过扫描上限，最后一行可能不完整]…"
        )
    if scan_truncated and not has_more:
        notes.append(
            f"…[分页截断：文件超过扫描上限 {FILE_SCAN_MAX_BYTES} 字节，"
            f"更后面的内容无法读取]…"
        )
    if notes:
        out["note"] = " ".join(notes)
    out["text"] = body
    return out


def _budget_too_small(display_path: str, offset: int, total_lines: int) -> str:
    """本轮额度连最小的一页都放不下：不读内容，返回合法 JSON。

    ★ has_more=true 且 next_offset 指向**同一页**（不是下一页）—— 这一轮
      一个字都没读，下一轮额度重置后重来同一页即可。
    ★ 返回合法 JSON 而不是让运行时截断：截断会把 JSON 截成两半，模型
      拿到的是无法解析的碎片，而这里给的是一句清楚的话。
    """
    out = {
        "path": display_path,
        "offset": offset,
        "limit": None,
        "total_lines": total_lines,
        "has_more": True,
        "next_offset": offset,
        "chars": 0,
        "truncated": False,
        "note": (
            "…[分页截断：本轮工具输出预算不足，这一页没有读取；"
            "请在下一轮重新调用该工具]…"
        ),
        "text": "",
    }
    return json.dumps(out, ensure_ascii=False)


def read_file(
    path: str,
    offset: int = 1,
    limit: int | None = None,
    *,
    _budget_tokens: int | None = None,
) -> str:
    """读取工作区内一个 UTF-8 文本文件，返回内容（JSON 字符串）。

    ★ 大文件按**行**分页。 offset 是 1 起的行号，limit 是最多返回多少行
      （None = 返回到本页 token 预算用完为止）。返回里带 total_lines / has_more /
      next_offset，模型拿 offset=next_offset 就能接着读。

    为什么必须能分页：截断 + 不可续读 = 信息**永久**丢失。模型读一个 1MB 的文件，
    拿到前 256KB 之后就没有下一步了 —— 它不知道后面还有、也没法去拿。分页把
    "读不到"变成"再读一页"。

    ★ 预算按**最终 JSON 输出**算，不是按原文。 输出是 JSON，引号/反斜杠/换行
      都变成两个字符；按原文估会低估最多一倍（引号密集的文件实测膨胀 1.2x），
      页预算因此被击穿，运行时会在 read_file 说"这就是全部"（has_more=false）
      **之后**又截一刀 —— 模型收到"没有下一页了，可内容明显被截"这种自相矛盾
      的信号，转而去翻不存在的页。

    ★ 首行同样受预算约束。 以前第一行是无条件放行的（`if picked and ...`），
      于是一行 100KB 的压缩 JS 能把整页撑到 3 万 token。现在首行超预算就按
      token 头尾截短，并在 note 里说明。

    ★ _budget_tokens 是运行时注入的**本轮剩余额度**（见 registry 的
      budget_aware）。工具知道自己的输出形状，能自己把结果收进额度里；
      运行时事后截断做不到 —— 截了就是半个 JSON，而且工具已经对模型承诺过
      "这就是全部"。它不出现在 schema 里：模型看不见、也不该看见。

    ★ 元数据排在正文**前面**。 因为运行时的工具输出截断保留 75% 头 / 25% 尾，
      元数据若在尾部会被切掉，模型就不知道自己还能翻页 —— 那等于没有分页。

    ★ 正文**逐字**返回（不掺标记、不改内容）：多页拼起来必须与原文逐字节
      相等，否则模型拿到的就是一份被污染过的文件。**例外**：被 token 截短的
      超长行、以及被扫描上限切掉的尾巴 —— 它们没有分页入口，本来就还原不了，
      note 里会写明。
    """
    off = _as_int(offset, "offset")
    if off is None or off < 1:
        return _err(f"offset 必须是 >= 1 的整数，收到 {offset!r}")
    lim: int | None = None
    if limit is not None:
        lim = _as_int(limit, "limit")
        if lim is None or lim < 1:
            return _err(f"limit 必须是 >= 1 的整数，收到 {limit!r}")

    try:
        target = _resolve_in_workspace(path)
    except FileToolError as e:
        return _err(str(e))

    if not target.exists():
        return _err(f"文件不存在: {path}")
    if target.is_dir():
        return _err(f"这是目录不是文件: {path}（列目录请用 list_dir）")

    try:
        raw, offsets, scan_truncated, partial_last = _load_index(target, path)
    except _ReadFailure as e:
        return _err(str(e))

    total_lines = len(offsets)

    # 有效额度 = 页预算（config 里已被钳到 ≤ 单次上限）与本轮剩余额度取小。
    cap = file_page_max_tokens()
    if _budget_tokens is not None:
        cap = min(cap, int(_budget_tokens))
    if cap < _MIN_PAGE_TOKENS:
        return _budget_too_small(_rel(target), off, total_lines)

    start = off - 1
    body_budget = max(1, cap - _META_RESERVE_TOKENS)

    picked: list[str] = []
    trimmed = False
    cut_by_budget = False
    cjk_used = 0
    other_used = 0
    idx = start
    while idx < total_lines:
        if lim is not None and len(picked) >= lim:
            break
        line = _decode_line(raw, offsets, idx)
        lc, lo = json_string_counts(line)
        # 行之间的 "\n" 在 JSON 里是 2 个 ASCII 字符；正文外层还有 2 个引号。
        sep_other = 2 if picked else 0
        quote_other = 2
        prospective = tokens_from_counts(
            cjk_used + lc,
            other_used + lo + sep_other + quote_other,
        )
        if prospective > body_budget:
            if not picked:
                # 首行就超预算：按 token 头尾截短它（首行不再"无条件放行"）。
                line, trimmed = _fit_line_to_budget(line, body_budget)
                picked.append(line)
                idx += 1
            cut_by_budget = True
            break
        picked.append(line)
        cjk_used += lc
        other_used += lo
        idx += 1

    out = _compose_page(
        display_path=_rel(target),
        offset=off,
        limit=lim,
        total_lines=total_lines,
        start=start,
        picked=picked,
        trimmed=trimmed,
        scan_truncated=scan_truncated,
        partial_last=partial_last,
        cut_by_budget=cut_by_budget,
    )

    # ★ 精确复核：最终 JSON 不得超额度。 逐行计费已经偏保守（留了元数据预留），
    #   这一步是**保证** —— 它让"页永远 ≤ min(单次上限, 本轮剩余)"成为事实
    #   而不是估算，运行时也就永远不会截断 read_file 的页。
    for _ in range(_MAX_FIT_ROUNDS):
        if estimate_text(json.dumps(out, ensure_ascii=False)) <= cap:
            return json.dumps(out, ensure_ascii=False)
        if len(picked) <= 1:
            break
        picked.pop()
        out = _compose_page(
            display_path=_rel(target),
            offset=off,
            limit=lim,
            total_lines=total_lines,
            start=start,
            picked=picked,
            trimmed=trimmed,
            scan_truncated=scan_truncated,
            partial_last=partial_last,
            cut_by_budget=cut_by_budget,
        )
    return json.dumps(out, ensure_ascii=False)


def write_file(path: str, content: str) -> str:
    """把 content 写入工作区内的文件（覆盖已有内容），返回写入字节数。

    父目录不存在会自动创建（仍限定在工作区内）。
    """
    if not isinstance(content, str):
        return _err(f"content 必须是字符串，收到 {type(content).__name__}")
    try:
        target = _resolve_in_workspace(path)
    except FileToolError as e:
        return _err(str(e))

    if target.is_dir():
        return _err(f"目标是一个目录，不能当文件写: {path}")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        target.write_bytes(data)
    except OSError as e:
        return _err(f"写入失败: {type(e).__name__}: {e}")

    logger.info("write_file 写入 %s（%d 字节）", _rel(target), len(data))
    return json.dumps({"path": _rel(target), "bytes": len(data), "ok": True}, ensure_ascii=False)


def list_dir(path: str = ".") -> str:
    """列出工作区内某个目录的条目（文件/子目录），返回 JSON。"""
    try:
        target = _resolve_in_workspace(path)
    except FileToolError as e:
        return _err(str(e))

    if not target.exists():
        return _err(f"目录不存在: {path}")
    if not target.is_dir():
        return _err(f"不是目录: {path}（读文件请用 read_file）")

    entries: list[dict] = []
    truncated = False
    try:
        # 目录在前、同类按名排序，方便模型阅读
        for child in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
            if len(entries) >= LIST_MAX_ENTRIES:
                truncated = True
                break
            is_dir = child.is_dir()
            size = None
            if not is_dir:
                try:
                    size = child.stat().st_size
                except OSError:
                    size = None
            entries.append({"name": child.name, "type": "dir" if is_dir else "file", "size": size})
    except OSError as e:
        return _err(f"列目录失败: {type(e).__name__}: {e}")

    return json.dumps(
        {"path": _rel(target), "count": len(entries), "truncated": truncated, "entries": entries},
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 自注册（必须在模块顶层——discover_builtin_tools 靠 AST 扫的就是这些调用）
# ---------------------------------------------------------------------------

READ_FILE_SCHEMA = {
    "name": "read_file",
    "description": (
        "读取工作区内一个 UTF-8 文本文件的内容。路径相对工作区根目录。"
        "默认读取**整个文件**，不需要任何额外参数。"
        "只有当返回的 has_more 为 true 时，才用 offset=next_offset 接着读下一页"
        "（offset 是 1 起的行号，limit 是最多读多少行）；has_more 为 false 时"
        "说明文件已经读完，再传 offset/limit 只会读到空内容。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作区的文件路径，如 notes/a.txt"},
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "从第几行开始读（1 起）。默认 1。"
                    "仅在返回的 has_more 为 true 时，用它接上 next_offset 续读。"
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "最多读多少行。不填则读到本页容量上限为止。"
                    "仅在需要精确取一段时使用。"
                ),
            },
        },
        "required": ["path"],
    },
}

WRITE_FILE_SCHEMA = {
    "name": "write_file",
    "description": "把文本写入工作区内的文件（覆盖已有内容，父目录会自动创建）。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作区的文件路径"},
            "content": {"type": "string", "description": "要写入的完整文本内容"},
        },
        "required": ["path", "content"],
    },
}

LIST_DIR_SCHEMA = {
    "name": "list_dir",
    "description": "列出工作区内某个目录下的文件和子目录。默认列工作区根目录。",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作区的目录路径，默认 '.'"},
        },
        "required": [],
    },
}

# 不设 check_fn：安全性由工作区沙箱保证（越界一律拒），不靠开关。
# 若想更保守，可给 write_file 单独加一个 MINI_AGENT_ALLOW_WRITE 门控。
#
# ★ read_file 声明 budget_aware=True：它要接收运行时注入的"本轮剩余额度"，
#   据此把这一页读小，免得运行时事后截断（截了就是半个 JSON，而且工具已经
#   对模型承诺过"这就是全部"）。**不声明就收不到** —— 见 registry.dispatch。
registry.register(name="read_file", toolset="file", schema=READ_FILE_SCHEMA,
                  handler=read_file, description=READ_FILE_SCHEMA["description"],
                  budget_aware=True)
registry.register(name="write_file", toolset="file", schema=WRITE_FILE_SCHEMA,
                  handler=write_file, description=WRITE_FILE_SCHEMA["description"])
registry.register(name="list_dir", toolset="file", schema=LIST_DIR_SCHEMA,
                  handler=list_dir, description=LIST_DIR_SCHEMA["description"])
