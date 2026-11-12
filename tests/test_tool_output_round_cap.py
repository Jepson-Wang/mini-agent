"""一轮内工具输出的**总量**上限：接线 + 幂等一致性 + 配置 + 两个入口。

要堵的缺口：单次工具输出有上限（见 test_tool_output_cap.py），但一轮里多个
tool_call 的**合计**没有上限。模型一轮并行要 10 个文件时，每个都在单次上限内，
合计却能顶满整个窗口 —— 而"最新一轮永远不压缩"是硬规则（模型还没读过的工具
结果不能被总结掉），压缩救不了它，400 兜底也压不动。

所以这里补的是**总闸**：在工具结果进上下文之前就把这一轮的合计按住。
"""
from __future__ import annotations

import dataclasses
import json
import sys

import pytest

from mini_agent.agent import Agent, _ROUND_BUDGET_EXHAUSTED_MARKER
from mini_agent.context.tokens import estimate_text
from mini_agent.tools import registry as registry_mod
from mini_agent.tools.registry import registry
from tests.conftest import FakeMessage

# 每个工具返回的固定内容：6000 个 ASCII 字符 ≈ 1800 token
BIG = "x" * 6000


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_registry():
    registry_mod.discover_builtin_tools()
    snapshot = dict(registry._tools)
    try:
        yield registry
    finally:
        registry._tools.clear()
        registry._tools.update(snapshot)


def _tc(call_id, name, arguments):
    return type("TC", (), {
        "id": call_id, "type": "function",
        "function": type("F", (), {"name": name, "arguments": json.dumps(arguments)})(),
    })()


def _tool_call_msg(call_ids, name="big"):
    """一条带多个 tool_call 的 assistant 消息。"""
    return FakeMessage(
        content=None,
        tool_calls=[_tc(cid, name, {}) for cid in call_ids],
    )


def _run_round(isolated_registry, fake_llm, db, round_cap, per_call=None, sid="sess_round"):
    """一轮里并发调 n 个工具（每个返回 BIG）。返回该轮的 tool 消息列表。"""
    isolated_registry.register(
        name="big", toolset="cap", schema={"description": "x"},
        handler=lambda: BIG,
    )
    fake_llm([_tool_call_msg(["c1", "c2", "c3"]), FakeMessage(content="done")])
    agent = Agent(
        db=db, toolset={"cap"},
        max_tool_output_tokens=per_call,
        max_tool_output_round_tokens=round_cap,
    )
    agent.run_conversation(sid, "go")
    return [m for m in db.recover(sid) if m.role == "tool"]


# ---------------------------------------------------------------------------
# 1. 总闸：合计被按住
# ---------------------------------------------------------------------------

def test_round_budget_bounds_the_total_of_one_round(isolated_registry, fake_llm, db):
    """一轮 3 个工具各 1800 token，预算 1000 → 合计被压到预算附近。"""
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=1000)

    assert len(tool_msgs) == 3
    # 第一个拿到全部额度，被截断；后两个预算耗尽，只剩占位
    assert estimate_text(tool_msgs[0].content) <= 1000
    assert "运行时截断" in tool_msgs[0].content
    assert tool_msgs[1].content == _ROUND_BUDGET_EXHAUSTED_MARKER
    assert tool_msgs[2].content == _ROUND_BUDGET_EXHAUSTED_MARKER


def test_non_marker_outputs_alone_stay_within_the_budget(isolated_registry, fake_llm, db):
    """非占位的输出合计 ≤ 预算（占位是"这个工具没拿到额度"的信号，不计入）。"""
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=4000)

    real = [m for m in tool_msgs if m.content != _ROUND_BUDGET_EXHAUSTED_MARKER]
    assert real, "预算 4000 装得下前两个工具，不该全是占位"
    assert sum(estimate_text(m.content) for m in real) <= 4000


def test_budget_is_shared_across_the_round_not_given_to_each_tool(
    isolated_registry, fake_llm, db
):
    """贪心：第一个工具把预算吃掉大半，第二个只能拿剩下的。

    这是"按调用顺序分配"的设计：先到先得。模型一轮并行要 10 个文件时，
    全部拿到各 1/10 的额度不如"前面几个拿够、后面几个明确没拿到"——
    后者模型知道该重新单独调用。
    """
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=4000)

    # 第一个工具 1800 token（未超预算，原样保留）
    assert estimate_text(tool_msgs[0].content) == estimate_text(BIG)
    # 第二个还剩 2200，也装得下 1800
    assert estimate_text(tool_msgs[1].content) == estimate_text(BIG)
    # 第三个只剩 400 → 被截断
    assert estimate_text(tool_msgs[2].content) <= 400
    assert "运行时截断" in tool_msgs[2].content


def test_effective_cap_is_the_smaller_of_per_call_and_remaining(
    isolated_registry, fake_llm, db
):
    """两道闸取更严的那道。

    单次上限是**每个工具各自**的天花板（不共享），轮次总闸才是共享的那一份。
    这里单次 500 < 轮次剩余，所以每个工具都按 500 截断。
    """
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=4000, per_call=500)

    assert all(estimate_text(m.content) <= 500 for m in tool_msgs)
    assert all("运行时截断" in m.content for m in tool_msgs)
    # 总闸没被触到（3×500=1500 < 4000），所以没有一个拿到占位
    assert all(m.content != _ROUND_BUDGET_EXHAUSTED_MARKER for m in tool_msgs)


def test_round_budget_bites_when_the_per_call_cap_leaves_room(
    isolated_registry, fake_llm, db
):
    """单次上限很宽松时，共享的轮次总闸接管。

    单次 3000（每个工具 1800 装得下）→ 三个都能过单次闸；
    但轮次总闸 2000 → 第二个被压到"剩余额度"，第三个没额度了。
    """
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=2000, per_call=3000)

    # 第一个 1800，原样保留（单次闸 3000 宽松，总闸还剩 2000）
    assert estimate_text(tool_msgs[0].content) == estimate_text(BIG)
    # 第二个只剩 200 额度 → 按 200 截断（不是按单次闸的 3000）
    assert estimate_text(tool_msgs[1].content) <= 200
    assert "运行时截断" in tool_msgs[1].content
    # 第三个额度用尽 → 占位
    assert tool_msgs[2].content == _ROUND_BUDGET_EXHAUSTED_MARKER


def test_budget_resets_every_round(isolated_registry, fake_llm, db):
    """预算是**每轮**的，不跨轮累积。"""
    isolated_registry.register(
        name="big", toolset="cap", schema={"description": "x"},
        handler=lambda: BIG,
    )
    fake_llm([
        _tool_call_msg(["c1"]), FakeMessage(content="done"),
        _tool_call_msg(["c2"]), FakeMessage(content="done again"),
    ])
    agent = Agent(
        db=db, toolset={"cap"},
        max_tool_output_round_tokens=4000,
    )
    agent.run_conversation("sess_reset", "第一轮")
    agent.run_conversation("sess_reset", "第二轮")

    tool_msgs = [m for m in db.recover("sess_reset") if m.role == "tool"]
    assert len(tool_msgs) == 2
    # 第二轮的工具拿到了完整额度（第一轮用掉的没有扣到第二轮头上）
    assert estimate_text(tool_msgs[1].content) == estimate_text(BIG)


def test_no_round_budget_means_byte_identical_behaviour(
    isolated_registry, fake_llm, db
):
    """不配总闸 → 输出逐字节不变（加这个闸不能改变既有行为）。"""
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=None)

    assert all(m.content == BIG for m in tool_msgs)


# ---------------------------------------------------------------------------
# 2. 幂等一致性：幂等表 / transcript / recover 三者必须逐字节相等
# ---------------------------------------------------------------------------

def test_executed_key_matches_transcript_and_recover_backfills_the_same_bytes(
    isolated_registry, fake_llm, db
):
    """截断后的内容必须同时进幂等表和 transcript。

    这是最关键的不变量：崩在两次写之间时，recover 从幂等表补回的是模型
    本来会看到的那份。若幂等表存全文、transcript 存截断版，补回来的就是
    另一个答案 —— 同一次调用有两种答案。
    """
    sid = "sess_round"
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=1000, sid=sid)
    assistant_seq = db.conn.execute(
        "SELECT seq FROM messages WHERE session_id=? AND role='assistant' "
        "ORDER BY seq LIMIT 1", (sid,),
    ).fetchone()["seq"]

    for idx, msg in enumerate(tool_msgs):
        cached = db.get_executed_result(sid, assistant_seq, idx, f"c{idx + 1}")
        assert cached["content"] == msg.content

    # 模拟崩溃：幂等表记了、tool 消息没落库
    with db._conn_lock:
        db.conn.execute("DELETE FROM messages WHERE session_id=? AND role='tool'", (sid,))
        db.conn.commit()
    revived = [m for m in db.recover(sid) if m.role == "tool"]
    assert [m.content for m in revived] == [m.content for m in tool_msgs]


def test_budget_exhausted_placeholder_is_still_recorded_in_the_idempotency_table(
    isolated_registry, fake_llm, db
):
    """预算耗尽的那条**也要**进幂等表。

    工具已经跑过（可能有副作用），必须留下"跑过、结果被省略"的记录 ——
    否则崩溃恢复会以为它没跑过，把有副作用的工具重跑一遍。
    """
    sid = "sess_round"
    tool_msgs = _run_round(isolated_registry, fake_llm, db, round_cap=1000, sid=sid)
    assistant_seq = db.conn.execute(
        "SELECT seq FROM messages WHERE session_id=? AND role='assistant' "
        "ORDER BY seq LIMIT 1", (sid,),
    ).fetchone()["seq"]

    cached = db.get_executed_result(sid, assistant_seq, 1, "c2")
    assert cached["content"] == _ROUND_BUDGET_EXHAUSTED_MARKER


# ---------------------------------------------------------------------------
# 3. 事件：tool_result 发的是截断后的内容
# ---------------------------------------------------------------------------

def test_tool_result_event_carries_the_truncated_content(
    isolated_registry, fake_llm, db
):
    isolated_registry.register(
        name="big", toolset="cap", schema={"description": "x"},
        handler=lambda: BIG,
    )
    fake_llm([_tool_call_msg(["c1", "c2"]), FakeMessage(content="done")])
    events = []
    agent = Agent(
        db=db, toolset={"cap"}, max_tool_output_round_tokens=1000,
    )
    agent.run_conversation("sess_ev", "go", on_event=lambda k, p: events.append((k, p)))

    results = [json.loads(p) for k, p in events if k == "tool_result"]
    assert len(results) == 2
    assert estimate_text(results[0]["content"]) <= 1000
    assert results[1]["content"] == _ROUND_BUDGET_EXHAUSTED_MARKER


# ---------------------------------------------------------------------------
# 4. 配置
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_env(monkeypatch):
    for k in (
        "MINI_AGENT_CONTEXT_WINDOW",
        "MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS",
        "MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS",
    ):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _load():
    from mini_agent.config import _load_settings

    return _load_settings()


def test_default_is_context_window_over_four(clean_env):
    s = _load()
    assert s.context_window == 128_000
    assert s.tool_output_round_max_tokens == s.context_window // 4 == 32_000


def test_round_default_follows_context_window(clean_env):
    clean_env.setenv("MINI_AGENT_CONTEXT_WINDOW", "50000")
    assert _load().tool_output_round_max_tokens == 12_500


def test_round_default_is_never_below_the_per_call_cap(clean_env):
    """★ 轮次总闸的默认值不小于单次上限。

    否则一轮的总额度比一个工具的额度还小，单次上限就形同虚设 —— 哪怕只调一个
    工具也会被总闸截短。那是"配了单次上限却没生效"的静默坑。
    窗口小、单次上限被显式调大时就会撞上（例：window=8000、cap=2500）。
    """
    clean_env.setenv("MINI_AGENT_CONTEXT_WINDOW", "8000")
    clean_env.setenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", "2500")

    s = _load()
    assert s.tool_output_max_tokens == 2500
    assert s.tool_output_round_max_tokens == 2500


def test_direct_settings_also_keep_the_round_cap_above_the_per_call_cap():
    from mini_agent.config import Settings

    s = Settings(deepseek_api_key="x", context_window=8000, tool_output_max_tokens=2500)
    assert s.tool_output_round_max_tokens == 2500


def test_directly_constructed_settings_also_derive_the_round_default():
    """不经 _load_settings、直接构造 Settings 时，默认值同样随 context_window 推出。

    回归：字段曾写死 —— 直接构造 Settings(context_window=50_000) 拿到的总闸
    比窗口的 1/4 大得多，"最新一轮装得进尾部"的保证悄悄失效。
    """
    from mini_agent.config import Settings

    assert Settings(deepseek_api_key="x", context_window=50_000).tool_output_round_max_tokens == 12_500
    assert Settings(deepseek_api_key="x", context_window=5).tool_output_round_max_tokens == 1
    assert Settings(deepseek_api_key="x", tool_output_round_max_tokens=777).tool_output_round_max_tokens == 777


def test_explicit_env_overrides(clean_env):
    clean_env.setenv("MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS", "3000")
    assert _load().tool_output_round_max_tokens == 3000


@pytest.mark.parametrize("raw", ["0", "-1", "abc"])
def test_invalid_env_falls_back_to_default(clean_env, raw):
    clean_env.setenv("MINI_AGENT_CONTEXT_WINDOW", "50000")
    clean_env.setenv("MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS", raw)
    assert _load().tool_output_round_max_tokens == 12_500


# ---------------------------------------------------------------------------
# 5. 两个入口都把配置传进了 Agent
# ---------------------------------------------------------------------------

def test_cli_passes_round_cap_to_agent(tmp_path, monkeypatch):
    import mini_agent.__main__ as M

    seen = {}

    class Spy(Agent):
        def __init__(self, **kw):
            seen.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(M, "settings", dataclasses.replace(
        M.settings, home=tmp_path, deepseek_api_key="dummy",
        tool_output_round_max_tokens=4321))
    monkeypatch.setattr(M, "Agent", Spy)
    monkeypatch.setattr("builtins.input", lambda *a: "exit")
    monkeypatch.setattr(sys, "argv", ["mini_agent"])
    M.main()
    assert seen["max_tool_output_round_tokens"] == 4321


def test_grpc_serve_passes_round_cap_to_agent(tmp_path, monkeypatch):
    import mini_agent.grpcserver.server as S

    seen = {}

    class Stop(Exception):
        pass

    def spy(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(S, "settings", dataclasses.replace(
        S.settings, home=tmp_path, deepseek_api_key="dummy",
        tool_output_round_max_tokens=4321))
    monkeypatch.setattr(S, "Agent", spy)
    with pytest.raises(Stop):
        S.serve(port=0, host="127.0.0.1", token="")
    assert seen["max_tool_output_round_tokens"] == 4321
