"""task_uid 重试幂等：同一个 task_uid 的重发接着跑，不同 task_uid 才是新任务。

对应三个场景：
  A. agent 进程被杀后重发 —— 在途 + 同 uid，接着跑；
  B. 流中断但 agent 还活着 —— 取消不封口，重发同 uid 接着跑，用户消息只有一条；
  C. 调用方放弃旧任务 —— 在途 + 新 uid，惰性封口后记新任务。
"""
from __future__ import annotations

import json

import pytest

from mini_agent.agent import (
    CANCELLED_MARKER,
    INTERRUPTED_MARKER,
    Agent,
    TaskCancelled,
    _BUDGET_EXHAUSTED,
)
from mini_agent.schema import Message, ToolCall
from mini_agent.tools.registry import registry
from tests.conftest import FakeMessage


class FakeToolCall:
    def __init__(self, call_id: str, name: str, args: dict):
        self.id = call_id
        self.type = "function"
        self.function = type("F", (), {"name": name, "arguments": json.dumps(args)})()


@pytest.fixture
def counting_tool():
    """记录被真正执行了几次的工具；用完摘掉（注册表是模块级单例）。"""
    calls: list[str] = []

    def handler(text=""):
        calls.append(text)
        return f"ran:{text}"

    registry.register(
        name="idem_tool",
        toolset="idemtest",
        description="计数工具",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
        handler=handler,
    )
    yield calls
    registry._tools.pop("idem_tool", None)


def _users(db, sid):
    return [m for m in db.recover(sid) if m.role == "user"]


def _seed_in_flight(db, sid, task_uid="t1", executed=True):
    """造一个崩在工具执行之后的在途 transcript：幂等表有结果但没有 tool 消息。"""
    db.ensure_session(sid)
    db.append_message(sid, Message(role="user", content="做事", task_uid=task_uid))
    seq = db.append_message(sid, Message(
        role="assistant",
        tool_calls=[ToolCall(id="call_1", name="idem_tool", arguments={"text": "x"})],
    ))
    if executed:
        db.record_executed_key(sid, seq, 0, "call_1", {"content": "ran:x"})
    return seq


# 1. 同 task_uid + 在途：不重记用户消息，已执行的工具不重跑
def test_same_task_in_flight_continues_without_second_user_message(
    fake_llm, db, counting_tool
):
    _seed_in_flight(db, "s1")
    llm = fake_llm([FakeMessage(content="完成")])
    agent = Agent(db=db, toolset={"idemtest"})

    out = agent.run_conversation("s1", "做事", task_uid="t1")

    assert out["final_response"] == "完成"
    assert len(_users(db, "s1")) == 1
    assert counting_tool == []                       # 工具没被再执行
    assert len(llm.calls) == 1
    # 模型看到的是幂等表回填的真结果
    assert [m["content"] for m in llm.calls[0]["messages"] if m["role"] == "tool"] == ["ran:x"]


# 2. 场景 B：取消不封口，同 uid 重发接着跑
def test_cancel_with_task_uid_does_not_seal_and_retry_continues(
    fake_llm, db, counting_tool
):
    fake_llm([
        FakeMessage(tool_calls=[FakeToolCall("c1", "idem_tool", {"text": "x"})]),
        FakeMessage(content="最终答案"),
    ])
    agent = Agent(db=db, toolset={"idemtest"})

    # 工具真正执行过之后才取消（落在第二次模型调用之前）
    def cancel_after_tool():
        return bool(counting_tool)

    with pytest.raises(TaskCancelled):
        agent.run_conversation(
            "s1", "做事", task_uid="t1", cancel_check=cancel_after_tool
        )

    history = db.recover("s1")
    assert all(m.content != CANCELLED_MARKER for m in history)
    assert history[-1].role == "tool"                # 仍在途，没封口
    assert counting_tool == ["x"]

    out = agent.run_conversation("s1", "做事", task_uid="t1")   # Go 重发

    assert out["final_response"] == "最终答案"
    assert len(_users(db, "s1")) == 1
    assert counting_tool == ["x"]                    # 没重跑


# 3. 场景 C：新 uid + 在途 → 惰性封口，再记新任务
def test_new_task_uid_lazily_seals_in_flight_turn(fake_llm, db, counting_tool):
    _seed_in_flight(db, "s1", task_uid="t1")
    fake_llm([FakeMessage(content="新答案")])
    agent = Agent(db=db, toolset={"idemtest"})

    out = agent.run_conversation("s1", "新问题", task_uid="t2")

    assert out["final_response"] == "新答案"
    history = db.recover("s1")
    roles = [m.role for m in history]
    assert roles == ["user", "assistant", "tool", "assistant", "user", "assistant"]
    assert history[3].content == INTERRUPTED_MARKER
    assert history[4].content == "新问题"
    assert history[4].task_uid == "t2"
    assert history[5].content == "新答案"


# 4. 同 uid 已完成：直接返回已有答案，不调 LLM
def test_same_task_already_finished_returns_existing_answer(fake_llm, db):
    llm = fake_llm([FakeMessage(content="第一次的答案")])
    agent = Agent(db=db)
    agent.run_conversation("s1", "问", task_uid="t1")
    before = db.recover("s1")
    assert len(llm.calls) == 1

    out = agent.run_conversation("s1", "问", task_uid="t1")   # 重复请求

    assert out == {"final_response": "第一次的答案", "completed": True, "used_turns": 0}
    assert len(llm.calls) == 1                                 # 没再调 LLM
    assert len(db.recover("s1")) == len(before)                # 没追加消息


def test_same_task_sealed_by_marker_is_treated_as_unfinished(fake_llm, db):
    """同 uid 但末条是封口标记：按未完成任务重试，不重记用户消息。"""
    db.ensure_session("s1")
    db.append_message("s1", Message(role="user", content="问", task_uid="t1"))
    db.append_message("s1", Message(role="assistant", content=CANCELLED_MARKER))
    llm = fake_llm([FakeMessage(content="补上的答案")])

    out = Agent(db=db).run_conversation("s1", "问", task_uid="t1")

    assert out["final_response"] == "补上的答案"
    assert len(llm.calls) == 1
    assert len(_users(db, "s1")) == 1


# 5. 压缩后最新 user 不在视图里，last_user_task_uid 仍能找到
def test_last_user_task_uid_survives_compaction(db):
    sid = db.create_session()
    db.append_message(sid, Message(role="user", content="u0"))
    db.append_message(sid, Message(role="assistant", content="a0"))
    db.append_message(sid, Message(role="user", content="u1", task_uid="t1"))
    boundary = db.append_message(sid, Message(role="assistant", content="a1"))
    # first_kept_seq 落在 u1 之后：u1 被折进摘要，不在视图里
    assert db.append_compaction(sid, boundary, "摘要") is True

    ctx = db.load_context(sid)
    assert all(m.content != "u1" for m in ctx.messages)
    assert db.last_user_task_uid(sid) == "t1"


# 6. 最新 user 行损坏 → None，不抛
def test_last_user_task_uid_corrupt_row_returns_none(db, caplog):
    sid = db.create_session()
    seq = db.append_message(sid, Message(role="user", content="u", task_uid="t1"))
    db.conn.execute(
        "UPDATE messages SET content = ? WHERE session_id = ? AND seq = ?;",
        ('{"role": "user", "content": ', sid, seq),
    )

    with caplog.at_level("WARNING"):
        assert db.last_user_task_uid(sid) is None
    assert "损坏" in caplog.text


def test_last_user_task_uid_none_cases(db):
    assert db.last_user_task_uid("不存在的会话") is None
    sid = db.create_session()
    db.append_message(sid, Message(role="user", content="旧行，没有 task_uid"))
    assert db.last_user_task_uid(sid) is None


# 7. 委派名额：同 uid 重发不清零，新 uid 清零
def test_spawn_budget_reset_follows_task_identity(fake_llm, db):
    agent = Agent(db=db)
    fake_llm([FakeMessage(content="a"), FakeMessage(content="b")])

    agent.run_conversation("s1", "q1", task_uid="t1")
    assert db.try_consume_spawn("s1", 4) is True
    assert db.session_lineage("s1")[2] == 1

    # 同一任务重发（已完成，直接返回）：不清零
    agent.run_conversation("s1", "q1", task_uid="t1")
    assert db.session_lineage("s1")[2] == 1

    # 新任务：清零
    agent.run_conversation("s1", "q2", task_uid="t2")
    assert db.session_lineage("s1")[2] == 0


def test_spawn_budget_kept_when_in_flight_task_is_retried(fake_llm, db, counting_tool):
    _seed_in_flight(db, "s1")
    assert db.try_consume_spawn("s1", 4) is True
    fake_llm([FakeMessage(content="完成")])

    Agent(db=db, toolset={"idemtest"}).run_conversation("s1", "做事", task_uid="t1")

    assert db.session_lineage("s1")[2] == 1


# 8. 无 task_uid：旧行为，取消当场封口
def test_cancel_without_task_uid_still_seals_eagerly(fake_llm, db):
    fake_llm([FakeMessage(content="不会走到")])
    agent = Agent(db=db)

    with pytest.raises(TaskCancelled):
        agent.run_conversation("s1", "q", cancel_check=lambda: True)

    history = db.recover("s1")
    assert history[-1].role == "assistant"
    assert history[-1].content == CANCELLED_MARKER
    assert _users(db, "s1")[0].task_uid is None


# 9. task_uid 不进请求体，且旧 JSON 仍能解析
def test_to_openai_omits_task_uid():
    msg = Message(role="user", content="hi", task_uid="t1")
    assert "task_uid" not in msg.to_openai()
    assert msg.to_openai() == {"role": "user", "content": "hi"}


def test_old_message_json_without_task_uid_parses():
    msg = Message.model_validate_json('{"role": "user", "content": "旧行"}')
    assert msg.task_uid is None


def test_task_uid_is_persisted_on_the_user_message(fake_llm, db):
    fake_llm([FakeMessage(content="ok")])
    Agent(db=db).run_conversation("s1", "q", task_uid="t9")
    assert db.last_user_task_uid("s1") == "t9"


# 10. 结局随终止消息落库：重放还原 completed，预算耗尽不能被报成成功
def _tool_msg(i=0):
    return FakeMessage(content=None, tool_calls=[FakeToolCall(f"c{i}", "idem_tool", {"text": "x"})])


def test_normal_completion_persists_completed_true(fake_llm, db):
    fake_llm([FakeMessage(content="答案")])
    Agent(db=db).run_conversation("s1", "问", task_uid="t1")
    last = db.recover("s1")[-1]
    assert last.role == "assistant" and last.completed is True


def test_budget_exhaustion_persists_false_and_replay_reports_incomplete(
    fake_llm, db, counting_tool
):
    # max_turns=2：2 次循环 + 1 次收尾，全部还想调工具
    llm = fake_llm([_tool_msg(0), _tool_msg(1), _tool_msg(2)])
    agent = Agent(db=db, toolset={"idemtest"}, max_turns=2)
    first = agent.run_conversation("s1", "做事", task_uid="t1")
    assert first["completed"] is False
    assert db.recover("s1")[-1].completed is False
    n_calls = len(llm.calls)

    out = agent.run_conversation("s1", "做事", task_uid="t1")

    assert out == {"final_response": _BUDGET_EXHAUSTED, "completed": False, "used_turns": 0}
    assert len(llm.calls) == n_calls                           # 重放不调 LLM


def test_budget_exhaustion_with_finishing_text_is_completed_on_replay(
    fake_llm, db, counting_tool
):
    llm = fake_llm([_tool_msg(0), _tool_msg(1), FakeMessage(content="收尾文本")])
    agent = Agent(db=db, toolset={"idemtest"}, max_turns=2)
    first = agent.run_conversation("s1", "做事", task_uid="t1")
    assert first["completed"] is True and first["final_response"] == "收尾文本"
    assert db.recover("s1")[-1].completed is True
    n_calls = len(llm.calls)

    out = agent.run_conversation("s1", "做事", task_uid="t1")

    assert out == {"final_response": "收尾文本", "completed": True, "used_turns": 0}
    assert len(llm.calls) == n_calls


@pytest.mark.parametrize("content,expected", [
    (_BUDGET_EXHAUSTED, False),
    ("普通文本", True),
])
def test_legacy_final_assistant_without_completed_falls_back_on_content(
    fake_llm, db, content, expected
):
    llm = fake_llm([])
    db.ensure_session("s1")
    db.append_message("s1", Message(role="user", content="问", task_uid="t1"))
    db.append_message("s1", Message(role="assistant", content=content))   # 旧行：无 completed
    assert db.recover("s1")[-1].completed is None

    out = Agent(db=db).run_conversation("s1", "问", task_uid="t1")

    assert out["completed"] is expected
    assert out["final_response"] == (content if expected else _BUDGET_EXHAUSTED)
    assert out["used_turns"] == 0
    assert len(llm.calls) == 0


def test_to_openai_omits_completed():
    msg = Message(role="assistant", content="hi", completed=False)
    assert "completed" not in msg.to_openai()
    assert msg.to_openai() == {"role": "assistant", "content": "hi"}
