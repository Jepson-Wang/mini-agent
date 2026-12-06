"""M4：子代理委派（delegate_task）。

蓝图里的验收标准有三条，这里逐条钉住：
  1. 主 agent 能 `delegate_task(goal=...)` 派生子 agent，子 agent 独立跑完，
     返回 summary 回填父；
  2. toolset ⊆ 父；
  3. 递归深度 = 1 拦截。

★ 委派的价值不在"多一个干活的"，而在**隔离**：父的上下文里只有 summary，
  子的探索过程落在子 session 的库里。这条不变量一旦破了，委派就变成了
  "把上下文撑爆的另一种写法" —— 所以下面一半的用例在盯隔离。
"""
from __future__ import annotations

import json

import pytest

from mini_agent.agent import Agent, TaskCancelled
from mini_agent.schema import Message
from mini_agent.delegate import (
    DELEGATE_TASK_NAME,
    handle_delegate_task,
)
from tests.conftest import FakeMessage


# ---------------------------------------------------------------------------
# 夹具与辅助
# ---------------------------------------------------------------------------

def _tc(call_id, name, arguments):
    """一个长得像 openai SDK 的 tool_call。"""
    return type("TC", (), {
        "id": call_id, "type": "function",
        "function": type("F", (), {
            "name": name, "arguments": json.dumps(arguments),
        })(),
    })()


def _delegate_call(goal="把目录扫一遍", context=None, toolsets=None, call_id="d1"):
    args = {"goal": goal}
    if context is not None:
        args["context"] = context
    if toolsets is not None:
        args["toolsets"] = toolsets
    return _tc(call_id, DELEGATE_TASK_NAME, args)


def _script(fake_llm, *, goal="把目录扫一遍", context=None, toolsets=None,
            n_calls=1, child_reply="子代理的总结", parent_reply="父的最终回答"):
    """父调一次委派 → 子答一次 → 父收尾。

    注意 fake_llm 脚本是**一条队列**：父的第 1 次调用先拿到委派指令，
    子代理的调用排在后面，父的第 2 次调用（收尾）排在最后。
    """
    script = [FakeMessage(content=None, tool_calls=[
        _delegate_call(goal=goal, context=context, toolsets=toolsets, call_id=f"d{i}")
        for i in range(n_calls)
    ])]
    script += [FakeMessage(content=child_reply)] * n_calls
    script.append(FakeMessage(content=parent_reply))
    return fake_llm(script)


def _tool_names(tools):
    return {t["function"]["name"] for t in (tools or [])}


def _parent_and_child(db, fake_llm, *, toolset=None, **kwargs):
    """跑一次委派，返回 (父 agent, llm, 父 session id)。"""
    toolset = toolset or {"file", "delegate"}
    llm = _script(fake_llm, **kwargs)
    agent = Agent(db=db, toolset=toolset)
    sid = db.create_session()
    agent.run_conversation(sid, "帮我查一下")
    return agent, llm, sid


def _delegate_result(db, sid):
    """父 transcript 里 delegate_task 那条 tool 消息的 JSON。

    ★ 工具名在 **assistant 的 tool_calls** 里，tool 消息本身只有结果内容 ——
      顺着 tool_call_id 配对才找得到（这也是 agent 自己的配对规则）。
    """
    rows, _seqs = db._load_rows(sid, from_seq=0)
    ids = {
        tc.id for m in rows if m.role == "assistant"
        for tc in (m.tool_calls or []) if tc.name == DELEGATE_TASK_NAME
    }
    for m in rows:
        if m.role == "tool" and m.tool_call_id in ids:
            return json.loads(m.content)
    raise AssertionError("父 transcript 里没有 delegate_task 的结果")


def _delegate_results(db, sid):
    """父 transcript 里所有 delegate_task 的结果（按出现顺序）。"""
    rows, _seqs = db._load_rows(sid, from_seq=0)
    ids = {
        tc.id for m in rows if m.role == "assistant"
        for tc in (m.tool_calls or []) if tc.name == DELEGATE_TASK_NAME
    }
    return [
        json.loads(m.content) for m in rows
        if m.role == "tool" and m.tool_call_id in ids
    ]


# ---------------------------------------------------------------------------
# 1. 接线：模型看得见 / 看不见
# ---------------------------------------------------------------------------

def test_delegate_task_is_exposed_to_the_model_when_the_toolset_allows(db):
    """toolset 里有 "delegate" → 模型看得见 delegate_task。"""
    agent = Agent(db=db, toolset={"file", "delegate"})
    defs = agent._tool_defs()
    names = _tool_names(defs)
    assert DELEGATE_TASK_NAME in names
    # 形状必须和注册表里的工具**完全一致**，否则 DeepSeek 会拒整个 tools 数组
    shape = next(d for d in defs if d["function"]["name"] == DELEGATE_TASK_NAME)
    assert shape["type"] == "function"
    assert shape["function"]["parameters"]["type"] == "object"
    assert "goal" in shape["function"]["parameters"]["properties"]
    assert shape["function"]["parameters"]["required"] == ["goal"]


def test_delegate_task_is_invisible_without_the_delegate_toolset(db):
    """toolset 里没有 "delegate" → 模型看不见它。"""
    agent = Agent(db=db, toolset={"file"})
    assert DELEGATE_TASK_NAME not in _tool_names(agent._tool_defs())


def test_the_tool_list_order_stays_stable(db):
    """★ tools 是请求前缀的一部分，顺序一变前缀缓存全失效。

    所以 delegate_task 插进来之后，整体仍然按名字有序 —— 和 registry 那边
    的排序规则一致。
    """
    agent = Agent(db=db, toolset={"file", "delegate"})
    names = [d["function"]["name"] for d in agent._tool_defs()]
    assert names == sorted(names)


# ---------------------------------------------------------------------------
# 2. 隔离：父只看得到 summary
# ---------------------------------------------------------------------------

def test_the_child_runs_in_its_own_session_with_the_lineage(db, fake_llm):
    """子会话是**新**的 session，挂在父会话下面（parent_session_id + depth）。"""
    _agent, _llm, sid = _parent_and_child(db, fake_llm)
    result = _delegate_result(db, sid)
    child_sid = result["child_session_id"]

    assert child_sid != sid
    parent_id, depth, _used = db.session_lineage(child_sid)
    assert parent_id == sid
    assert depth == 1
    assert db.session_exists(child_sid)


def test_the_child_sees_none_of_the_parent_history(db, fake_llm):
    """★ 子代理的请求里**没有**父的历史 —— 它是全新对话。"""
    _agent, llm, _sid = _parent_and_child(db, fake_llm, goal="数一数有多少个文件")

    # llm.calls[0] 是父的第一次调用，calls[1] 是子代理的调用
    child_msgs = llm.calls[1]["messages"]
    blob = json.dumps(child_msgs, ensure_ascii=False)
    assert "数一数有多少个文件" in blob          # 它收到了任务
    assert "帮我查一下" not in blob              # 但没有父的原始输入
    assert len(child_msgs) == 2                 # system + 任务本身，仅此而已


def test_the_parent_only_sees_the_summary(db, fake_llm):
    """父的上下文里只有 summary —— 子的中间过程**一条都不许漏进来**。"""
    _agent, llm, sid = _parent_and_child(db, fake_llm, child_reply="扫描完毕，共 3 个文件")

    result = _delegate_result(db, sid)
    assert result["summary"] == "扫描完毕，共 3 个文件"
    assert result["status"] == "completed"

    # 父的 transcript 里只有一条 tool 消息（委派结果本身）——
    # 子的中间过程一条都不许漏进来
    child_sid = result["child_session_id"]
    child_blob = json.dumps(
        [m.model_dump() for m in db.recover(child_sid)], ensure_ascii=False
    )
    assert "扫描完毕" in child_blob
    tool_msgs = [m for m in db.recover(sid) if m.role == "tool"]
    assert len(tool_msgs) == 1


def test_the_childs_tool_calls_are_not_in_the_parent_transcript(db, fake_llm):
    """子代理真的调了工具 → 那些结果只在子 session 里。"""
    from mini_agent.tools import registry as registry_mod
    from mini_agent.tools.registry import registry

    registry_mod.discover_builtin_tools()
    snapshot = dict(registry._tools)
    try:
        registry.register(
            name="peek", toolset="file", schema={"description": "x"},
            handler=lambda: "窥探到的东西",
        )
        llm = fake_llm([
            FakeMessage(content=None, tool_calls=[_delegate_call(call_id="d1")]),
            FakeMessage(content=None, tool_calls=[_tc("c1", "peek", {})]),
            FakeMessage(content="子代理总结"),
            FakeMessage(content="父的最终回答"),
        ])
        agent = Agent(db=db, toolset={"file", "delegate"})
        sid = db.create_session()
        agent.run_conversation(sid, "去查")

        result = _delegate_result(db, sid)
        parent_blob = json.dumps(
            [m.model_dump() for m in db.recover(sid)], ensure_ascii=False
        )
        assert "窥探到的东西" not in parent_blob, "子代理的工具输出漏进了父的上下文"
        child_blob = json.dumps(
            [m.model_dump() for m in db.recover(result["child_session_id"])],
            ensure_ascii=False,
        )
        assert "窥探到的东西" in child_blob
    finally:
        registry._tools.clear()
        registry._tools.update(snapshot)


# ---------------------------------------------------------------------------
# 3. toolset 父子交集
# ---------------------------------------------------------------------------

def test_the_child_toolset_is_a_subset_of_the_parent(db, fake_llm):
    """★ 子不得获得父没有的工具 —— 最小权限。"""
    _agent, llm, _sid = _parent_and_child(db, fake_llm)
    parent_names = _tool_names(llm.calls[0]["tools"])
    child_names = _tool_names(llm.calls[1]["tools"])
    assert child_names <= parent_names


def test_a_toolsets_the_parent_lacks_is_dropped_and_reported(db, fake_llm):
    """模型点名要一个父没有的 toolset → 丢掉，并**告诉模型**它没到手。"""
    _agent, _llm, sid = _parent_and_child(db, fake_llm, toolsets=["file", "shell"])
    result = _delegate_result(db, sid)
    assert result["child_toolsets"] == ["file"]
    assert "shell" in result["unavailable_toolsets"]


def test_the_child_cannot_delegate(db, fake_llm):
    """★ 禁递归的第一道闸：子代理的 tools 里没有 delegate_task。"""
    _agent, llm, _sid = _parent_and_child(db, fake_llm)
    assert DELEGATE_TASK_NAME not in _tool_names(llm.calls[1]["tools"])


# ---------------------------------------------------------------------------
# 4. 递归深度
# ---------------------------------------------------------------------------

def test_a_child_cannot_delegate_again(db):
    """★ 禁递归的第二道闸：depth 到顶就拒绝，哪怕模型硬调。"""
    root = db.create_session()
    child = db.create_session(parent_session_id=root, depth=1)
    agent = Agent(db=db, toolset={"file", "delegate"})

    out = json.loads(handle_delegate_task(
        agent, parent_session_id=child, args={"goal": "再往下派"},
    ))
    assert "error" in out
    assert "深度" in out["error"]
    assert out["max_depth"] == 1


def test_a_root_session_can_delegate(db, fake_llm):
    """对照组：depth=0 不受深度闸限制（它确实派成功了）。"""
    _agent, _llm, sid = _parent_and_child(db, fake_llm)
    result = _delegate_result(db, sid)
    assert "error" not in result


def test_delegation_is_refused_when_the_toolset_does_not_allow_it(db):
    """父没开委派 → 明确拒绝，而不是"未知工具"这种没头没脑的错。"""
    agent = Agent(db=db, toolset={"file"})
    sid = db.create_session()
    out = json.loads(handle_delegate_task(
        agent, parent_session_id=sid, args={"goal": "干活"},
    ))
    assert "error" in out
    assert "未启用" in out["error"]


# ---------------------------------------------------------------------------
# 5. spawn 预算（一个任务内全树共用一个池子）
# ---------------------------------------------------------------------------

def test_the_spawn_budget_is_enforced(db, fake_llm, monkeypatch):
    """★ 成本闸：一个任务内整棵树能开几个子代理是有上限的。"""
    monkeypatch.setenv("MINI_AGENT_DELEGATE_MAX_SPAWN", "2")
    llm = _script(fake_llm, n_calls=3)
    agent = Agent(db=db, toolset={"file", "delegate"})
    sid = db.create_session()
    agent.run_conversation(sid, "多派几个")

    rows, _seqs = db._load_rows(sid, from_seq=0)
    results = _delegate_results(db, sid)
    assert len(results) == 3
    assert "error" not in results[0]
    assert "error" not in results[1]
    assert "error" in results[2], "第三个子代理应该被预算挡住"
    assert "名额" in results[2]["error"]


def test_the_spawn_budget_is_recorded_on_the_root(db, fake_llm):
    """★ 预算记在**根**会话上 —— 每一层各记一份的话，限制形同虚设。"""
    _agent, _llm, sid = _parent_and_child(db, fake_llm)
    result = _delegate_result(db, sid)
    child_sid = result["child_session_id"]

    assert db.session_lineage(sid)[2] == 1, "根会话上应该记着已用的名额"
    assert db.session_lineage(child_sid)[2] == 0, "子会话自己不该记名额"
    assert db.root_session_id(child_sid) == sid


def test_the_spawn_budget_cannot_be_overspent_concurrently(db):
    """★ 原子性：并发委派不能超发名额。

    "读出来 +1 再写回去"在并发下会超发（两个都读到 0，都通过检查）。
    UPDATE ... WHERE 让数据库自己判并发。
    """
    root = db.create_session()
    assert db.try_consume_spawn(root, 2) is True
    assert db.try_consume_spawn(root, 2) is True
    assert db.try_consume_spawn(root, 2) is False


def test_the_spawn_budget_resets_for_each_new_task(db, fake_llm, monkeypatch):
    """★ 名额按任务计：同一会话的第二条用户输入拿到的是一份新的名额。"""
    monkeypatch.setenv("MINI_AGENT_DELEGATE_MAX_SPAWN", "1")
    # 两轮脚本接成一条队列：每轮 = 委派 -> 子答 -> 父收尾
    fake_llm([
        FakeMessage(content=None, tool_calls=[_delegate_call(call_id="a1")]),
        FakeMessage(content="子代理的总结"),
        FakeMessage(content="第一个任务完成"),
        FakeMessage(content=None, tool_calls=[_delegate_call(call_id="b1")]),
        FakeMessage(content="子代理的总结"),
        FakeMessage(content="第二个任务完成"),
    ])
    agent = Agent(db=db, toolset={"file", "delegate"})
    sid = db.create_session()

    agent.run_conversation(sid, "第一个任务")
    assert db.session_lineage(sid)[2] == 1

    agent.run_conversation(sid, "第二个任务")
    results = _delegate_results(db, sid)
    assert len(results) == 2
    assert "error" not in results[0]
    assert "error" not in results[1], "新任务应该拿到新的名额"
    assert db.session_lineage(sid)[2] == 1


def test_a_retried_task_keeps_its_spent_budget(db, fake_llm):
    """★ 重试不清零：崩溃后重发的是同一个任务，带着剩余名额继续。"""
    sid = db.create_session()
    # 上一次调用只记下了用户消息就崩了 -> 末条是 user -> in-flight
    db.append_message(sid, Message(role="user", content="去查一下"))
    assert db.try_consume_spawn(sid, 10) is True
    assert db.session_lineage(sid)[2] == 1

    fake_llm([FakeMessage(content="直接答了")])
    agent = Agent(db=db, toolset={"file", "delegate"})
    agent.run_conversation(sid, "去查一下")

    assert db.session_lineage(sid)[2] == 1, "重试不该把已花掉的名额清零"
    rows, _seqs = db._load_rows(sid, from_seq=0)
    assert [m.role for m in rows].count("user") == 1, "重试也不该重复记用户消息"


def test_reset_spawn_budget_is_idempotent_and_reopens_the_budget(db):
    """清零幂等；清零之后名额重新可用。"""
    root = db.create_session()
    assert db.try_consume_spawn(root, 1) is True
    assert db.try_consume_spawn(root, 1) is False

    db.reset_spawn_budget(root)
    db.reset_spawn_budget(root)
    assert db.session_lineage(root)[2] == 0
    assert db.try_consume_spawn(root, 1) is True


# ---------------------------------------------------------------------------
# 6. 幂等：委派结果也要进幂等表
# ---------------------------------------------------------------------------

def test_the_delegate_result_goes_through_the_idempotency_table(db, fake_llm):
    """子代理可能有副作用（写了文件）→ 崩溃恢复必须能补回"跑过、结果是什么"。"""
    _agent, _llm, sid = _parent_and_child(db, fake_llm)
    rows, _seqs = db._load_rows(sid, from_seq=0)
    tool_msg = next(m for m in rows if m.role == "tool")

    with db._read() as c:
        exe = [dict(r) for r in c.execute(
            "SELECT result FROM executed_keys WHERE session_id = ?;", (sid,)
        ).fetchall()]
    assert len(exe) == 1
    cached = json.loads(exe[0]["result"])["content"]
    assert cached == tool_msg.content, "幂等表和 transcript 必须逐字节相等"


# ---------------------------------------------------------------------------
# 7. 取消：父取消 → 子一起停
# ---------------------------------------------------------------------------

def test_cancelling_the_parent_cancels_the_child(db, fake_llm):
    """父被取消时子必须一起停 —— 否则用户按了取消，子还在烧 token。"""
    calls = {"n": 0}

    def cancel_check():
        calls["n"] += 1
        # 父的循环顶(1) + 工具派发前(2) 都要放行；子代理的循环顶(3) 才取消
        return calls["n"] >= 3

    fake_llm([
        FakeMessage(content=None, tool_calls=[_delegate_call(call_id="d1")]),
        FakeMessage(content="子代理的总结"),
        FakeMessage(content="父的最终回答"),
    ])
    agent = Agent(db=db, toolset={"file", "delegate"})
    sid = db.create_session()
    with pytest.raises(TaskCancelled):
        agent.run_conversation(sid, "去查", cancel_check=cancel_check)


# ---------------------------------------------------------------------------
# 8. 参数校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("args, expect", [
    ({}, "goal"),
    ({"goal": ""}, "goal"),
    ({"goal": "干活", "unknown": 1}, "不认识"),
    ({"goal": "干活", "context": 123}, "context"),
    ({"goal": "干活", "toolsets": [1, 2]}, "toolsets"),
])
def test_bad_arguments_return_an_error_instead_of_crashing(db, args, expect):
    agent = Agent(db=db, toolset={"file", "delegate"})
    sid = db.create_session()
    out = json.loads(handle_delegate_task(
        agent, parent_session_id=sid, args=args,
    ))
    assert "error" in out
    assert expect in out["error"]


def test_the_child_receives_the_context_it_was_given(db, fake_llm):
    """context 要真的传下去 —— 子代理看不到父的历史，context 是唯一的通道。"""
    _agent, llm, _sid = _parent_and_child(
        db, fake_llm, goal="数文件", context="目标目录是 docs/",
    )
    child_blob = json.dumps(llm.calls[1]["messages"], ensure_ascii=False)
    assert "docs/" in child_blob


# ---------------------------------------------------------------------------
# 9. 配置
# ---------------------------------------------------------------------------

def test_the_delegate_limits_come_from_the_environment(monkeypatch):
    from mini_agent.config import delegate_max_spawn, delegate_max_turns

    monkeypatch.setenv("MINI_AGENT_DELEGATE_MAX_TURNS", "3")
    monkeypatch.setenv("MINI_AGENT_DELEGATE_MAX_SPAWN", "2")
    assert delegate_max_turns() == 3
    assert delegate_max_spawn() == 2


def test_the_spawn_limit_never_drops_below_one(monkeypatch):
    """配成 0 等于"看得见却永远调不成"，比看不见更糟。"""
    from mini_agent.config import delegate_max_spawn

    monkeypatch.setenv("MINI_AGENT_DELEGATE_MAX_SPAWN", "0")
    assert delegate_max_spawn() >= 1
