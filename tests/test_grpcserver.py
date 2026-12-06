"""gRPC surface 的测试。

大部分用例是**绊线**，不是行为测试：它们钉住的是三个"不报警、只是悄悄给错
答案"的坑，每一个都真的踩过（见各自的 docstring）。删掉它们，坑会原样回来。

这里一律走真 gRPC round-trip（起 server、连 channel），不直接调 servicer 方法。
RunTask 是生成器 + 后台线程 + 队列的组合，最容易出问题的恰恰是这三者的接缝，
直接调方法会把接缝全绕过去。
"""
from __future__ import annotations

import json
import threading
import time
from concurrent import futures

import grpc
import pytest

import mini_agent.agent as agent_mod
from mini_agent.agent import Agent, INTERRUPTED_MARKER
from mini_agent.gen.agent.v1 import agent_pb2, agent_pb2_grpc
from mini_agent.llm import LLMReply
from mini_agent.persistence.session_db import PersistenceError
from mini_agent.grpcserver.server import (
    AgentServicer,
    _AUTH_METADATA_KEY,
    _TokenAuthInterceptor,
    _bind_target,
    _is_loopback,
)
from mini_agent.tools.registry import registry


# ---------- 脚手架 ----------


class FakeToolCall:
    """长得像 openai SDK 的 tool_call（ToolCall.from_openai 要 .id/.function）。"""

    def __init__(self, call_id: str, name: str, args: dict):
        self.id = call_id
        self.type = "function"
        self.function = type(
            "F", (), {"name": name, "arguments": json.dumps(args)}
        )()


@pytest.fixture(autouse=True)
def echo_tool():
    """一个确定性的工具。注册表是模块级单例，重复注册是幂等 re-import，安全。"""
    registry.register(
        name="echo",
        toolset="grpctest",
        description="原样回显",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
        handler=lambda text="": f"echoed:{text}",
    )


@pytest.fixture
def serve(db, monkeypatch):
    """起一个真 gRPC server，返回 (stub, agent)。用完自动关。

    llm 参数是 call_llm 的替身；monkeypatch 打在 mini_agent.agent 上，
    理由见 conftest.fake_llm 的说明（模块必须只有一个身份）。
    """
    servers = []

    def _make(llm, max_turns: int = 25, token: str = ""):
        monkeypatch.setattr("mini_agent.agent.call_llm", llm)
        agent = Agent(db=db, toolset={"grpctest"}, max_turns=max_turns)
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=8),
            interceptors=[_TokenAuthInterceptor(token)] if token else [],
        )
        agent_pb2_grpc.add_AgentServiceServicer_to_server(AgentServicer(agent), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        servers.append((server, channel))
        return agent_pb2_grpc.AgentServiceStub(channel), agent

    yield _make

    for server, channel in servers:
        channel.close()
        server.stop(0)


class Msg:
    """假的 assistant 回复。"""

    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


def _reply(msg) -> LLMReply:
    """把 Msg 包成 call_llm 的真实返回形状；不带 usage，与上游没给用量一致。"""
    return LLMReply(message=msg, usage=None)


def run_task(stub, task_uid: str, session_id: str, text: str) -> list:
    return list(stub.RunTask(agent_pb2.RunTaskRequest(
        task_uid=task_uid, session_id=session_id, input=text)))


def type_names(events) -> list[str]:
    return [agent_pb2.EventType.Name(e.type) for e in events]


# ---------- 基本形状 ----------


def test_event_stream_shape(serve):
    """一个带工具调用的任务，事件类型、顺序、seq、task_uid 都要对。"""
    stub, _ = serve(iter_llm([
        Msg(content="先想想", tool_calls=[FakeToolCall("c1", "echo", {"text": "hi"})]),
        Msg(content="最终答案"),
    ]))

    events = run_task(stub, "t1", "s1", "问题")

    assert type_names(events) == [
        "EVENT_TYPE_STARTED",
        "EVENT_TYPE_THINKING",
        "EVENT_TYPE_TOOL_CALL",
        "EVENT_TYPE_TOOL_RESULT",
        "EVENT_TYPE_FINISHED",
    ]
    # seq 从 1 开始连续 —— Go 那侧靠它排序去重
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]
    assert {e.task_uid for e in events} == {"t1"}
    assert all(e.timestamp > 0 for e in events)
    assert json.loads(events[-1].payload)["final_response"] == "最终答案"


def test_health_reports_version(serve):
    stub, _ = serve(iter_llm([]))
    resp = stub.Health(agent_pb2.HealthRequest())
    assert resp.ok is True
    assert resp.version


@pytest.mark.parametrize("req,missing", [
    (agent_pb2.RunTaskRequest(session_id="s", input="q"), "task_uid"),
    (agent_pb2.RunTaskRequest(task_uid="t", input="q"), "session_id"),
])
def test_runtask_rejects_missing_ids(serve, req, missing):
    """task_uid / session_id 空 → INVALID_ARGUMENT，不能默默跑。

    两者任一为空，后面所有事件都失去归属：task_uid 是链路关联键，
    session_id 决定历史落在哪。
    """
    stub, _ = serve(iter_llm([Msg(content="x")]))
    with pytest.raises(grpc.RpcError) as exc:
        list(stub.RunTask(req))
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert missing in exc.value.details()


def test_duplicate_task_uid_is_rejected(serve):
    """同一个 task_uid 不许同时跑两遍。

    放行的话两份事件流会写到同一条任务上，Go 那边按 task_uid 更新状态，
    最后谁赢取决于时序 —— 不可复现，也没法解释。
    """
    stub, _ = serve(endless_tools(delay=0.4))

    first = threading.Thread(
        target=lambda: run_task(stub, "dup", "s", "q1"), daemon=True)
    first.start()
    time.sleep(0.5)

    with pytest.raises(grpc.RpcError) as exc:
        run_task(stub, "dup", "s", "q2")
    assert exc.value.code() == grpc.StatusCode.ALREADY_EXISTS

    stub.CancelTask(agent_pb2.CancelTaskRequest(task_uid="dup"))
    first.join(timeout=15)


# ---------- 绊线一：预算耗尽不能报成功 ----------


def test_budget_exhausted_reports_error_not_finished(serve):
    """撞了 IterationBudget 上限的任务必须发 error，不能发 finished。

    Go 那侧只看事件**类型**定状态（finished→succeeded），根本不解析 payload。
    发 finished 的话，一个压根没回答用户的任务会在界面上显示成"成功"，正文是
    "(stopped: iteration budget exhausted)"。这是最坏的一种错误：不报警，
    只是悄悄给了个不对的结果。
    """
    step = iter(range(1000))
    stub, _ = serve(
        lambda messages, tools=None: _reply(Msg(
            content="还要调",
            tool_calls=[FakeToolCall(f"c{next(step)}", "echo", {"text": "x"})],
        )),
        max_turns=3,
    )

    events = run_task(stub, "t_budget", "s_budget", "永远做不完的事")

    assert type_names(events)[-1] == "EVENT_TYPE_ERROR"
    assert "budget" in events[-1].payload.lower()


def test_resent_budget_exhausted_task_still_reports_error(serve):
    """预算耗尽的任务用同一个 task_uid 重发：第二次也必须是 error，不能变成 finished。

    重放路径读的是落库的结局（Message.completed）；若一律报 completed=True，
    Go 会把一个没答出来的任务标成成功。
    """
    calls = {"n": 0}
    step = iter(range(1000))

    def llm(messages, tools=None):
        calls["n"] += 1
        return _reply(Msg(
            content="还要调",
            tool_calls=[FakeToolCall(f"c{next(step)}", "echo", {"text": "x"})],
        ))

    stub, _ = serve(llm, max_turns=3)

    first = run_task(stub, "t_bud2", "s_bud2", "永远做不完的事")
    n_after_first = calls["n"]
    second = run_task(stub, "t_bud2", "s_bud2", "永远做不完的事")

    assert type_names(first)[-1] == "EVENT_TYPE_ERROR"
    assert type_names(second)[-1] == "EVENT_TYPE_ERROR"
    assert "budget" in second[-1].payload.lower()
    assert calls["n"] == n_after_first                 # 重放没再调 LLM


# ---------- 绊线二：取消之后不能吞掉下一句话 ----------


def test_cancel_does_not_swallow_next_task_input(serve, db):
    """取消一个任务后，同一个 session 的下一个任务的用户输入必须照常落库。

    run_conversation 有个 _turn_in_flight 判据：transcript 没以纯文本 assistant
    结尾，就认为"调用方在重试、用户那句话早已落库"，于是**不记**这次的输入。
    这个推断在只有崩溃的年代是对的，取消打破了它 —— 取消之后下一个任务带的是
    全新的输入，却会被当成重试丢掉，用户换了问题、模型接着答上一个被取消的
    问题，而新问题永远丢了。

    gRPC 路径带 task_uid：取消时**不当场封口**（断流取消后 Go 会用同一个 task_uid
    重发，封了口就成了重复任务）；下一个不同 task_uid 的任务到来时才惰性封口
    （INTERRUPTED_MARKER），然后新输入照常落库。
    """
    stub, _ = serve(endless_tools(delay=0.4))

    done = threading.Event()

    def bg():
        try:
            run_task(stub, "t_cancel", "s_shared", "任务A：做X")
        finally:
            done.set()

    threading.Thread(target=bg, daemon=True).start()
    time.sleep(0.9)

    assert stub.CancelTask(agent_pb2.CancelTaskRequest(task_uid="t_cancel")).cancelled
    assert done.wait(timeout=15), "取消后流没有及时结束"

    # 带 task_uid 的取消不封口：transcript 仍停在半路，留给同 uid 的重发接着跑
    history = db.recover("s_shared")
    assert not (history[-1].role == "assistant" and not history[-1].tool_calls)

    # 关键断言：下一个任务的输入必须进库
    stub2, _ = serve(iter_llm([Msg(content="任务B的答案")]))
    run_task(stub2, "t_next", "s_shared", "任务B：做完全不同的Y")

    full = db.recover("s_shared")
    users = [m.content for m in full if m.role == "user"]
    assert users == ["任务A：做X", "任务B：做完全不同的Y"], users
    # 旧任务被惰性封口
    assert INTERRUPTED_MARKER in [m.content for m in full if m.role == "assistant"]


def test_resent_task_uid_is_idempotent_across_runtask_calls(serve, db):
    """Go 用同一个 task_uid 重发已完成的任务：库里只有一条 user，且不再调 LLM。

    server 把 request.task_uid 传给 run_conversation，它就是重试幂等键。
    """
    calls = {"n": 0}

    def llm(messages, tools=None):
        calls["n"] += 1
        return _reply(Msg(content="只答一次"))

    stub, _ = serve(llm)

    first = run_task(stub, "t_idem", "s_idem", "同一个问题")
    second = run_task(stub, "t_idem", "s_idem", "同一个问题")

    assert type_names(first)[-1] == "EVENT_TYPE_FINISHED"
    assert type_names(second)[-1] == "EVENT_TYPE_FINISHED"
    assert json.loads(first[-1].payload)["final_response"] == "只答一次"
    assert json.loads(second[-1].payload)["final_response"] == "只答一次"
    assert calls["n"] == 1
    users = [m for m in db.recover("s_idem") if m.role == "user"]
    assert [(m.content, m.task_uid) for m in users] == [("同一个问题", "t_idem")]


def test_cancel_emits_no_terminal_event(serve):
    """取消是正常结局，不发 finished 也不发 error，让流干净 EOF。

    库里在通知我们之前就已经是 canceled 了（Go 是先落库、再通知），
    再发一个终态事件会把它盖掉。
    """
    stub, _ = serve(endless_tools(delay=0.4))

    events: list = []
    done = threading.Event()

    def bg():
        try:
            for ev in stub.RunTask(agent_pb2.RunTaskRequest(
                    task_uid="t_c2", session_id="s_c2", input="q")):
                events.append(ev)
        finally:
            done.set()

    threading.Thread(target=bg, daemon=True).start()
    time.sleep(0.9)
    stub.CancelTask(agent_pb2.CancelTaskRequest(task_uid="t_c2"))
    assert done.wait(timeout=15)

    names = type_names(events)
    assert "EVENT_TYPE_FINISHED" not in names
    assert "EVENT_TYPE_ERROR" not in names


def test_cancel_unknown_task_explains_why(serve):
    """取消一个不在跑的任务：cancelled=false，且 message 必须说人话。

    那是对面唯一能拿到的失败解释（proto 里写明了"别留空"），
    agentclient.CancelTask 会把它拼进 error 里。
    """
    stub, _ = serve(iter_llm([]))
    resp = stub.CancelTask(agent_pb2.CancelTaskRequest(task_uid="从来没有过"))
    assert resp.cancelled is False
    assert resp.message.strip()


# ---------- 绊线三：同一 session 并发不能交织 ----------


def test_same_session_tasks_are_serialized(serve, db):
    """同一个 session 上并发两个任务，transcript 必须是两段完整的回合，不能交织。

    run_conversation 的形状是「读全量历史 → 往末尾追加」，两个任务同时跑会把
    两段对话搅成 user,user,assistant,tool,assistant,tool,... 而且这个损坏是
    **永久**的：之后每一轮都会把这坨东西发给模型。两个任务还都报成功。
    CLI 时代碰不到（单线程 REPL），是 gRPC 这个 surface 让它变得可达。
    """
    def llm(messages, tools=None):
        time.sleep(0.15)
        last_user = [m["content"] for m in messages if m.get("role") == "user"][-1]
        # 已经为这句话调过工具了就收尾，否则先调一次工具
        called = any(
            m.get("role") == "assistant" and m.get("tool_calls")
            for m in messages[messages.index(
                next(m for m in messages if m.get("content") == last_user)):]
        )
        if called:
            return _reply(Msg(content=f"答案-{last_user}"))
        return _reply(Msg(content=f"想-{last_user}",
                          tool_calls=[FakeToolCall(f"{last_user}-c", "echo", {"text": "x"})]))

    stub, _ = serve(llm)

    threads = [
        threading.Thread(target=run_task, args=(stub, f"tc{i}", "s_race", f"Q{i}"))
        for i in (1, 2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()

    roles = [m.role for m in db.recover("s_race")]
    # 两段完整的回合首尾相接；交织的话会出现连续两个 user
    assert roles == ["user", "assistant", "tool", "assistant"] * 2, roles


def test_different_sessions_run_concurrently(serve, db):
    """不同 session 之间不该互相串扰，也不该被 session 锁挡住。"""
    def llm(messages, tools=None):
        time.sleep(0.2)
        return _reply(Msg(content="答-" + [m["content"] for m in messages
                                           if m.get("role") == "user"][-1]))

    stub, _ = serve(llm)

    results: dict[int, list] = {}
    threads = [
        threading.Thread(
            target=lambda i=i: results.__setitem__(
                i, run_task(stub, f"t{i}", f"s{i}", f"Q{i}"))
        )
        for i in range(4)
    ]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    elapsed = time.monotonic() - start

    for i in range(4):
        assert json.loads(results[i][-1].payload)["final_response"] == f"答-Q{i}"
        assert {e.task_uid for e in results[i]} == {f"t{i}"}
    # 真并发：4 个各 0.2s 的任务不该退化成串行的 0.8s
    assert elapsed < 0.7, f"不同 session 被串行化了，用了 {elapsed:.2f}s"


# ---------- 异常映射 ----------


def test_agent_exception_becomes_error_event(serve):
    """agent 抛异常必须变成 error 事件，而不是让流裸断。

    裸断的话 Go 那边收到的是一条没有解释的 EOF —— 任务会被当成成功。
    payload 里只放类型和消息，不带 traceback（那东西会跟着任务详情回显给用户）。
    """
    def boom(messages, tools=None):
        raise RuntimeError("模型炸了")

    stub, _ = serve(boom)
    events = run_task(stub, "t_err", "s_err", "q")

    assert type_names(events)[-1] == "EVENT_TYPE_ERROR"
    assert "RuntimeError" in events[-1].payload
    assert "模型炸了" in events[-1].payload
    assert "Traceback" not in events[-1].payload


# ---------- helper ----------


def iter_llm(scripted: list, delay: float = 0.0):
    """按脚本依次返回；用完给一个收尾文本，避免无限循环。"""
    box = list(scripted)

    def _call(messages, tools=None):
        if delay:
            time.sleep(delay)
        return _reply(box.pop(0) if box else Msg(content="(脚本用尽)"))

    return _call


def endless_tools(delay: float = 0.4):
    """一个**永远不收尾**的模型：每轮都要求再调一次工具。

    专给取消类用例用。★ 别拿"纯文本 Msg + sleep"当慢任务 —— 纯文本正是主循环的
    终止条件，那样的任务一轮就结束了，测试里的 CancelTask 会打在一个早已跑完的
    任务上，于是断言"没有终态事件"必然失败。要让循环转下去，每一轮都得带
    tool_calls。
    """
    step = iter(range(10_000))

    def _call(messages, tools=None):
        time.sleep(delay)
        return _reply(Msg(
            content="继续干活",
            tool_calls=[FakeToolCall(f"c{next(step)}", "echo", {"text": "x"})],
        ))

    return _call


# ---------------------------------------------------------------------------
# 鉴权（安全关键：这个 surface 的权限比 Go 那侧的 /internal 还大）
# ---------------------------------------------------------------------------

TOKEN = "t" * 32


def _md(token: str) -> list:
    return [(_AUTH_METADATA_KEY, token)]


def test_auth_rejects_missing_token(serve):
    """配了密钥就必须带。不带 = UNAUTHENTICATED，不是"当没配处理"。"""
    stub, _ = serve(iter_llm([]), token=TOKEN)
    with pytest.raises(grpc.RpcError) as e:
        stub.Health(agent_pb2.HealthRequest())
    assert e.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_auth_rejects_wrong_token(serve):
    stub, _ = serve(iter_llm([]), token=TOKEN)
    with pytest.raises(grpc.RpcError) as e:
        stub.Health(agent_pb2.HealthRequest(), metadata=_md("x" * 32))
    assert e.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_auth_accepts_correct_token(serve):
    stub, _ = serve(iter_llm([]), token=TOKEN)
    assert stub.Health(agent_pb2.HealthRequest(), metadata=_md(TOKEN)).ok is True


def test_auth_covers_runtask_not_just_health(serve):
    """流式方法也要拦住。

    单独测是因为拦截器拒绝时返回的是 unary_unary handler —— 方法类型对不上，
    值得确认它对服务端流式同样有效（成立的原因是 abort 直接抛异常）。
    真正危险的也是这个方法：它能跑任意任务、读写工作区、烧 LLM 额度。
    """
    stub, _ = serve(iter_llm([]), token=TOKEN)
    stream = stub.RunTask(agent_pb2.RunTaskRequest(task_uid="t1", session_id="s1", input="hi"))
    with pytest.raises(grpc.RpcError) as e:
        list(stream)
    assert e.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_auth_error_does_not_echo_the_token(serve):
    """拒绝信息里不能出现收到的值 —— 那等于把别人贴错的真密钥写进日志/响应。"""
    wrong = "hunter2hunter2hunter2hunter2hunt"
    stub, _ = serve(iter_llm([]), token=TOKEN)
    with pytest.raises(grpc.RpcError) as e:
        stub.Health(agent_pb2.HealthRequest(), metadata=_md(wrong))
    assert wrong not in e.value.details()
    assert TOKEN not in e.value.details()


# ---------------------------------------------------------------------------
# 监听地址 / 密钥策略
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("host,loopback", [
    ("127.0.0.1", True),
    ("127.0.0.2", True),      # 整个 127/8 都只对本机可达，不能只认 127.0.0.1
    ("::1", True),
    ("localhost", True),
    ("0.0.0.0", False),
    ("::", False),
    ("192.168.1.10", False),
    ("agent.internal", False),   # 解析不出来的按"对外可达"处理
])
def test_is_loopback(host, loopback):
    assert _is_loopback(host) is loopback


def test_bind_target_brackets_ipv6():
    """IPv6 字面量不套方括号的话，冒号会被当成 host/port 分隔符。"""
    assert _bind_target("127.0.0.1", 50051) == "127.0.0.1:50051"
    assert _bind_target("::", 50051) == "[::]:50051"
    assert _bind_target("::1", 50051) == "[::1]:50051"


def test_serve_refuses_public_bind_without_token(monkeypatch):
    """往外绑但没配密钥 → 拒绝启动。不能"能跑但没防护"。"""
    from mini_agent.grpcserver import server as srv

    with pytest.raises(SystemExit) as e:
        srv.serve(host="0.0.0.0", token="")
    assert "MINI_AGENT_GRPC_TOKEN" in str(e.value)


def test_serve_refuses_short_token(monkeypatch):
    """填了个短的比没填更危险：会让人以为已经防住了。"""
    from mini_agent.grpcserver import server as srv

    with pytest.raises(SystemExit) as e:
        srv.serve(host="0.0.0.0", token="short")
    assert "short" not in str(e.value)      # 别把密钥写进启动日志
    assert "至少" in str(e.value)


# ---------------------------------------------------------------------------
# Health 自检
# ---------------------------------------------------------------------------

def _break_db(monkeypatch, agent, message="数据库自检: 磁盘故障"):
    """让这个 agent 的库自检失败。

    刻意**不**去 close 真的 sqlite 连接。试过，会污染后面的用例：一个被关掉的
    连接留在 fixture 对象上，等它在下一个用例执行期间被 GC，同进程里正在跑的
    其它 sqlite 调用会零星拿到 InterfaceError（"bad parameter or other API
    misuse"）—— 表现是 test_different_sessions_run_concurrently 约五次一挂，
    而且挂在一个和本次改动毫无关系的地方。

    这里要测的本来也不是 sqlite 怎么坏的，而是**坏了之后 Health 怎么报**。
    ping() 自己抛不抛 PersistenceError 由 test_persistence.py 单独盯。
    """
    def boom():
        raise PersistenceError(message)

    monkeypatch.setattr(agent.db, "ping", boom)


def test_health_reports_not_ok_when_db_is_down(serve, monkeypatch):
    """库用不了时 ok 必须变 False。

    硬编码 ok=True 的话，Go 那侧"问到了、它说自己不好"这个状态永远产生不了，
    /health 的 agent 字段实际只有 up / 不可达两态 —— 那个区分就是摆设。
    """
    stub, agent = serve(iter_llm([]))
    assert stub.Health(agent_pb2.HealthRequest()).ok is True

    _break_db(monkeypatch, agent)
    assert stub.Health(agent_pb2.HealthRequest()).ok is False


def test_health_does_not_echo_db_error(serve, monkeypatch):
    """自检失败的细节只留在本地日志，不跟着响应出去 —— 那条路径是对外的。

    Go 那侧的 TestHealth_ProbeErrorNotEchoed 盯的是同一条不变量的下半段：
    /health 是通常不鉴权的接口，错误原文里往往带着路径和地址。
    """
    stub, agent = serve(iter_llm([]))
    secret_path = "/srv/prod/.mini_agent/state.db"
    _break_db(monkeypatch, agent, f"数据库自检: 打不开 {secret_path}")

    resp = stub.Health(agent_pb2.HealthRequest())
    assert resp.ok is False
    assert resp.version                  # 版本照常给，运维要靠它对齐
    assert secret_path not in str(resp)  # 但失败细节不给


# ---------------------------------------------------------------------------
# 密钥的字符集和长度（这一层踩过：合法长度 + 非 ASCII = 服务静默不可用）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad,why", [
    ("密钥" * 20,                          "中文：len()=40 过了长度关，但 metadata 只收 ASCII"),
    ("0123456789abcdef 0123456789abcde",   "含空格：头部里合法，但会被两端的修剪吃掉"),
    ("0123456789abcdef\t0123456789abcde",  "含制表符"),
    ("0123456789abcdef\n0123456789abcde",  "含换行：还能伪造头部"),
])
def test_serve_refuses_non_ascii_token(bad, why):
    """非可见 ASCII 的密钥必须在**启动时**被拒。

    不拒的话失败形态极其难查：配置校验放行、服务正常启动、日志一切正常，
    然后每一次调用都在传输层被打回来 ——

        Metadata value for key x-agent-token is invalid: Illegal header value
        → 客户端拿到 INTERNAL / "Invalid metadata"

    日志里没有任何东西指向密钥格式。实测确认过这个行为，不是推测。
    """
    from mini_agent.grpcserver import server as srv

    with pytest.raises(SystemExit) as e:
        srv.serve(host="0.0.0.0", token=bad)
    assert "ASCII" in str(e.value), why
    assert bad not in str(e.value)      # 别把密钥写进启动日志


def test_token_length_counted_in_bytes():
    """长度按字节算，和 Go 那侧的 len() 对齐。

    按字符算的话，一个 20 字符 / 40 字节的 token 会出现"Go 放行、Python
    拒绝启动"这种两边打架的局面 —— 同一个配置，两侧对它是否合法的判断相反。
    """
    from mini_agent.grpcserver import server as srv

    # 31 字节：差一个，两侧都该拒。
    with pytest.raises(SystemExit) as e:
        srv._check_token("a" * 31)
    assert "至少" in str(e.value)

    srv._check_token("a" * 32)          # 正好 32：不抛就是通过


def test_interceptor_survives_non_ascii_token():
    """拦截器单独拿出来用也不能抛异常。

    hmac.compare_digest 对含非 ASCII 的 str 直接抛 TypeError。serve() 已经在
    启动时挡掉了这种密钥，但这个类是个安全组件 —— 它最坏的失败形态应该是
    "拒绝放行"，不该是"抛异常"。所以内部一律按 bytes 比。
    """
    from mini_agent.grpcserver.server import _TokenAuthInterceptor

    interceptor = _TokenAuthInterceptor("密钥" * 20)

    class _Details:
        method = "/agent.v1.AgentService/Health"
        invocation_metadata = ((_AUTH_METADATA_KEY, "密钥" * 20),)

    # 不关心它返不返回 deny，只要求"不抛"。
    interceptor.intercept_service(lambda d: "PASSED", _Details())
