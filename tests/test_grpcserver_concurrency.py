"""并发护栏的测试：同时能跑的任务数超过上限时必须**立刻**拒绝。

这道护栏修的是一个静默失效的坑。第 N+1 个任务如果只是"排队等线程"，
它的 handler 根本跑不起来 —— 对面看到的是"转圈 → 30 分钟后莫名失败"，
而 Agent 这边一切正常，监控全绿。所以这里量的是**拒绝有多快**，
不是"最后有没有拒绝"。

除了并发上限本身，还盯四件事：

  * 被拒的任务不留残留（同一个 task_uid 之后还能重发）；
  * 槽的归还是配对的，而且是在**该归还的时候**归还 —— 不是拖到流结束；
  * 槽的归还**幂等**，而且**每条异常路径都恰好还一次** —— 少还就是永久
    少一个名额（没有自愈、没有日志），多还就是并发数悄悄超限；
  * 满载时控制面（/health、取消）仍然可用 —— 它们和任务共用同一个线程池。

大部分用例走真 gRPC round-trip（起 server、连 channel）。并发这件事只有
在真的线程池、真的流式 handler 上才看得见，直接调 servicer 方法会把
"handler 能不能拿到线程"这个最关键的一环绕过去。

唯二的例外是"槽什么时候归还"那两条：那个时刻差只有毫秒级，从 RPC 外面
看不出来，所以那两条直接驱动 servicer 的生成器（见那里的说明）。
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent import futures

import grpc
import pytest

from mini_agent.agent import Agent
from mini_agent.gen.agent.v1 import agent_pb2, agent_pb2_grpc
from mini_agent.llm import LLMReply
from mini_agent.grpcserver.server import (
    AgentServicer,
    _pool_sizes,
)
from mini_agent.tools.registry import registry


# ---------- 脚手架 ----------


class Msg:
    """假的 assistant 回复。"""

    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


def _reply(msg) -> LLMReply:
    """把 Msg 包成 call_llm 的真实返回形状；不带 usage，与上游没给用量一致。"""
    return LLMReply(message=msg, usage=None)


def _last_user(messages) -> str:
    """最后一条用户消息。空则返回空串。"""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


def _fast_llm():
    """一句话就答完的模型。"""
    def _call(messages, tools=None):
        return _reply(Msg(content="答完了"))

    return _call


def _gated_llm(gate: threading.Event):
    """输入里带"慢"就卡住，带"快"就立刻回话。

    ★ 卡住而不是 sleep：sleep 让用例时长取决于机器快慢，而"卡到用例收尾"
      是确定的 —— 满载状态能一直保持到我们主动拆掉为止。
    """
    def _call(messages, tools=None):
        if "慢" in _last_user(messages):
            gate.wait(timeout=30)
            return _reply(Msg(content="慢完了"))
        return _reply(Msg(content="快完了"))

    return _call


def _blocking_llm(entered: threading.Event, gate: threading.Event):
    """进去就卡住，并且把"已经进去了"这件事说出来。

    ★ 需要"进去了"这个信号：不然用例分不清「worker 卡在 LLM 里」和「worker
      还没走到 LLM 调用点」。后者的话，取消位一置它可能就提前退出了 ——
      那它自己就把槽还了，这条用例盯的「兜底归还」就名存实亡。
    """
    def _call(messages, tools=None):
        entered.set()
        gate.wait(timeout=30)
        return _reply(Msg(content="终于结束了"))

    return _call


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
def gate():
    """闸门：慢任务卡在这儿，直到用例收尾才放行。"""
    ev = threading.Event()
    yield ev
    ev.set()


@pytest.fixture
def conc_serve(db, monkeypatch):
    """起一个真 gRPC server，任务上限可以调小（默认 2），方便测满载。

    ★ 池子大小和 rpc 上限走生产的同一个函数 _pool_sizes。自己算一遍的话，
      生产改了池子的算法而测试没改，测试就会替生产把 bug 盖住。
    """
    servers = []

    def _make(llm, max_concurrent_tasks: int = 2):
        monkeypatch.setattr("mini_agent.agent.call_llm", llm)
        agent = Agent(db=db, toolset={"grpctest"}, max_turns=25)
        servicer = AgentServicer(agent, max_concurrent_tasks=max_concurrent_tasks)
        pool, rpc_limit = _pool_sizes(max_concurrent_tasks)
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=pool),
            maximum_concurrent_rpcs=rpc_limit,
        )
        agent_pb2_grpc.add_AgentServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        servers.append((server, channel))
        return agent_pb2_grpc.AgentServiceStub(channel), servicer

    yield _make

    for server, channel in servers:
        channel.close()
        server.stop(0)


class _Running:
    """后台跑着一个 RunTask 流。

    必须后台跑：RunTask 是服务端流式，调用方要一路读到流结束才返回，
    而"占住一个槽"这件事恰恰要求它**一直不结束**。
    """

    def __init__(self, stub, task_uid: str, session_id: str, text: str):
        self.events: list = []
        self.started = threading.Event()
        self.error = None
        self._stub = stub
        self._req = agent_pb2.RunTaskRequest(
            task_uid=task_uid, session_id=session_id, input=text,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            for ev in self._stub.RunTask(self._req):
                self.events.append(ev)
                self.started.set()
        except grpc.RpcError as e:
            # 收尾时服务端先关，客户端拿到 UNAVAILABLE 属于正常结局。
            self.error = e
        except Exception as e:  # noqa: BLE001 —— 后台线程的异常不能静默
            self.error = e

    def wait_started(self, timeout: float = 10.0) -> None:
        """等到任务真的开始（started 事件到手）。

        started 事件是在抢到并发槽**之后**才发的，所以看到它就等于确认
        "这个任务正占着一个槽"。
        """
        assert self.started.wait(timeout), "任务没有开始（连 started 事件都没有）"

    def wait_end(self, timeout: float = 15.0) -> None:
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "任务没有结束"


class _LogCatcher(logging.Handler):
    """把日志收下来，用来断言"某条日志**没有**被打出来"。

    ★ 不能用 pytest 的 caplog：项目的根 logger 是 `mini_agent`，而它
      `propagate = False`（见 mini_agent/log.py）—— 记录根本冒不到 pytest
      挂 handler 的那个全局 root logger 上。所以自己往 `mini_agent` 上挂一个。
    """

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _req(task_uid: str, session_id: str, text: str, trace_id: str = "-"):
    return agent_pb2.RunTaskRequest(
        task_uid=task_uid, session_id=session_id, input=text, trace_id=trace_id,
    )


def type_names(events) -> list[str]:
    return [agent_pb2.EventType.Name(e.type) for e in events]


# ---------- 直接驱动 servicer 时的假 context ----------


class _Aborted(Exception):
    """假 context 的 abort 抛出来的异常。"""


class _FakeContext:
    """直接驱动 servicer 时用的假 context。

    只实现 RunTask 真正用到的那几个方法。abort 必须**抛异常** —— 真 context
    也是这么做的（它先把状态码设好，再 raise），生成器靠这个异常中止。
    """

    def __init__(self):
        self.code = None
        self.details = ""
        self._callbacks: list = []

    def abort(self, code, details):
        self.code = code
        self.details = details
        raise _Aborted()

    def add_callback(self, callback):
        self._callbacks.append(callback)

    def invocation_metadata(self):
        return ()


def _make_servicer(db, monkeypatch, llm, max_concurrent_tasks: int) -> AgentServicer:
    monkeypatch.setattr("mini_agent.agent.call_llm", llm)
    agent = Agent(db=db, toolset={"grpctest"}, max_turns=25)
    return AgentServicer(agent, max_concurrent_tasks=max_concurrent_tasks)


def _pull_until(stream, want, timeout: float = 15.0):
    """把生成器拉到指定类型的终态事件为止。

    ★ 拉到就**停住**：生成器还挂在 yield 上，流还没结束。这正是我们要观察
      的时刻 —— worker 已经把活干完了，但 RunTask 的兜底归还还没执行。
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            ev = next(stream)
        except StopIteration:
            pytest.fail(f"流在出现 {want} 之前就结束了")
        if ev.type == want:
            return ev
        if time.monotonic() > deadline:
            pytest.fail(f"{timeout:.0f}s 内没有等到 {want}")


def _wait_slot_free(servicer: AgentServicer, timeout: float = 5.0) -> None:
    """等并发槽空出来。等不到就是没还回来。

    抢到了就立刻还回去 —— 这里只是**问**一句"还有没有空位"，不是要用
    这个名额。

    ★ 这里读的是 servicer 的私有槽。没法从外面问"槽空了没有"：槽是空的
      和"槽被占着但在排队"从 RPC 那一侧看是一样的（都被拒），只有进程
      内部知道区别 —— 而区别正是这两条用例要盯的东西。
    """
    deadline = time.monotonic() + timeout
    while True:
        if servicer._slots.acquire():
            servicer._slots.release()
            return
        if time.monotonic() >= deadline:
            pytest.fail("任务干完活之后，并发槽没有还回来")
        time.sleep(0.01)


# ---------- 并发上限 ----------


def test_over_limit_task_is_rejected_immediately(conc_serve, gate):
    """超上限的任务必须**立刻**拿到 RESOURCE_EXHAUSTED，而不是排队等线程。

    这是整道护栏存在的理由：排队的话，对面看到的是"转圈 → 30 分钟后莫名
    失败"，而 Agent 这边一切正常。断言里那个时间上限就是这个区别 ——
    排队的话这里会是分钟量级。

    用 RESOURCE_EXHAUSTED 是因为它是 gRPC 表示"并发超限"的标准码，
    grpc-python 自己的 maximum_concurrent_rpcs 用的也是它。
    """
    stub, _ = conc_serve(_gated_llm(gate), max_concurrent_tasks=1)

    slow = _Running(stub, "t_slow", "s_slow", "慢任务")
    slow.wait_started()

    t0 = time.monotonic()
    with pytest.raises(grpc.RpcError) as exc:
        list(stub.RunTask(_req("t_over", "s_over", "快任务"), timeout=10))
    elapsed = time.monotonic() - t0

    assert exc.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert elapsed < 5.0, f"拒绝花了 {elapsed:.2f}s —— 这不是立刻拒绝，是排队"


def test_rejected_task_leaves_no_registry_residue(conc_serve, gate):
    """被拒的任务不能在 _TaskRegistry 里留残留。

    残留的后果是：同一个 task_uid 之后再发一次会撞上 ALREADY_EXISTS ——
    而那个任务其实从没跑过，连 started 事件都没发出来过。对面会以为
    "它在跑，只是还没动静"，然后一直等。

    所以这条要钉两件事：被拒之后注册表里没有它；紧接着用同一个 task_uid
    重发要能过。
    """
    stub, servicer = conc_serve(_gated_llm(gate), max_concurrent_tasks=1)

    slow = _Running(stub, "t_slow", "s_slow", "慢任务")
    slow.wait_started()

    with pytest.raises(grpc.RpcError) as exc:
        list(stub.RunTask(_req("t_rej", "s_rej", "快任务"), timeout=10))
    assert exc.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

    # 注册表里没有它。cancel() 对不在表里的任务返回 False —— 用它来问，
    # 免得测试去摸 _TaskRegistry 的私有字典。
    assert servicer._tasks.cancel("t_rej") is False

    # 放掉慢任务，槽空出来，同一个 task_uid 再发一次：这次要能过。
    gate.set()
    slow.wait_end()

    events = list(stub.RunTask(_req("t_rej", "s_rej", "快任务"), timeout=15))
    assert type_names(events)[-1] == "EVENT_TYPE_FINISHED", events


def test_slot_is_released_when_task_finishes(db, monkeypatch):
    """任务干完活，槽必须**立刻**还回来 —— 而且是在流结束**之前**。

    ★ "在流结束之前"这一条是重点。槽有两个归还点：worker 收尾时一次，
      RunTask 的 finally 里兜底一次。两个都归还的话，"流结束后槽回来了"
      这条断言谁都能过 —— 哪怕 worker 那里根本没归还，兜底那处也会把槽
      还上，只是晚了一点。

      晚是有代价的：worker 干完活到流结束之间还有一段（流还得把剩下的
      事件发完、对端还得读完），这段时间里这个任务占着"能跑的任务"的名额，
      却什么也没在跑 —— 名额就这么被白占着。

    所以这里直接驱动 servicer 的生成器，把 finished 事件拿到手就**停住**：
    此时流还没结束，而 worker 已经干完活了，槽必须已经是空的。

    最后再验一次"第 N+1 个能进"：槽没漏的话，第二个任务不该被拒。
    """
    servicer = _make_servicer(db, monkeypatch, _fast_llm(), max_concurrent_tasks=1)

    ctx = _FakeContext()
    stream = servicer.RunTask(_req("t1", "s1", "快任务"), ctx)
    try:
        _pull_until(stream, agent_pb2.EVENT_TYPE_FINISHED)

        # worker 已经干完活（finished 是它发的），槽必须已经还回来了。
        _wait_slot_free(servicer)

        # 第 2 个任务进得去（没被拒）。
        ctx2 = _FakeContext()
        stream2 = servicer.RunTask(_req("t2", "s2", "快任务"), ctx2)
        try:
            next(stream2)
        finally:
            stream2.close()
        assert ctx2.code is None, f"第二个任务被拒了：{ctx2.code} {ctx2.details}"
    finally:
        stream.close()


def test_slot_is_released_when_task_fails(db, monkeypatch):
    """任务抛异常后，槽也一样要还 —— 不能只测成功路径。

    失败路径更容易漏：worker 是在 except 里把异常变成一条 error 事件的，
    归还槽的 finally 在那之后。少写一次的话，失败的任务就永久占着一个
    名额 —— 跑上几十次失败，服务就再也接不了新任务了，而且症状是
    "跑着跑着就全拒了"，极难往"异常路径漏了释放"上想。

    观察的时刻和成功路径一样：error 事件到手就停住，此时流还没结束。
    """
    def boom(messages, tools=None):
        raise RuntimeError("模型炸了")

    servicer = _make_servicer(db, monkeypatch, boom, max_concurrent_tasks=1)

    ctx = _FakeContext()
    stream = servicer.RunTask(_req("t1", "s1", "快任务"), ctx)
    try:
        ev = _pull_until(stream, agent_pb2.EVENT_TYPE_ERROR)
        assert "RuntimeError" in ev.payload

        # 失败的任务也必须把槽还回来。
        _wait_slot_free(servicer)

        # 第 2 个任务进得去。
        ctx2 = _FakeContext()
        stream2 = servicer.RunTask(_req("t2", "s2", "快任务"), ctx2)
        try:
            next(stream2)
        finally:
            stream2.close()
        assert ctx2.code is None, f"第二个任务被拒了：{ctx2.code} {ctx2.details}"
    finally:
        stream.close()


# ---------- 满载时的控制面 ----------


def test_health_still_answers_when_tasks_are_full(conc_serve, gate):
    """满载时 /health 仍然要能答。

    Health 和 RunTask 共用同一个线程池。任务占满线程时，Health 的 RPC 会
    排队等一个永远等不到的线程 → 探活超时 → Go 那侧报"执行器不可用"，
    k8s 可能因此重启正在跑任务的 Pod —— 任务全白跑。

    ★ "满载"必须是**真的占满**：光有任务在跑不够，得让它们把线程占住。
      这里跑满的是任务槽（上限 2，两个任务都在跑），于是再来的任务会被
      拒 —— 但控制面必须照样畅通。
    """
    stub, _ = conc_serve(_gated_llm(gate), max_concurrent_tasks=2)

    slow = [_Running(stub, f"t_h{i}", f"s_h{i}", "慢任务") for i in range(2)]
    for r in slow:
        r.wait_started()

    t0 = time.monotonic()
    resp = stub.Health(agent_pb2.HealthRequest(), timeout=5)
    elapsed = time.monotonic() - t0

    assert resp.ok is True
    assert elapsed < 3.0, f"探活花了 {elapsed:.2f}s —— 线程池被占满了"


def test_cancel_still_works_when_tasks_are_full(conc_serve, gate):
    """满载时取消仍然要生效。

    CancelTask 和 RunTask 共用同一个线程池，一样的饿死机制：排队的取消
    RPC 等不到线程，对面 10 秒后超时（agentclient.cancelTimeout），
    而用户已经点了取消 —— 界面上转圈，Agent 却没收到。

    取消走的是和 Health 一样的路：控制面调用必须抢在任务前面拿到线程。
    """
    stub, _ = conc_serve(_gated_llm(gate), max_concurrent_tasks=2)

    slow = [_Running(stub, f"t_c{i}", f"s_c{i}", "慢任务") for i in range(2)]
    for r in slow:
        r.wait_started()

    t0 = time.monotonic()
    resp = stub.CancelTask(agent_pb2.CancelTaskRequest(task_uid="t_c0"), timeout=5)
    elapsed = time.monotonic() - t0

    assert resp.cancelled is True
    assert elapsed < 3.0, f"取消花了 {elapsed:.2f}s —— 线程池被占满了"


# ---------- 槽的归还路径 ----------


def test_duplicate_task_uid_returns_the_slot(conc_serve, gate):
    """重复 task_uid 被拒时，抢到的槽必须还回去。

    ★ 这条盯的是「拿到槽」和「进入主 try」之间那段窗口。登记任务的那两句
      （register / add_callback）以前在 try 之外：它们抛了的话，两个释放点
      （worker 收尾、RunTask 兜底）都够不着 → 永久少一个名额。没有自愈、
      没有日志，症状是「跑着跑着就全拒了」。

    上限设成 2 才有富余槽：重复 uid 的请求必须能走到「登记失败」那条路，
    而不是先被并发闸拒掉 —— 被闸拒掉的话，这条用例测的就是另一件事了
    （闸拒掉的时候压根没抢到槽，也就没什么可还的）。
    """
    stub, _ = conc_serve(_gated_llm(gate), max_concurrent_tasks=2)

    catcher = _LogCatcher()
    root = logging.getLogger("mini_agent")
    root.addHandler(catcher)
    try:
        # 占着一个槽的任务 A，它的 task_uid 下面要重复用。
        slow = _Running(stub, "t_dup", "s_dup", "慢任务")
        slow.wait_started()

        # 同一个 task_uid 再来一次 → 登记失败 → ALREADY_EXISTS。
        # ★ 必须是 ALREADY_EXISTS 而不是 RESOURCE_EXHAUSTED：前者是"这个任务
        #   已经在跑"，后者是"Agent 满了"。两者的处置完全不同，混起来前端会把
        #   "重复提交"说成"请稍后重试"。
        with pytest.raises(grpc.RpcError) as exc:
            list(stub.RunTask(_req("t_dup", "s_dup2", "快任务"), timeout=10))
    finally:
        root.removeHandler(catcher)

    assert exc.value.code() == grpc.StatusCode.ALREADY_EXISTS

    # ★ 重复 uid 被拒时不能打出「RunTask 结束」—— 那条日志说的是"这个任务跑
    #   完了"，而这次请求压根没开始过。日志会让人以为它跑过了。
    #   先确认捕获本身是有效的（下面那条"开始"确实被抓到了），否则这条
    #   断言会空转。
    assert any("RunTask 开始 task=t_dup" in m for m in catcher.messages), catcher.messages
    assert not any("RunTask 结束 task=t_dup" in m for m in catcher.messages), catcher.messages

    # 关键断言：重复 uid 那次没把槽吃掉 → 新的 task_uid 还能跑起来。
    # 泄漏的话（used 变成 2 == 上限），这里会拿到 RESOURCE_EXHAUSTED。
    fresh = _Running(stub, "t_new", "s_new", "快任务")
    deadline = time.monotonic() + 10
    while not fresh.started.wait(0.05):
        if fresh.error is not None or time.monotonic() > deadline:
            break
    assert fresh.error is None, f"新任务被拒了：{fresh.error} —— 重复 uid 那次把槽吃掉了"
    assert fresh.started.is_set(), "新任务没有拿到 started 事件"


def test_slot_release_is_idempotent(db, monkeypatch, gate):
    """归还必须幂等：A 的兜底归还不能把 B 的槽放掉。

    场景：上限 1。A 跑完（worker 已经还了槽），但 A 的生成器还挂在 yield 上
    —— RunTask 的兜底归还还没执行。这时候 B 抢走了那唯一一个槽。
    然后关掉 A 的生成器 → 触发 A 的兜底归还。

    ★ 关键断言：B 的槽不能被提前放掉。不幂等的话，A 的那次归还会把 used
      从 1 减到 0 —— 于是**实际并发数超过了上限**，而症状是"并发数偶尔
      超过上限"，完全不可复现。
    """
    servicer = _make_servicer(db, monkeypatch, _gated_llm(gate), max_concurrent_tasks=1)

    ctx_a = _FakeContext()
    stream_a = servicer.RunTask(_req("t_a", "s_a", "快任务"), ctx_a)
    stream_b = None
    try:
        # A 跑完。★ 拿到终态事件就停住：此时 worker 已经归还了槽，
        #   但 A 的生成器还挂着 —— RunTask 的兜底归还还没执行。
        _pull_until(stream_a, agent_pb2.EVENT_TYPE_FINISHED)
        _wait_slot_free(servicer)

        # B 抢走那唯一一个槽，并且一直占着（慢任务卡在假 LLM 里）。
        ctx_b = _FakeContext()
        stream_b = servicer.RunTask(_req("t_b", "s_b", "慢任务"), ctx_b)
        ev = next(stream_b)
        assert ev.type == agent_pb2.EVENT_TYPE_STARTED

        # 关掉 A 的生成器 → 触发 A 的 RunTask 兜底归还。
        stream_a.close()

        # 关键断言：B 的槽还在。再 acquire 必须失败（used 仍应是 1）。
        got = servicer._slots.acquire()
        if got:
            servicer._slots.release()
        assert got is False, "A 的兜底归还把 B 的槽也放掉了 —— 归还不是幂等的"
    finally:
        if stream_b is not None:
            stream_b.close()
        stream_a.close()


def test_runtask_fallback_releases_slot_when_worker_is_stuck(db, monkeypatch, gate):
    """worker 卡死时，RunTask 的兜底归还是**唯一**的释放者。

    场景：上限 1，worker 卡在假 LLM 里（永不返回）。客户端跑路 → 流结束
    → RunTask 的 finally 执行 → 兜底归还。

    ★ 为什么这条重要：worker 自己那个 finally 是**永远轮不到**的（它还卡在
      LLM 调用里，连取消点都没到）。所以这条路径上兜底归还是唯一的释放者
      —— 它不执行，槽就永久少一个，而且没有任何自愈。

    把 _JOIN_TIMEOUT 调到极小值是为了让用例快：默认 10s 的话每次收尾都要
    干等 10 秒（worker 卡着，join 必然超时）。
    """
    entered = threading.Event()
    servicer = _make_servicer(
        db, monkeypatch, _blocking_llm(entered, gate), max_concurrent_tasks=1
    )
    monkeypatch.setattr("mini_agent.grpcserver.server._JOIN_TIMEOUT", 0.05)

    ctx = _FakeContext()
    stream = servicer.RunTask(_req("t1", "s1", "慢任务"), ctx)
    try:
        ev = next(stream)
        assert ev.type == agent_pb2.EVENT_TYPE_STARTED
        # 等 worker 真的进到假 LLM 里：不然它可能还没走到调用点，取消位
        # 一置它就提前退出了 —— 那它自己就把槽还了，这条用例盯的"兜底归还"
        # 就名存实亡。
        assert entered.wait(10), "worker 没进到假 LLM 里"

        # 客户端跑路 → 生成器被关掉 → _stream 的 finally 里 thread.join
        # 超时（worker 还卡着）→ RunTask 的 finally 执行兜底归还。
        stream.close()

        # 关键断言：槽还回来了。worker 其实还活着，它自己那个归还永远
        # 轮不到 —— 唯一的释放者就是兜底归还。
        got = servicer._slots.acquire()
        if got:
            servicer._slots.release()
        assert got is True, "兜底归还没有把槽还回来 —— 槽被永久吃掉了"
    finally:
        # 再关一次是空操作（生成器已经关过）。
        stream.close()

