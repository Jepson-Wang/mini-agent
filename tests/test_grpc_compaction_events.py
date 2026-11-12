"""压缩事件的 proto 枚举（A4）。

这两个事件以前按 EVENT_TYPE_UNSPECIFIED 发 —— Go 那侧于是每次压缩都收到一条
"未知类型的事件"告警。那条告警的本意是"对面升级了、我们没跟上"，拿它报日常
的压缩事件就把信号稀释了：真漏了某个新事件时没人看得见。

这里钉住三件事：
  1. 压缩事件有**专属**枚举，不是 UNSPECIFIED；
  2. 事件流里成对出现（compacting → compacted），顺序对；
  3. compacted 的 payload 带 ok 字段，语义是"压没压成"而不是"成功与否"。
"""
from __future__ import annotations

import json

import pytest

from mini_agent.context.compressor import CompressionPolicy, LLMCompressor
from mini_agent.gen.agent.v1 import agent_pb2
from mini_agent.grpcserver.server import _EVENT_TYPES


# ---------------------------------------------------------------------------
# 1. 映射表本身
# ---------------------------------------------------------------------------

def test_compaction_events_have_dedicated_proto_enums():
    """压缩事件不能落在 UNSPECIFIED 上。

    UNSPECIFIED 在 Go 那侧的映射表里没有对应项 → toEvent 翻成 EventUnknown →
    consume 每次压缩都打一条"未知类型"告警。
    """
    assert _EVENT_TYPES["compacting"] == agent_pb2.EVENT_TYPE_COMPACTING
    assert _EVENT_TYPES["compacted"] == agent_pb2.EVENT_TYPE_COMPACTED
    assert _EVENT_TYPES["compacting"] != agent_pb2.EVENT_TYPE_UNSPECIFIED
    assert _EVENT_TYPES["compacted"] != agent_pb2.EVENT_TYPE_UNSPECIFIED


def test_event_type_names_are_stable():
    """枚举名是 Go 那侧对齐的依据，改名等于改契约。"""
    assert agent_pb2.EventType.Name(agent_pb2.EVENT_TYPE_COMPACTING) == "EVENT_TYPE_COMPACTING"
    assert agent_pb2.EventType.Name(agent_pb2.EVENT_TYPE_COMPACTED) == "EVENT_TYPE_COMPACTED"


def test_every_registered_event_type_is_not_unspecified():
    """登记表里不该再有 UNSPECIFIED —— 那正是"没对齐"的信号。"""
    unspecified = [
        name for name, proto_type in _EVENT_TYPES.items()
        if proto_type == agent_pb2.EVENT_TYPE_UNSPECIFIED
    ]
    assert not unspecified, f"这些事件仍按 UNSPECIFIED 发: {unspecified}"


# ---------------------------------------------------------------------------
# 2. 真实事件流
# ---------------------------------------------------------------------------

class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


class _ToolCall:
    def __init__(self, call_id, name, args):
        self.id = call_id
        self.type = "function"
        self.function = type(
            "F", (), {"name": name, "arguments": json.dumps(args)}
        )()


def _iter_llm(scripted):
    """替身 call_llm：按脚本依次返回。"""
    from mini_agent.llm import LLMReply

    it = iter(scripted)

    def _call(messages, tools=None, **kw):
        msg = next(it)
        return LLMReply(message=msg, usage=None)

    return _call


@pytest.fixture
def serve_with_compression(db, monkeypatch):
    """起一个真 gRPC server，agent 带着压缩装配（阈值调到 1，几乎立刻触发）。"""
    import grpc
    from concurrent import futures

    from mini_agent.agent import Agent
    from mini_agent.grpcserver.server import AgentServicer
    from mini_agent.gen.agent.v1 import agent_pb2_grpc
    from mini_agent.tools.registry import registry

    registry.register(
        name="echo2", toolset="grpctest", description="回显",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
        handler=lambda text="": f"echoed:{text}",
    )

    servers = []

    def _make(llm):
        monkeypatch.setattr("mini_agent.agent.call_llm", llm)
        agent = Agent(
            db=db, toolset={"grpctest"},
            compressor=LLMCompressor(db, window=1000),
            # 阈值压到 10 token：任何请求都触发压缩。
            # ★ 触发的**结果**不重要 —— 历史太短时 select_boundary 选不出边界,
            #   压缩器不写检查点,Agent 于是报 compacted{ok:false, reason:"noop"}。
            #   而事件照样成对发出去 —— 这正是这里要验的:事件带的是专属枚举,
            #   以及"压没压成"如实写在 payload 的 ok 字段里。
            policy=CompressionPolicy(context_window=1000, trigger_ratio=0.01),
        )
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        agent_pb2_grpc.add_AgentServiceServicer_to_server(AgentServicer(agent), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        servers.append((server, channel))
        return agent_pb2_grpc.AgentServiceStub(channel)

    yield _make

    for server, channel in servers:
        channel.close()
        server.stop(0)


def test_compression_events_appear_in_the_stream_with_dedicated_types(serve_with_compression):
    """端到端：压缩发生时，流里出现的是专属枚举，不是 UNSPECIFIED。"""
    stub = serve_with_compression(_iter_llm([
        _Msg(content="想一下", tool_calls=[_ToolCall("c1", "echo2", {"text": "hi"})]),
        _Msg(content="最终答案"),
    ]))

    events = list(stub.RunTask(agent_pb2.RunTaskRequest(
        task_uid="t1", session_id="s1", input="问题")))

    names = [agent_pb2.EventType.Name(e.type) for e in events]
    assert "EVENT_TYPE_COMPACTING" in names, names
    assert "EVENT_TYPE_COMPACTED" in names, names
    # 不该再有 UNSPECIFIED —— 那说明有事件没登记
    assert "EVENT_TYPE_UNSPECIFIED" not in names, names

    # 成对：compacting 在 compacted 之前
    assert names.index("EVENT_TYPE_COMPACTING") < names.index("EVENT_TYPE_COMPACTED")


def test_compacted_payload_carries_ok(serve_with_compression):
    """compacted 的 payload 带 ok —— 语义是"压没压成"，不是"成功与否"。"""
    stub = serve_with_compression(_iter_llm([
        _Msg(content="想一下", tool_calls=[_ToolCall("c1", "echo2", {"text": "hi"})]),
        _Msg(content="最终答案"),
    ]))

    events = list(stub.RunTask(agent_pb2.RunTaskRequest(
        task_uid="t1", session_id="s1", input="问题")))

    compacted = [e for e in events
                 if agent_pb2.EventType.Name(e.type) == "EVENT_TYPE_COMPACTED"]
    assert compacted
    payload = json.loads(compacted[0].payload)
    assert "ok" in payload
    assert isinstance(payload["ok"], bool)


def test_compacting_payload_carries_token_count(serve_with_compression):
    """compacting 的 payload 带当前占用量 —— 排障时要知道"为什么触发的压缩"。"""
    stub = serve_with_compression(_iter_llm([
        _Msg(content="想一下", tool_calls=[_ToolCall("c1", "echo2", {"text": "hi"})]),
        _Msg(content="最终答案"),
    ]))

    events = list(stub.RunTask(agent_pb2.RunTaskRequest(
        task_uid="t1", session_id="s1", input="问题")))

    compacting = [e for e in events
                  if agent_pb2.EventType.Name(e.type) == "EVENT_TYPE_COMPACTING"]
    assert compacting
    payload = json.loads(compacting[0].payload)
    assert "tokens" in payload
    assert payload["tokens"] >= 0
