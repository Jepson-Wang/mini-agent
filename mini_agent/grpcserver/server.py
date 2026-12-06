"""AgentService 的 gRPC 实现：把无状态的 Agent 包成 Go 后端能调的服务。

这是继 CLI 之后的第二个 surface，和 __main__.py 平级、一样薄：session_id 由 Go
铸造并传进来，历史加载 / 崩溃补桩全在 run_conversation 内部完成，本模块只负责
**协议层**的三件事 ——

  1. 把 Agent 的进度回调翻成 TaskEvent 流（RunTask 是服务端流式）；
  2. 维护一张"在跑的任务"表，让 CancelTask 找得到该停哪一个；
  3. 把异常收敛成 EVENT_TYPE_ERROR，而不是让流裸断。

★ 线程模型（这是本文件最容易看错的地方）

    gRPC handler 线程            worker 线程
    ── RunTask 生成器 ──         ── run_conversation ──
         yield started
         q.get()  ◄──────────────── on_event() → q.put()
         yield ...                    ...
         q.get()  ◄──────────────── finished / error → q.put()
         return                     q.put(SENTINEL)

  run_conversation 是**阻塞**的，中途只通过回调对外说话；而 gRPC 的服务端流式
  要求 handler 不断 yield。两者对不上，所以中间垫一个队列，用两个线程把"推"
  变成"拉"。取消则是反方向的一位信号（threading.Event），由 handler 侧置位、
  worker 侧在 run_conversation 的取消点轮询。

★ 事件类型的字符串（"started"/"thinking"/...）和 Go 那边 agentclient.EventType
  的常量逐字对齐。它俩是同一份契约的两侧，改一边必须改另一边。
"""
from __future__ import annotations

import hmac
import ipaddress
import itertools
import json
import queue
import signal
import threading
import time
from concurrent import futures
from contextlib import contextmanager
from importlib import metadata
from typing import Iterator, Optional

import grpc

from mini_agent.agent import Agent, TaskCancelled
from mini_agent.config import DEFAULT_TOOLSET, settings
from mini_agent.context.compressor import build_compression
from mini_agent.gen.agent.v1 import agent_pb2, agent_pb2_grpc
from mini_agent.log import get_logger
from mini_agent.persistence.session_db import MiniSessionDB, PersistenceError

logger = get_logger(__name__)


def _version() -> str:
    """从包元数据读版本，避免和 pyproject.toml 各写一份。

    没装（直接从源码树跑）时给一个显眼的兜底，而不是假装是某个版本 ——
    Health 的 version 是给运维看"对面到底是哪个构建"的，猜一个比说不知道更坏。
    """
    try:
        return metadata.version("mini-agent")
    except metadata.PackageNotFoundError:
        return "0.0.0+source"


VERSION = _version()

# 事件队列容量。满了说明发送侧（gRPC）跟不上或者已经没了，见 _offer。
_QUEUE_MAXSIZE = 256
# 往满队列里塞一条事件最多等多久，超时即丢弃并取消任务。
_PUT_TIMEOUT = 5.0
# 消费侧轮询间隔：决定"worker 悄悄死了"最晚多久被发现。
_POLL_INTERVAL = 0.5
# 流结束后等 worker 线程退出的时间。
_JOIN_TIMEOUT = 10.0
# 同一个 session 上排队等前一个任务的上限，见 _SessionLocks。
_SESSION_WAIT_TIMEOUT = 300.0
# 优雅关闭时留给在途请求的时间。
_GRACE_PERIOD = 15.0

# ★ 并发护栏的三个数：
#
#     任务上限 = settings.grpc_max_workers            同时能跑的任务数
#     线程池   = 任务上限 + REJECT_HEADROOM
#     rpc 上限 = 线程池   + CONTROL_RESERVE
#
# 为什么线程池必须比任务上限大（这就是 REJECT_HEADROOM 存在的全部理由）：
#
#   grpc-python 对同步流式 handler 是「在池里一个线程内把整个生成器消费完」，
#   所以一个在跑的任务从 RunTask 一直占着池里的一个线程到流结束。满载时如果
#   没有富余线程，第 N+1 个任务的 handler **根本跑不起来** —— 它还排在池队列
#   里，于是「检查并发数并拒绝」这个动作永远没机会执行，请求会一直排到
#   30 分钟超时。富余线程的作用就是让 handler 有机会**立刻**检查并拒绝。
#
#   反过来说：拒绝这个动作本身也要一个线程来执行。没有富余线程时，"拒绝"
#   根本不可能发生 —— 这不是"拒绝得慢一点"，是"永远不拒绝"。
#
# 富余线程同时解决控制面饿死：Health / CancelTask 和 RunTask 共用同一个池，
#   任务占满线程时它们的 RPC 会排队等一个永远等不到的线程 —— 探活因此超时
#   （k8s 可能因此重启正在跑任务的 Pod），取消也发不出去（用户点了取消，
#   Agent 却没收到）。控制面调用都是毫秒级的，几个槽的吞吐远超需要。
#
# ★ 这两个数是**常量**，不给独立配置项。理由同 backend 侧 reconcileLockTTL
#   的做法：独立可配就意味着有人能配出一个小于任务上限的值，那时富余线程
#   静默失效而且毫无迹象 —— 症状是"并发护栏偶发不生效"，查起来极难。
#   写成由任务上限推导出来的常量，改上面那个时这里自动跟上。
REJECT_HEADROOM = 4
# 控制面余量：留给 Health / CancelTask 这类一元调用。
#
# 它不参与"任务能跑几个"的计算 —— 任务能跑几个由并发槽说了算。它管的是
# 「任务全占满时，控制面还有没有线程可用」。这个数只影响 rpc 上限，不影响
# 线程池大小。
CONTROL_RESERVE = 8

# 共享密钥放在哪个 metadata 键里。gRPC 会把 key 统一小写，这里就按小写写死，
# 免得两侧一个写 X-Agent-Token 一个写 x-agent-token 而对不上。
# 对应 Go 那侧 agentclient 的 agentTokenMetadataKey。
_AUTH_METADATA_KEY = "x-agent-token"

# 密钥最短长度，和 Go 那侧 config.minSecretLen 取同一个数。
# "填了个 8 位的" 比 "没填" 更危险：前者会让人以为已经防住了。
#
# ★ 按**字节**算，不按字符。Go 那侧 len() 数的是字节，这边 len() 数的是字符，
#   不统一的话同一个 token 会出现"Go 放行、Python 拒绝启动"这种两边打架的局面
#   （一个 20 字符 / 40 字节的 token 就能触发）。下面的 ASCII 限制让两者恒等，
#   这里仍然显式 encode 一次，把这件事写在代码里而不是靠推理。
_MIN_TOKEN_LEN = 32

# 密钥允许的字节范围：0x21..0x7E，即可见 ASCII，不含空格。
#
# 不是洁癖。这个值要放进 gRPC metadata 的 x-agent-token，而 metadata 的
# 非二进制键只接受 ASCII —— 塞个中文进去，配置校验放行、服务正常启动，
# 然后每一次调用都在传输层被打回来：
#
#   Metadata value for key x-agent-token is invalid: Illegal header value
#   → 客户端拿到 INTERNAL / "Invalid metadata"
#
# 日志里没有任何东西指向密钥格式，全靠猜。不含空格是因为空格在头部里合法，
# 但会被两端的修剪逻辑吃掉，是另一个同样难查的坑。
# 和 Go 那侧 config.checkWireSecret 是同一条规则，改一边必须改另一边。
_TOKEN_MIN_BYTE = 0x21
_TOKEN_MAX_BYTE = 0x7E

# payload 上限。gRPC 这条路没有 HTTP binding tag 挡着，不截的话一次 read_file
# 就能把几 MB 推给对面（而且会跟着任务详情回显给用户）。
_MAX_PAYLOAD = 8192
# error 的 payload 单独收紧：Go 那侧要把它写进 tasks.error_msg，
# 那一列对齐的是 dto.TaskCallbackReq 的 max=2000。这里先截，对面还会再截一次。
_MAX_ERROR_PAYLOAD = 2000

# 本地事件名 → proto 枚举。键必须和 Go 的 agentclient.EventType 逐字一致。
_EVENT_TYPES = {
    "started": agent_pb2.EVENT_TYPE_STARTED,
    "thinking": agent_pb2.EVENT_TYPE_THINKING,
    "tool_call": agent_pb2.EVENT_TYPE_TOOL_CALL,
    "tool_result": agent_pb2.EVENT_TYPE_TOOL_RESULT,
    "finished": agent_pb2.EVENT_TYPE_FINISHED,
    "error": agent_pb2.EVENT_TYPE_ERROR,
    # 压缩进度。proto 里已有专门的枚举（EVENT_TYPE_COMPACTING / _COMPACTED），
    # Go 那侧也认得 —— 不再按 UNSPECIFIED 发。
    # ★ 为什么现在能改了：以前发 UNSPECIFIED，Go 那侧每次压缩都会收到一条
    #   "未知类型的事件"告警。而那条告警的意义是"对面升级了、我们没跟上"——
    #   拿它报"对面没跟上"的日常事件，信号就被稀释了：真漏了某个新事件时，
    #   这条告警已经淹没在压缩告警里。
    # ★ 两边必须同时升级。 Go 侧还没认这两个枚举时，它们会落进 toEvent 的
    #   EventUnknown 分支（照样往下发、只多一条 Warn）—— 不会错认成别的类型，
    #   因为 proto3 的枚举是开放的、老客户端遇到不认识的值只当 unknown。
    "compacting": agent_pb2.EVENT_TYPE_COMPACTING,
    "compacted": agent_pb2.EVENT_TYPE_COMPACTED,
}

# 队列里的"没有更多事件了"标记。用独一无二的哨兵对象，不用 None ——
# None 是个合法的普通值，将来谁往队列里放了个 None 就会提前截断整条流。
_SENTINEL = object()


def _truncate(text: str, limit: int) -> str:
    """超长就截断并留个明显的尾巴，别让对面以为这就是全部内容。"""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…[truncated {len(text) - limit} chars]"


def _trace_id(context: grpc.ServicerContext, from_field: str = "") -> str:
    """取本次调用的 trace_id：优先消息体里的字段，其次 metadata。

    Go 那侧目前把 trace_id 放在**消息体**里（见 agentclient.StartTaskReq），
    所以只读 metadata 的话永远是 '-'，链路在我们这里就断了。metadata 作为
    兜底保留，方便 grpcurl 之类的工具手动调试。
    """
    if from_field:
        return from_field
    md = dict(context.invocation_metadata() or ())
    return md.get("x-trace-id", "-")


class _TaskHandle:
    """一个在跑的任务在服务端的全部把手。

    目前只有一位取消信号。它是 threading.Event 而不是 bool，因为置位方
    （handler 线程 / CancelTask 的 RPC 线程）和读取方（worker 线程）不是同一个，
    需要一个有内存屏障保证的东西。
    """

    __slots__ = ("task_uid", "cancel")

    def __init__(self, task_uid: str):
        self.task_uid = task_uid
        self.cancel = threading.Event()


class _TaskRegistry:
    """task_uid → _TaskHandle。CancelTask 靠它找到该停哪个任务。

    进程内的表，重启即空 —— 这没问题：重启后本来也没有任务在跑，取消一个
    不存在的任务如实返回 cancelled=false 就是正确答案。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, _TaskHandle] = {}

    def register(self, task_uid: str) -> Optional[_TaskHandle]:
        """登记一个任务。task_uid 已在跑则返回 None（调用方要拒绝这次请求）。

        拒绝重复而不是接受：同一个 task_uid 跑两遍会把两份事件流写到同一条
        任务上，Go 那边按 task_uid 更新状态，最后谁赢取决于时序。宁可让重复
        的那次响亮失败。
        """
        with self._lock:
            if task_uid in self._tasks:
                return None
            handle = _TaskHandle(task_uid)
            self._tasks[task_uid] = handle
            return handle

    def unregister(self, task_uid: str) -> None:
        with self._lock:
            self._tasks.pop(task_uid, None)

    def cancel(self, task_uid: str) -> bool:
        """置位取消信号。返回 False 表示这个任务不在跑（早结束了 / 从没来过）。"""
        with self._lock:
            handle = self._tasks.get(task_uid)
        if handle is None:
            return False
        handle.cancel.set()
        return True

    def cancel_all(self) -> int:
        """关服务时把在途任务全叫停。返回叫停了几个。"""
        with self._lock:
            handles = list(self._tasks.values())
        for h in handles:
            h.cancel.set()
        return len(handles)


class _SessionBusy(Exception):
    """等不到 session 的执行权（前一个任务跑太久）。"""


class _SessionLocks:
    """按 session_id 串行化 run_conversation。**这不是优化，是正确性。**

    一个 session 的历史是一条**线性 transcript**，而 run_conversation 的形状是
    「读全量历史 → 往末尾追加若干条」。两个任务同时对同一个 session 跑，两条
    对话就会在库里交织成一坨：

        user(A) user(B) assistant(B) tool(B) assistant(A) tool(A) ...

    而且这个损坏是**永久**的 —— 之后每一轮都会把这坨东西发给模型。两个任务还
    都会报成功，没有任何告警。CLI 时代碰不到（单线程 REPL），是 gRPC 这个
    surface 让它变得可达，所以必须在这一层挡住。

    为什么是排队而不是直接拒：一个会话里的消息本来就是有先后的，用户连着发两句
    话是完全正常的操作，让第二句失败很难解释。排队则两句都能被回答、且顺序正确。
    但等待有上限（_SESSION_WAIT_TIMEOUT）：等不到就如实失败，不能让一个卡死的
    任务把后面所有请求连同 worker 线程一起拖住。

    锁按需创建、用完即弃（引用计数），否则长期运行的进程里 session 一多，
    这张表就只涨不缩。
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._refs: dict[str, int] = {}

    def _take(self, session_id: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[session_id] = lock
            self._refs[session_id] = self._refs.get(session_id, 0) + 1
            return lock

    def _drop(self, session_id: str) -> None:
        with self._guard:
            n = self._refs.get(session_id, 0) - 1
            if n <= 0:
                # 引用计数覆盖「持有者 + 所有等待者」，归零说明没人再碰它了，
                # 可以安全丢弃 —— 不会有人还攥着这把锁。
                self._refs.pop(session_id, None)
                self._locks.pop(session_id, None)
            else:
                self._refs[session_id] = n

    @contextmanager
    def hold(self, session_id: str, timeout: float, cancel: threading.Event):
        """拿到该 session 的执行权。拿不到抛 _SessionBusy，等待中被取消抛 TaskCancelled。

        分段 acquire 而不是一次性 acquire(timeout=全程)，是为了在排队期间也能
        响应取消 —— 用户在排队时点了取消，不该等到轮上了才反应过来。
        """
        lock = self._take(session_id)
        deadline = time.monotonic() + timeout
        acquired = False
        try:
            while True:
                if cancel.is_set():
                    raise TaskCancelled(f"session={session_id} 排队期间被取消")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _SessionBusy(session_id)
                if lock.acquire(timeout=min(0.5, remaining)):
                    acquired = True
                    break
            yield
        finally:
            if acquired:
                lock.release()
            self._drop(session_id)


class _TaskSlots:
    """同时能跑的任务数的闸。满了**立刻**拒绝，不排队。

    为什么不能排队：排队正是这道闸要修的那个坑。队列在 gRPC 的线程池里，
    handler 轮不到，"拒绝"这个动作也就没机会执行 —— 对面只能等 30 分钟
    超时。排队看起来"不丢请求"，实际上只是把"立刻告诉对面失败"推迟成
    "对面自己超时"，而且那期间还占着一个在途 RPC。

    为什么用锁：acquire 必须是原子的。两个线程同时看到"还有一个空位"然后
    都放行，任务数就超了 —— 而超限恰恰是这道闸要防的那件事。读-改-写之间
    一旦有缝，闸就成了摆设。

    注意它数的是「正在跑的任务」，不是「在途的 RPC」。Health / CancelTask
    这类一元调用不占槽，所以任务跑满时探活和取消照样能进来。
    """

    def __init__(self, limit: int):
        self._limit = limit
        self._lock = threading.Lock()
        self._used = 0

    def acquire(self) -> bool:
        """抢一个槽。满了返回 False —— **不排队**（见上面的说明）。"""
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def release(self) -> None:
        """归还一个槽。归还次数多于占用次数时不会把计数带成负数。"""
        with self._lock:
            if self._used > 0:
                self._used -= 1


class _SlotLease:
    """一次槽占用的凭证。归还是**幂等**的 —— 第二次归还是空操作。

    为什么需要幂等：同一个任务的槽在**三处**归还 —— 登记失败那条
    （RunTask 里 register 返回 None 时）、worker 正常收尾时一次、RunTask 的
    finally 里兜底一次（覆盖 thread.start() 失败、客户端跑路、worker 卡死
    这些 worker 自己还不了槽的路径）。正常路径上 worker 先跑，后两处必须
    是空操作。

    不幂等的话，那第二次归还会把**别的任务**的槽放出来 —— 闸就漏了，而且
    症状是"并发数偶尔超过上限"，完全不可复现。所以幂等不是洁癖，是防漏。
    """

    __slots__ = ("_slots", "_lock", "_released")

    def __init__(self, slots: _TaskSlots):
        self._slots = slots
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._slots.release()


class _TokenAuthInterceptor(grpc.ServerInterceptor):
    """服务间鉴权：没带对 x-agent-token 的调用一律 UNAUTHENTICATED。

    这个 surface 的权限比 Go 那侧的 /internal 还大 —— 能跑任意任务（attacker
    自选 session_id）、读写工作区、无上限地烧 LLM 额度。而 /internal 尚且要
    校验共享密钥（middleware.InternalAuth），这边一层都没有是说不通的。

    实现上有两个点值得说明：

      * 用 hmac.compare_digest 而不是 ==。后者会在第一个不同的字节上提前返回，
        逐字节计时就能把密钥一位一位问出来。理由和 Go 那侧的
        subtle.ConstantTimeCompare 完全一样。
      * 拒绝时返回的是一个 unary_unary handler，哪怕被拦的是服务端流式方法。
        这是 grpc-python 官方示例的写法，成立的原因是这个 handler 只调
        context.abort()，它直接抛异常，根本走不到"按方法类型返回响应"那一步。

    不给 Health 开后门：一个不用鉴权的探针会把版本号白送出去，
    而版本号正是挑 exploit 时最想要的第一条信息。
    """

    def __init__(self, token: str):
        # 存成 bytes:hmac.compare_digest 对含非 ASCII 的 str 直接抛 TypeError
        # （"comparing strings with non-ASCII characters is not supported"）。
        # serve() 已经在启动时把非 ASCII 的密钥挡掉了，这里再退一步用 bytes 比，
        # 是为了让这个类**单独拿出来用也不会炸** —— 它是个安全组件，
        # 最坏的失败形态不该是"抛异常"。
        self._token = token.encode("utf-8")
        self._deny = grpc.unary_unary_rpc_method_handler(self._abort)

    @staticmethod
    def _abort(request, context):
        # 不区分"没带"和"带错了",也绝不把收到的值记进日志 ——
        # 那等于把别人手抖贴错的真密钥写进日志系统。
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "凭证无效")

    def intercept_service(self, continuation, handler_call_details):
        md = dict(handler_call_details.invocation_metadata or ())
        got = md.get(_AUTH_METADATA_KEY, "")
        if isinstance(got, str):
            got = got.encode("utf-8", errors="replace")
        if hmac.compare_digest(got, self._token):
            return continuation(handler_call_details)
        logger.warning("gRPC 鉴权失败 method=%s", handler_call_details.method)
        return self._deny


def _is_loopback(host: str) -> bool:
    """host 是不是只有本机能连上。

    解析成 IP 再问 is_loopback，而不是拿字符串比 "127.0.0.1" ——
    127.0.0.2、::ffff:127.0.0.1 这些同样只对本机可达，硬编码会漏。
    解析不出来的（真域名、通配的 "" 和 "[::]"）一律按"对外可达"处理：
    这里判错的代价是不对称的，宁可多要一次密钥。
    """
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_token(token: str) -> None:
    """校验共享密钥的长度和字符集。不合格就拒绝启动。

    错误信息里绝不出现密钥本身、也不出现它的任何一段 —— 这条会进启动日志，
    而启动日志通常是收集上去的。位置信息（第几个字节）足够定位问题了。
    """
    raw = token.encode("utf-8")
    if len(raw) < _MIN_TOKEN_LEN:
        raise SystemExit(
            f"MINI_AGENT_GRPC_TOKEN 至少 {_MIN_TOKEN_LEN} 字节，当前 {len(raw)} 字节。"
        )
    for i, b in enumerate(raw, start=1):
        if b < _TOKEN_MIN_BYTE or b > _TOKEN_MAX_BYTE:
            raise SystemExit(
                f"MINI_AGENT_GRPC_TOKEN 第 {i} 个字节不是可见 ASCII 字符。"
                f"它要放进 gRPC metadata，非 ASCII 会让"
                f"每一次调用都在传输层被拒"
                f"（Illegal header value），而启动时看不出任何异常。"
                f"用 openssl rand -base64 48 生成。"
            )


def _bind_target(host: str, port: int) -> str:
    """拼 add_insecure_port 要的地址。IPv6 字面量得套方括号，否则冒号会被当分隔符。"""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


class AgentServicer(agent_pb2_grpc.AgentServiceServicer):
    """AgentService 的实现。一个实例服务所有请求，内部无 per-session 状态。"""

    def __init__(
        self, agent: Agent, max_concurrent_tasks: int = settings.grpc_max_workers
    ):
        self._agent = agent
        self._tasks = _TaskRegistry()
        self._sessions = _SessionLocks()
        # 并发闸：同时能跑的任务数上限。满了立刻拒绝，不排队（见 _TaskSlots）。
        # 默认值取现有配置，测试可以传一个很小的数字自建 servicer。
        self._slots = _TaskSlots(max_concurrent_tasks)

    # ---------- Health ----------

    def Health(self, request, context):
        """自检。ok 反映的是"我还能干活吗"，不是"这个进程还在吗"。

        硬编码 ok=True 是错的：进程还在但库打不开（磁盘满、文件被删、权限变了）
        时，每个任务都会在落库那步失败，而探针一路绿灯。Go 那侧专门为这件事
        区分了两种结果 —— 拿不到回应叫"问不到"，拿到 ok=False 叫"问到了，
        它说自己不好"（见 agentclient.Client.Health 的注释）。后者永远产生不了
        的话，那个区分就是摆设，/health 的 agent 字段实际只有两态。

        这里只探库不探 LLM：探 LLM 要发一次真请求，既花钱又慢，而 /health 是
        被按秒轮询的。库是每个任务的必经之路，探它性价比最高。
        """
        ok = True
        try:
            self._agent.db.ping()
        except PersistenceError as e:
            # 不把原始错误回给对面：它会进 Go 的 /health 响应，而那条路径
            # 是对外的（TestHealth_ProbeErrorNotEchoed 盯的就是这件事）。
            # 详情只留在本地日志里。
            logger.error("Health 自检失败：数据库不可用 %s", e)
            ok = False
        logger.debug("Health ok=%s trace=%s", ok, _trace_id(context))
        return agent_pb2.HealthResponse(ok=ok, version=VERSION)

    # ---------- RunTask ----------

    def RunTask(self, request, context) -> Iterator[agent_pb2.TaskEvent]:
        task_uid = request.task_uid
        trace_id = _trace_id(context, request.trace_id)

        # 入参校验放最前面。task_uid 是整条链路的关联键，session_id 决定历史
        # 落在哪 —— 任一为空都会让后面所有事件失去归属，早拒比晚错好。
        if not task_uid:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "task_uid 不能为空")
        if not request.session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id 不能为空")

        # ★ 先抢并发槽，再登记任务。顺序反了的话，被拒的任务会在
        #   _TaskRegistry 里留下一条残留 —— 之后用同一个 task_uid 重发会撞上
        #   ALREADY_EXISTS，而那个任务其实从没跑过。对面会以为"这个任务已经
        #   在跑了"，可实际上它连 started 事件都没发出来过。
        if not self._slots.acquire():
            # RESOURCE_EXHAUSTED 是 gRPC 表示"并发超限"的标准码，
            # grpc-python 自己的 maximum_concurrent_rpcs 用的也是它 ——
            # 对面不用为"Agent 自己的并发满了"和"服务端满了"准备两套处理。
            logger.warning(
                "并发任务数已达上限，拒绝新任务 task=%s trace=%s",
                task_uid, trace_id,
            )
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "并发任务数已达上限")
        # 槽的凭证：归还幂等，所以三个释放点（登记失败、worker 收尾、本函数
        # 的 finally 兜底）不会互相把别人的槽放出来。
        lease = _SlotLease(self._slots)

        # ★ 「拿到槽」和「进入主 try」之间还有几句会抛异常的代码。以前它们在
        #   try 之外：register / add_callback 抛了的话，下面**两个**释放点
        #   （worker 收尾、RunTask 兜底）都够不着 → 这个名额就永久少一个，
        #   没有自愈、没有日志，症状是「跑着跑着就全拒了」。
        #   所以这一段自己包一层：异常时先还槽，再原样抛出去。
        try:
            handle = self._tasks.register(task_uid)
            if handle is None:
                # 登记失败（重复 task_uid）：槽也得还回去，理由同上。
                # ★ 这里不写 lease.release()：abort 是靠抛异常中止的，
                #   写两处的话「哪条路径漏了」很难看出来 —— 统一由下面的
                #   except 兜住，重复 uid 那条路也就自然覆盖了。
                context.abort(
                    grpc.StatusCode.ALREADY_EXISTS,
                    f"任务 {task_uid} 已在运行中，拒绝重复发起",
                )
            # 客户端断开 / 超时 / 主动 cancel 时，gRPC 会回调这里 —— 顺手把取消位
            # 置上，让 worker 别再对着一条没人收的流干活。
            context.add_callback(handle.cancel.set)

            logger.info(
                "RunTask 开始 task=%s session=%s trace=%s input=%r",
                task_uid, request.session_id, trace_id, _truncate(request.input, 80),
            )
        except BaseException:
            # BaseException 而不是 Exception：GeneratorExit / KeyboardInterrupt
            # 同样意味着「不会再有人还这个槽」，一样要还。
            #
            # ★ 走到这里的 handle 要么是 None（重复 uid，abort 抛的），要么
            #   根本没被赋上（register 抛的）—— 所以下面那个主 try/finally
            #   **根本不会执行**，handle 的解引用不会炸。
            lease.release()
            raise

        try:
            yield from self._stream(request, handle, trace_id, lease)
        finally:
            # 无论正常收尾、客户端跑路（GeneratorExit）还是异常，都要摘牌，
            # 否则这个 task_uid 会永远占着注册表、再也发不起来。
            handle.cancel.set()
            self._tasks.unregister(task_uid)
            # 兜底归还并发槽。正常路径上 worker 已经归还过了，这里是空操作
            # （归还幂等，见 _SlotLease）；worker 根本没跑起来的路径
            # （thread.start() 失败、生成器被立刻关掉）靠这里兜住。
            lease.release()
            logger.info("RunTask 结束 task=%s trace=%s", task_uid, trace_id)

    def _stream(
        self, request, handle: _TaskHandle, trace_id: str, lease: _SlotLease
    ) -> Iterator[agent_pb2.TaskEvent]:
        """把 worker 推进队列的事件拉出来变成流。见文件头的线程模型图。"""
        task_uid = handle.task_uid
        q: queue.Queue = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        # seq 从 1 开始单调递增（proto 里写死的约定，Go 拿它排序去重）。
        # itertoaols.count 本身不是线程安全的，所以**只在这个线程**里取号 ——
        # worker 只管往队列里放内容，编号一律由消费侧统一发。
        seq = itertools.count(1)

        def on_event(event_type: str, payload: str) -> None:
            _offer(q, handle, (event_type, payload), trace_id)

        def cancel_check() -> bool:
            return handle.cancel.is_set()

        def worker() -> None:
            try:
                # 同一个 session 上串行，见 _SessionLocks。锁在 worker 线程里拿，
                # 不在 handler 线程里 —— 排队期间 handler 还得能把 started 发出去
                # 并保持流活着，不然对面会以为我们死了。
                with self._sessions.hold(
                    request.session_id, _SESSION_WAIT_TIMEOUT, handle.cancel
                ):
                    out = self._agent.run_conversation(
                        request.session_id,
                        request.input,
                        # ★ task_uid 是重试幂等键：Go 断流重发同一任务时靠它认出"是同一个"
                        task_uid=task_uid,
                        on_event=on_event,
                        cancel_check=cancel_check,
                    )
                # ★ completed=False 必须发 error，不能发 finished。
                #   Go 那侧只看事件类型定状态（finished→succeeded），根本不解析
                #   payload。发 finished 的话，一个撞了 IterationBudget 上限、
                #   压根没回答用户的任务会显示成"成功"，正文是
                #   "(stopped: iteration budget exhausted)" —— 那是最坏的一种
                #   错误：它不报警，只是悄悄给了个不对的答案。
                if out.get("completed"):
                    _offer(q, handle, ("finished", json.dumps(out, ensure_ascii=False)), trace_id)
                else:
                    logger.warning(
                        "任务未完成（预算耗尽）task=%s trace=%s used_turns=%s",
                        task_uid, trace_id, out.get("used_turns"),
                    )
                    _offer(q, handle, ("error", out.get("final_response") or "任务未完成"), trace_id)
            except TaskCancelled:
                # 取消是**正常结局**，不是失败：不发 finished 也不发 error，
                # 直接让流干净地 EOF。Go 那边收到 EOF 不改状态 —— 正确，因为
                # 库里在通知我们之前就已经是 canceled 了（先落库、再通知）。
                logger.info("任务被取消 task=%s trace=%s", task_uid, trace_id)
            except _SessionBusy:
                # 前一个任务占着这个 session 超过了等待上限。如实失败 ——
                # 硬跑下去会把两段对话交织进同一条 transcript，那是永久损坏。
                logger.error(
                    "等 session 执行权超时 task=%s session=%s trace=%s",
                    task_uid, request.session_id, trace_id,
                )
                _offer(q, handle, (
                    "error",
                    f"会话 {request.session_id} 上有任务已运行超过 "
                    f"{_SESSION_WAIT_TIMEOUT:.0f}s，本任务未执行",
                ), trace_id)
            except PersistenceError as e:
                # 单独接一手只为日志分级：这类错误是环境问题（库锁死、磁盘满），
                # 不是模型或工具的问题，排查方向完全不同。
                logger.error("任务持久化失败 task=%s trace=%s: %s", task_uid, trace_id, e)
                _offer(q, handle, ("error", f"持久化失败: {e}"), trace_id)
            except Exception as e:  # noqa: BLE001 —— 兜底必须够宽，见下
                # 这个 except 是流的**唯一**保险。漏掉它的话，worker 线程静静
                # 死掉，队列里再没有东西，消费侧只能等到轮询发现线程没了才收摊，
                # 而 Go 那边看到的是一条毫无解释的 EOF —— 任务会被当成成功。
                #
                # 只把类型和消息放进 payload，不带 traceback：那东西会跟着任务
                # 详情回显给最终用户，里面有文件路径、甚至可能有请求 URL。
                logger.exception("任务异常 task=%s trace=%s", task_uid, trace_id)
                _offer(q, handle, ("error", f"{type(e).__name__}: {e}"), trace_id)
            finally:
                # ★ 先归还并发槽，再投哨兵。
                #   _offer 最坏会阻塞 _PUT_TIMEOUT（5 秒）—— 让一个已经干完活
                #   的任务在这段时间里还占着"能跑的任务"的名额，是纯粹的浪费：
                #   那 5 秒里它什么也没在跑，却挡着别人开始。
                #   归还幂等，所以 RunTask 的 finally 里那次是空操作。
                lease.release()
                # 哨兵也可能投不进去（消费侧已经走了），所以消费侧不能只靠它，
                # 还得会自己发现线程死了 —— 见下面的 is_alive 分支。
                _offer(q, handle, _SENTINEL, trace_id)

        thread = threading.Thread(
            target=worker, name=f"agent-task-{task_uid}", daemon=True
        )
        thread.start()

        try:
            yield _event(task_uid, "started", "", next(seq))

            while True:
                try:
                    item = q.get(timeout=_POLL_INTERVAL)
                except queue.Empty:
                    if thread.is_alive():
                        continue
                    # worker 没了却没留下哨兵（投递超时被丢）。它已经死了，
                    # 不会再有新事件，把队列里压着的排空就可以收摊了。
                    yield from _drain(q, task_uid, seq)
                    break

                if item is _SENTINEL:
                    break
                yield _event(task_uid, item[0], item[1], next(seq))
        finally:
            # 流不管怎么结束，worker 都得跟着停：客户端跑了还继续烧 LLM 额度
            # 是最贵的一种泄漏。置位 + 等它到下一个取消点。
            handle.cancel.set()
            thread.join(timeout=_JOIN_TIMEOUT)
            if thread.is_alive():
                # 等不到通常意味着卡在一次没有取消点的长调用里（比如一次很慢的
                # LLM 请求）。线程是 daemon，不会拖住进程退出，但值得留一条记录。
                logger.warning(
                    "worker 线程在 %.0fs 内没停下 task=%s trace=%s",
                    _JOIN_TIMEOUT, task_uid, trace_id,
                )

    # ---------- CancelTask ----------

    def CancelTask(self, request, context):
        trace_id = _trace_id(context, request.trace_id)
        task_uid = request.task_uid

        if not task_uid:
            return agent_pb2.CancelTaskResponse(
                cancelled=False, message="task_uid 不能为空"
            )

        logger.info(
            "CancelTask task=%s trace=%s reason=%r",
            task_uid, trace_id, _truncate(request.reason, 200),
        )

        if not self._tasks.cancel(task_uid):
            # 不在表里 = 早就跑完了、从没发起过、或者发起它的进程已经重启。
            # 这三种我们区分不了，也不必区分：对面是 best-effort 调用，库里
            # 已经是 canceled 了。message 必须说人话 —— 那是对面唯一能拿到的
            # 失败解释（见 proto 里的注释）。
            return agent_pb2.CancelTaskResponse(
                cancelled=False,
                message=f"任务 {task_uid} 不在运行中（已结束、从未发起，或本进程重启过）",
            )

        # 置位即返回，不等它真的停。取消点最坏要等一次 LLM 调用返回，
        # 而对面只给了 10s（agentclient.cancelTimeout）—— 等下去只会双双超时。
        return agent_pb2.CancelTaskResponse(cancelled=True, message="")

    # ---------- 关闭 ----------

    def shutdown(self) -> None:
        """叫停所有在途任务。给 serve() 在优雅关闭时调。"""
        n = self._tasks.cancel_all()
        if n:
            logger.info("正在叫停 %d 个在途任务", n)


# ---------- 模块级小工具 ----------


def _event(task_uid: str, event_type: str, payload: str, seq: int) -> agent_pb2.TaskEvent:
    """组一条 TaskEvent。时间戳是 Unix 毫秒（proto 里写死的约定）。"""
    proto_type = _EVENT_TYPES.get(event_type)
    if proto_type is None:
        # 我们自己发出了一个没登记的类型 —— 是本进程的 bug，不是对面的。
        # 发 UNSPECIFIED 而不是丢弃：payload 还在，对面记一条 unknown 就能
        # 发现"你们加了新事件却没跟 Go 那边对齐"。
        logger.warning("未登记的事件类型 %r，按 UNSPECIFIED 发出", event_type)
        proto_type = agent_pb2.EVENT_TYPE_UNSPECIFIED

    limit = _MAX_ERROR_PAYLOAD if event_type == "error" else _MAX_PAYLOAD
    return agent_pb2.TaskEvent(
        task_uid=task_uid,
        type=proto_type,
        seq=seq,
        payload=_truncate(payload, limit),
        timestamp=int(time.time() * 1000),
    )


def _offer(q: queue.Queue, handle: _TaskHandle, item, trace_id: str) -> bool:
    """尽力把一条事件放进队列；放不进去就丢掉并叫停任务。

    ★ 绝不无限阻塞。 队列满意味着消费侧跟不上或者已经没了（客户端断开后
    没人再 get）。这时候把 worker 阻塞在 put 上是最坏的选择：任务停不下来、
    线程回收不了、LLM 额度继续烧。丢事件 + 置取消位，让任务在下一个取消点
    自己收场 —— 事件是可丢的，一个停不下来的任务不是。
    """
    try:
        q.put(item, timeout=_PUT_TIMEOUT)
        return True
    except queue.Full:
        logger.warning(
            "事件队列 %.0fs 内仍满，丢弃事件并取消任务 task=%s trace=%s",
            _PUT_TIMEOUT, handle.task_uid, trace_id,
        )
        handle.cancel.set()
        return False


def _drain(q: queue.Queue, task_uid: str, seq) -> Iterator[agent_pb2.TaskEvent]:
    """把队列里**现存**的事件全吐出来，不等新的。

    只在确认 worker 已经退出之后调用 —— 那时不会再有新事件进来，排空即完整。
    """
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return
        if item is _SENTINEL:
            return
        yield _event(task_uid, item[0], item[1], next(seq))


# ---------- 启动 ----------


def _pool_sizes(max_workers: int) -> tuple[int, int]:
    """算出 (线程池大小, maximum_concurrent_rpcs)。

    两个数都由任务上限推导，不是各自拍脑袋定的 —— 理由见 REJECT_HEADROOM
    的注释。放在一个函数里是因为这两处必须一起变：池子小了富余线程就没了，
    而"池子小了"这件事没有任何症状，只表现为"并发超限偶尔不生效"。

    ★ 测试也走这个函数。测试自建 server 时如果自己算一遍池子大小，
      生产代码改了池子的算法而测试没改，测试就会替生产把 bug 盖住。
    """
    pool = max_workers + REJECT_HEADROOM
    return pool, pool + CONTROL_RESERVE


def serve(
    port: Optional[int] = None,
    max_workers: Optional[int] = None,
    host: Optional[str] = None,
    token: Optional[str] = None,
) -> None:
    """起 gRPC server 并阻塞，直到收到 SIGINT / SIGTERM。"""
    port = settings.grpc_port if port is None else port
    max_workers = settings.grpc_max_workers if max_workers is None else max_workers
    host = settings.grpc_host if host is None else host
    token = settings.grpc_token if token is None else token

    # 密钥策略：绑回环可以不配（本机开发），一旦往外绑就必须配。
    #
    # 取向和 Go 那侧的 AGENT_CALLBACK_SECRET 一致 —— 宁可拒绝启动，也不要
    # "能跑但没防护"。区别只在于这边是启动期就拒：/internal 漏配时受影响的
    # 是一组接口，而这里漏配时受影响的是整个进程的全部能力。
    if not token and not _is_loopback(host):
        raise SystemExit(
            f"监听地址 {host} 不是回环，但没有配 MINI_AGENT_GRPC_TOKEN。\n"
            "这个端口能跑任意任务、读写工作区、消耗 LLM 额度，不能裸奔。\n"
            "要么设 MINI_AGENT_GRPC_TOKEN（Go 那侧对应 AGENT_GRPC_TOKEN，两边必须一致），\n"
            "要么把 MINI_AGENT_GRPC_HOST 设回 127.0.0.1。"
        )
    if token:
        _check_token(token)

    if not settings.deepseek_api_key:
        # 和 CLI 同样的前置检查。没有 key 也能把端口听起来，但每个任务都会在
        # 第一次 LLM 调用时炸 —— 那时错误已经变成一条 error 事件传到 Go 那边，
        # 排查要绕一大圈。启动时就说清楚。
        raise SystemExit("缺少 DEEPSEEK_API_KEY：请复制 .env.example 为 .env 并填入 key。")

    # 开库失败（路径无权限 / 磁盘满 / 文件损坏）给一句人话，别甩 traceback。
    # 同 __main__.py 的处理，理由也一样：这是启动期的环境问题，不是程序 bug。
    try:
        db = MiniSessionDB(settings.db_path())
    except PersistenceError as e:
        raise SystemExit(
            f"无法打开数据库：{e}\n位置：{settings.db_path()}\n"
            f"若确认这个文件已损坏，删掉它即可重新开始（会丢失全部历史会话）。"
        )
    # 压缩装配和 CLI 共用 build_compression（见 config.DEFAULT_TOOLSET 的说明：
    # 两个 surface 不能互相 import）。关闭时返回 {}，Agent 完全不介入。
    agent = Agent(
        db=db,
        toolset=DEFAULT_TOOLSET,
        max_turns=settings.max_turns,
        max_tool_output_tokens=settings.tool_output_max_tokens,
        max_tool_output_round_tokens=settings.tool_output_round_max_tokens,
        **build_compression(db),
    )
    servicer = AgentServicer(agent, max_concurrent_tasks=max_workers)

    pool_size, rpc_limit = _pool_sizes(max_workers)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=pool_size),
        interceptors=[_TokenAuthInterceptor(token)] if token else [],
        # ★ 在途 RPC 的硬上限。达到上限时 grpc 的核心直接拒掉新来的 RPC
        #   （RESOURCE_EXHAUSTED），**不占任何线程** —— 这一点很关键：
        #   靠线程池排队拒的请求会占着一个在途名额排队，而被核心直接拒掉的
        #   连排队都不排。
        #   它数的是**所有**在途 RPC（含排队中的，也含 Health / CancelTask），
        #   所以要比任务上限大出富余线程和控制面余量，见 _pool_sizes。
        maximum_concurrent_rpcs=rpc_limit,
    )
    agent_pb2_grpc.add_AgentServiceServicer_to_server(servicer, server)

    # add_insecure_port 返回 0 表示端口没绑上（被占用 / 无权限）。不检查的话
    # 服务会"正常启动"然后谁也连不上。
    if server.add_insecure_port(_bind_target(host, port)) == 0:
        raise SystemExit(f"{host}:{port} 绑定失败（被占用或无权限）")

    server.start()
    # 只说鉴权开没开，不打密钥、也不打它的长度或指纹。
    #
    # ★ 三个数都要打出来：任务上限、线程池大小、rpc 上限。排查并发问题时
    #   得能一眼看出"池子多大、闸门多大"，否则看到一个"并发超限"只能猜。
    #   尤其池大小不是任务上限 —— 池比任务上限大出来的那截正是富余线程，
    #   打 workers=%d 会让人以为池子就是闸门。
    logger.info(
        "gRPC server 已启动 host=%s port=%d task_limit=%d pool=%d rpc_limit=%d "
        "auth=%s model=%s version=%s",
        host, port, max_workers, pool_size, rpc_limit,
        "on" if token else "off", settings.model, VERSION,
    )
    if not token:
        logger.warning(
            "未配置 MINI_AGENT_GRPC_TOKEN，本服务不做鉴权 —— "
            "只因为绑的是回环地址 %s 才允许这样跑。", host,
        )

    stop = threading.Event()

    def _on_signal(signum, _frame) -> None:
        # 信号处理器里只置位，真正的关闭动作留给主线程 —— 处理器跑在中断
        # 上下文里，在里面做重活（等线程、关连接）容易踩到重入。
        logger.info("收到 %s，开始优雅关闭", signal.Signals(signum).name)
        stop.set()

    # 只有主线程能装信号处理器；serve() 本来就该在主线程里跑。
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    stop.wait()

    # 顺序要紧：先叫停在途任务，再 stop(grace)。反过来的话，那些任务在整个
    # grace 期间还在跑，等于白等一场再被硬砍。
    servicer.shutdown()
    server.stop(_GRACE_PERIOD).wait()
    logger.info("gRPC server 已关闭")


if __name__ == "__main__":
    serve()
