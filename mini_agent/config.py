"""集中配置：读取 .env，暴露一个全局 settings 对象。

[M0] DeepSeek-only。DeepSeek 的 API 与 OpenAI 兼容，所以我们用 openai SDK
+ base_url 即可，不需要 anthropic / 多 provider 配置。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# DeepSeek 的 OpenAI 兼容端点
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# 本文件在 mini_agent/ 下：parent 是包目录，parent.parent 才是项目根。
# 用 __file__ 推导而不是 Path.cwd()，是因为包已 editable 安装，在任意目录
# 都能 `python -m mini_agent`——用 cwd 的话库和日志会跟着启动目录到处跑。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# import 时加载项目根目录的 .env（不存在则静默跳过）。
# ★ 显式给路径，不用无参 load_dotenv()：无参版靠 find_dotenv() 从调用栈里
#   "调用者所在文件"的目录往上逐级找，交互式/打包环境下又改成从 cwd 找 ——
#   找到哪个 .env 取决于怎么启动，是隐式行为。钉死在 PROJECT_ROOT 和上面
#   "不用 cwd"是同一个理由。
# ★ override 保持默认 False：shell/容器/CI 注入的真实环境变量优先于 .env。
load_dotenv(PROJECT_ROOT / ".env")

# agent 的全部运行时状态（state.db / logs / 将来的 MEMORY.md、skills）都挂在这里。
# 放项目内而不是 ~/.mini_agent：每个 checkout 一份干净的状态，删了重来即可。
# （对照 Hermes：它放 ~/.hermes，因为它是跨项目共享的全局 CLI 工具。）
DEFAULT_HOME = PROJECT_ROOT / ".mini_agent"

# 文件工具（read_file / write_file / list_dir）的沙箱根目录。
#
# ★ 默认值绝不能是 os.getcwd()。file_tools 的沙箱边界（resolve + is_relative_to）
#   本身是对的，但边界圈住的是**根目录**——根设成 cwd，而项目通常就是从仓库根
#   启动的，于是 .env 恰好落在沙箱内，模型一句 read_file(".env") 就能把 API key
#   读出来，还会跟着 final_response 回显给用户。这正是 file_tools 模块开头声称
#   要防的那件事。
#
# 所以给它一个**专用的空目录**：默认 <home>/workspace。它和 state.db 是兄弟而不是
# 祖先，模型也读不到库文件。想让模型在别处干活，显式设 MINI_AGENT_WORKSPACE。
DEFAULT_WORKSPACE_NAME = "workspace"

# 默认工具集。web_fetch 另受 ALLOW_WEB 门控（没开就不会暴露给模型）。
#
# ★ 放在这里而不是某个 surface 里：CLI 和 gRPC server 是两个平级入口，谁持有它
#   另一个就得 import 对方。尤其不能留在 __main__.py —— `python -m mini_agent`
#   会让那个文件同时以 `__main__` 和 `mini_agent.__main__` 两个身份存在，import
#   它等于把整个 CLI 再执行一遍。两边各抄一份则更糟：改了一处，另一个 surface
#   的模型权限静默不同步。
DEFAULT_TOOLSET = {"file", "web", "math", "delegate"}


@dataclass(frozen=True)
class Settings:
    # ★ repr=False 的两个字段都是密钥。
    #
    # dataclass 默认生成的 __repr__ 会把每个字段原样打出来，于是一句
    # logger.debug("settings=%s", settings) 就能把真 API key 写进日志系统 ——
    # 而日志通常是收集、长期保存、很多人能看的。异常处理器打印帧局部变量时同理。
    #
    # 对照 Go 那侧的做法：密钥字段一律 yaml:"-"，启动日志只打
    # "带没带凭证"这个布尔值，绝不打密钥、也不打它的长度或指纹。
    # 这里是同一条规矩在 Python 上的落地。
    #
    # 注意它只挡 repr，不挡 asdict()/序列化 —— 真要往外发之前还是得自己想清楚。
    deepseek_api_key: str = field(repr=False)
    base_url: str = DEEPSEEK_BASE_URL
    # 默认 deepseek-flash（官方定价页现行名，DeepSeek-V4.1-Flash）。旧别名
    # deepseek-v4-flash 已被官方列为退役别名：仍可调用、由 deepseek-flash 承接，
    # 所以通过 MINI_AGENT_MODEL 指定旧名的部署不会坏。
    # ★ 换模型名不影响已存的 usage 锚点：request_fingerprint 只哈希
    #   {system, tools, view_state}，不含模型名，历史锚点照常有效。
    model: str = "deepseek-flash"
    max_turns: int = 25                 # IterationBudget 默认上限（主 agent）
    request_timeout: float = 120.0      # 单次 LLM 调用超时（秒）；SDK 默认 600s 太长
    home: Path = DEFAULT_HOME           # 运行时状态根目录，见上

    # 文件工具的沙箱根，见 DEFAULT_WORKSPACE_NAME。真正取值走 workspace_root()。
    workspace: Path = DEFAULT_HOME / DEFAULT_WORKSPACE_NAME

    # ---- M3 上下文压缩 ----
    # 运营预算窗口：单次请求愿意携带的上下文上限（token），必须 ≤ 模型硬上限
    # （DeepSeek 官方 1M）。
    # ★ 它不是"能塞多少"的物理上限，而是成本/质量取舍。128000 是刻意的默认值：
    #   按 50% 触发，就是每次请求带约 6 万 token 才压缩；若改成 1M，就是带约 50 万
    #   token 才压，单次调用的成本、延迟都高，而且上下文太长模型效果本身会变差。
    #   调小只会压得更勤（每次压多花一次总结调用），调大则压得更晚。
    context_window: int = 128_000
    # 用量达到 context_window × 该比例就触发压缩。0.5 的含义是"留一半余量"：
    # 压缩本身要花一次 LLM 调用，模型也可能一次吐出很长的回答。
    compress_trigger_ratio: float = 0.5
    # 是否启用自动压缩（两个入口共用，见 context.compressor.build_compression）。
    # 默认开启：窗口远小于真实的 1M 上限，开着不会把窗口估大；关掉只是退回 M3 之前
    # 的行为（上下文无限增长，直到上游 400）。MINI_AGENT_COMPRESSION=0 可关闭。
    compression_enabled: bool = True
    # 单次工具输出的 token 上限，超了由运行时截断（见 Agent.max_tool_output_tokens）。
    # 默认 context_window // 10：压缩的尾部预算是窗口的 15% 量级，取 10% 才能保证
    # "最新一轮的单个工具输出"放得进尾部 —— 否则压缩永远压不动它，重试照样 400。
    # ★ 默认是 None、在 __post_init__ 里按 context_window 推出来，而不是写死 12800：
    #   直接构造 Settings(context_window=50_000) 的代码（测试、将来别的入口）若拿到
    #   写死的 12800，上限就比窗口的 10% 大一倍多，"放得进尾部"的保证悄悄失效。
    tool_output_max_tokens: Optional[int] = None

    # ★ 一轮内**所有** tool_call 输出的合计上限（见 Agent.max_tool_output_round_tokens）。
    #   单次上限管的是"一个工具返回多少"，这个管的是"一轮返回多少"。
    #   为什么需要它：模型一轮并行要 10 个文件时，每个都在单次上限内，合计却能顶满
    #   整个窗口 —— 而"最新一轮永远不压缩"是硬规则（模型还没读过的工具结果不能被
    #   总结掉），压缩救不了它，400 兜底也压不动，只能靠这个总闸先兜住。
    # 默认 context_window // 4：一轮的输出合计不超过窗口的 1/4，"最新一轮留在尾部"
    #   这条前提下尾部就始终装得下预算窗口。
    #   同样在 __post_init__ 里按窗口推导，不写死。
    #   ★ 推导时还要**不小于单次上限**：否则一轮的总额度比一个工具的额度还小，
    #   单次上限就形同虚设（哪怕只调一个工具也会被总闸截短）—— 那是"配了单次上限
    #   却没生效"的静默坑。窗口很小、而单次上限被显式调大时（例：window=8000、
    #   cap=2500）就会撞上。
    tool_output_round_max_tokens: Optional[int] = None

    # read_file 一次返回一页的 token 上限（见 file_tools.read_file）。
    # ★ 刻意**不**跟着 tool_output_max_tokens 走：两者管的是不同的层 ——
    #   运行时上限管"任何工具的返回"，分页上限管"一次 read_file 返回多少"。
    #   若两者绑定，运行时上限一调小，read_file 就先分页、运行时永远不再截断，
    #   "运行时截断"那条安全网（以及验证它的 e2e 场景）就失去了被测对象。
    # 默认 context_window // 12：比运行时的 // 10 略小，正常配置下页面不会被
    #   运行时二次截断（页面的头+尾被切掉会让模型误以为读完了整页）。
    file_page_max_tokens: Optional[int] = None

    # 每个 session 保留几条压缩检查点（见 MiniSessionDB.prune_compactions）。
    # 检查点是**派生数据**（原始 messages 一条不删，随时可以重新压），不是事实日志，
    # 所以只保留最近的若干条、其余回收掉 —— 不影响任何读结果（读侧只取最新一条）。
    # 下限 1：最新一条永远不删。
    compactions_keep: int = 3

    # ---- M4 子代理委派 ----
    # 子代理自己的 IterationBudget（见 delegate.handle_delegate_task）。
    # ★ 独立于父的 max_turns：委派出去的活通常更窄（"把这个目录扫一遍"），
    #   给它父那么多轮就是给它一张可以无限探索的发票 —— 而它的每一轮探索都
    #   要花钱。10 轮够大多数子任务，又能在跑飞之前停下。
    delegate_max_turns: int = 10
    # 每个任务内整棵会话树能开几个子代理，新任务开始时清零（记在根会话上，见
    # MiniSessionDB.try_consume_spawn / reset_spawn_budget）。
    # ★ 这是**成本闸**，不是功能开关：模型可以反复委派，每委派一个就是一份
    #   独立的 LLM 账单。没有闸的话，"再派一个子代理去查"会变成模型的
    #   省钱手段 —— 不在自己的上下文里探索，而是花钱让别人探索。
    delegate_max_spawn: int = 4

    # ---- gRPC surface（mini_agent/grpcserver）----
    grpc_port: int = 50051              # 要和 Go 那边的 AGENT_ADDR 对上
    # 并发上限 = **同时能跑的任务数**（默认 16）。
    #
    # 一个任务占**两个**线程：gRPC 的 handler 线程（跑生成器、发事件）和它
    # 拉起的 worker 线程（跑 run_conversation）。所以这个数是"同时在跑的任务
    # 数"的上限，不是它的两倍 —— worker 线程不在 gRPC 的线程池里。
    #
    # ★ 它**不是**线程池大小。线程池实际是 grpc_max_workers + REJECT_HEADROOM
    #   （默认 16 + 4 = 20），多的那截是**富余线程**：满载时如果没有富余线程，
    #   第 17 个任务的 handler 根本跑不起来（它还在池队列里排队），于是"检查
    #   并发数并立刻拒绝"这个动作永远没机会执行，请求会一直排到 30 分钟超时。
    #   富余线程还顺带保证满载时 /health 和取消不被饿死（它们和任务共用池子）。
    #   细节见 grpcserver/server.py 的 REJECT_HEADROOM。
    #
    # ★ 它必须是**正数**。0 意味着"一个任务都跑不了"，而那是个**静默**的全拒
    #   状态：Agent 起来了、/health 是好的、日志里全是"并发任务数已达上限"，
    #   没有任何地方说"你的上限配成了 0"。改动前这里用的是 _num_env（不校验
    #   正数），而更早的时候这个值是直接喂给 ThreadPoolExecutor(max_workers=)
    #   的 —— 0 会 ValueError 启动即崩。**失败模式从"崩"退化成"静默全拒"，
    #   后者更坏**：崩至少会说一句话。所以读 env 时用 _positive_int_env 挡掉。
    grpc_max_workers: int = 16

    # 监听地址。默认只听回环——这个 surface 能跑任意任务、读写工作区、烧 LLM
    # 额度，权限比 Go 那边的 /internal 还大，不该因为"默认值方便"就开到全网卡。
    # 要跨机器/跨容器访问，显式设 MINI_AGENT_GRPC_HOST 并同时配好 token。
    grpc_host: str = "127.0.0.1"

    # 服务间共享密钥。客户端放在 metadata 的 x-agent-token 里，
    # 对应 Go 那侧的 config.Agent.Token（AGENT_GRPC_TOKEN）。
    #
    # 空值只在绑回环时才允许（见 grpcserver.serve）：本机开发不必配，
    # 一旦往外绑就必须有。这个取向和 Go 的 AGENT_CALLBACK_SECRET 一致——
    # 密钥缺失时宁可拒绝服务，也不要"能跑但没防护"。
    grpc_token: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        # frozen dataclass 只能用 object.__setattr__ 补派生默认值
        if self.tool_output_max_tokens is None:
            object.__setattr__(
                self, "tool_output_max_tokens", max(1, self.context_window // 10)
            )
        if self.tool_output_round_max_tokens is None:
            object.__setattr__(
                self,
                "tool_output_round_max_tokens",
                # 不小于单次上限：一轮的额度至少装得下一个工具的额度，
                # 否则单次上限会被总闸架空（见字段注释）。
                max(1, self.context_window // 4, self.tool_output_max_tokens),
            )
        if self.file_page_max_tokens is None:
            object.__setattr__(
                self, "file_page_max_tokens", max(1, self.context_window // 12)
            )

    def workspace_path(self) -> Path:
        """沙箱根目录（会建出来）。别直接用它——用模块级的 workspace_root()。"""
        self.workspace.mkdir(parents=True, exist_ok=True)
        return self.workspace

    def db_path(self) -> str:
        """<home>/state.db；目录不存在先建。CLI 和 gRPC server 共用同一个库。"""
        self.home.mkdir(parents=True, exist_ok=True)
        return str(self.home / "state.db")


def _num_env(name: str, default, cast):
    """读数值型环境变量：解析失败时退回默认值并告警，绝不让一个坏值炸掉 import。

    不 import log —— log 模块依赖 config，反过来 import 会成环。config 处在最
    底层，只能用 stderr 直接喊。
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return cast(raw)
    except (ValueError, TypeError):
        print(
            f"[config] 环境变量 {name}={raw!r} 无法解析为 {cast.__name__}，"
            f"退回默认值 {default}",
            file=sys.stderr,
        )
        return default


def _ratio_env(name: str, default: float) -> float:
    """读触发比例：必须是 (0, 1) 开区间，否则退回默认值并告警。

    为什么不能只靠 _num_env：它能解析出任意 float，而 ratio ≤ 0 意味着"每次
    请求前都压"（每轮多一次总结调用，甚至压完还是超），ratio ≥ 1 意味着"永不
    触发"（直到 400）。两个坏值都不会报错，只会悄悄把行为变成另一种。
    所以边界在这里挡掉 —— 和 _num_env 一样，打 stderr，不 import log（会成环）。
    """
    value = _num_env(name, default, float)
    if not (0.0 < value < 1.0):
        print(
            f"[config] 环境变量 {name}={value!r} 不在 (0, 1) 区间内，"
            f"退回默认值 {default}",
            file=sys.stderr,
        )
        return default
    return value


def _positive_int_env(name: str, default: int) -> int:
    """读正整数：解析失败或 ≤ 0 都退回默认值并告警。

    和 _ratio_env 挡的是同一类坏值。context_window ≤ 0 时阈值
    （window × ratio）也 ≤ 0，于是**每次请求前都判定要压缩**：每轮多一次总结
    调用，压完还超、每次都告警，进程不报任何错，只是悄悄变了个行为。
    """
    value = _num_env(name, default, int)
    if value <= 0:
        print(
            f"[config] 环境变量 {name}={value!r} 必须是正整数，"
            f"退回默认值 {default}",
            file=sys.stderr,
        )
        return default
    return value


# 明确表示"关"的取值（大小写不敏感）。其余任何非空值都算"开"，未设置也算"开"。
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _bool_env(name: str, default: bool) -> bool:
    """读开关型环境变量：0/false/no/off → False，其余 → True。

    ★ 只认这四种"关"，不认 "true"/"1" 才开。 运维手误设成 "yes "（带空格）、
      "enabled" 时，预期是"开了"—— 而"预期开、实际关"的后果是上下文无限增长直到
      400，没有任何提示。反过来"预期关、实际开"最多多花一次总结调用，而且用户
      本来就是为了排查兼容性问题才关它，看到压缩日志很容易发现。
      和 _num_env 一样打 stderr，不 import log（会成环）。
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _FALSE_VALUES:
        return False
    if value not in ("", "1", "true", "yes", "on"):
        # 不认识的拼写按"开"处理，但要说出来，免得有人写了 "disable" 以为关掉了
        print(
            f"[config] 环境变量 {name}={raw!r} 不是明确的开关值，按开启处理"
            f"（关闭请用 0/false/no/off）",
            file=sys.stderr,
        )
    return True


def _workspace_from_env(home: Path) -> Path:
    """沙箱根：显式给了就用，没给就挂在 home 下面。绝不退回 cwd。"""
    raw = os.getenv("MINI_AGENT_WORKSPACE")
    if raw:
        return Path(raw).expanduser()
    return home / DEFAULT_WORKSPACE_NAME


def _load_settings() -> Settings:
    home = Path(os.getenv("MINI_AGENT_HOME", DEFAULT_HOME)).expanduser()
    # 先算出 context_window，工具输出上限的默认值要跟着它走
    context_window = _positive_int_env("MINI_AGENT_CONTEXT_WINDOW", 128_000)
    # 单次上限要先算出来：轮次总闸的默认值要跟它取 max（见下面）。
    # max(1, …)：窗口极小（<10）时 //10 为 0，会被当成非法值
    tool_output_max_tokens = _positive_int_env(
        "MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", max(1, context_window // 10)
    )
    # 轮次总闸：默认 window//4，但**不小于单次上限**（否则单次上限被架空）。
    tool_output_round_max_tokens = _positive_int_env(
        "MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS",
        max(1, context_window // 4, tool_output_max_tokens),
    )
    # ★ 显式把总闸配得比单次上限小 —— 这是**合法**的（"这一轮最多产出这么多"），
    #   但单次上限从此永远不可达（有效上限取两者小的）。说出来，别让人以为
    #   那个单次上限还在起作用。
    #   ★ 不钳制：钳制等于擅自改写用户配置。默认值走 max(...) 那条路，
    #     永远不会触发这条告警 —— 只有显式配错才会。
    if tool_output_round_max_tokens < tool_output_max_tokens:
        print(
            f"[config] MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS="
            f"{tool_output_round_max_tokens} 小于单次上限 {tool_output_max_tokens}；"
            f"一轮的总额度会先于单次上限生效，单次上限实际上不可达。",
            file=sys.stderr,
        )
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("MINI_AGENT_BASE_URL", DEEPSEEK_BASE_URL),
        model=os.getenv("MINI_AGENT_MODEL", "deepseek-flash"),  # 迁移说明见 Settings.model
        max_turns=_num_env("MINI_AGENT_MAX_TURNS", 25, int),
        request_timeout=_num_env("MINI_AGENT_REQUEST_TIMEOUT", 120.0, float),
        home=home,
        workspace=_workspace_from_env(home),
        context_window=context_window,
        compress_trigger_ratio=_ratio_env("MINI_AGENT_COMPRESS_TRIGGER_RATIO", 0.5),
        compression_enabled=_bool_env("MINI_AGENT_COMPRESSION", True),
        tool_output_max_tokens=tool_output_max_tokens,
        tool_output_round_max_tokens=tool_output_round_max_tokens,
        file_page_max_tokens=_positive_int_env(
            "MINI_AGENT_FILE_PAGE_MAX_TOKENS", max(1, context_window // 12)
        ),
        compactions_keep=_positive_int_env("MINI_AGENT_COMPACTION_KEEP_CHECKPOINTS", 3),
        delegate_max_turns=_positive_int_env("MINI_AGENT_DELEGATE_MAX_TURNS", 10),
        delegate_max_spawn=max(1, _positive_int_env("MINI_AGENT_DELEGATE_MAX_SPAWN", 4)),
        grpc_port=_num_env("MINI_AGENT_GRPC_PORT", 50051, int),
        # ★ 必须是正数：0 = "一个任务都跑不了"，那是个静默的全拒状态。
        #   详见 Settings.grpc_max_workers 的注释。
        grpc_max_workers=_positive_int_env("MINI_AGENT_GRPC_MAX_WORKERS", 16),
        grpc_host=os.getenv("MINI_AGENT_GRPC_HOST", "127.0.0.1"),
        grpc_token=os.getenv("MINI_AGENT_GRPC_TOKEN", ""),
    )


def workspace_root() -> Path:
    """文件工具的沙箱根：绝对路径，且保证目录存在。

    每次调用都重新读一次 MINI_AGENT_WORKSPACE，而不是只认 import 时算好的
    settings.workspace —— 测试要靠 monkeypatch.setenv 把沙箱钉在 tmp_path 上，
    settings 是 import 期一次性构造的，读它的话 env 改了也没用。

    没设 env 时退回 settings.workspace（<home>/workspace），**不是 cwd**。
    理由见 DEFAULT_WORKSPACE_NAME。
    """
    raw = os.getenv("MINI_AGENT_WORKSPACE")
    root = (Path(raw).expanduser() if raw else settings.workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def compactions_keep() -> int:
    """每个 session 保留几条压缩检查点。

    和 file_page_max_tokens() 同一个理由：每次调用重读环境变量。settings 是
    import 期一次性构造的，读它的话测试 monkeypatch 改 env 也不起作用。
    build_compression 在 surface 启动时调用一次，读的是"进程启动那一刻"的配置。
    """
    raw = os.getenv("MINI_AGENT_COMPACTION_KEEP_CHECKPOINTS")
    if raw is None:
        return settings.compactions_keep
    return _positive_int_env("MINI_AGENT_COMPACTION_KEEP_CHECKPOINTS", settings.compactions_keep)


def _tool_output_max_tokens() -> int:
    """运行时单次工具输出的 token 上限（每次重读环境变量）。

    和 file_page_max_tokens() 同一个理由：settings 是 import 期一次性构造的，
    测试 monkeypatch 改 env 之后读它就不生效了。这里是分页上限的天花板，
    必须能和分页上限一样被测试调到。
    """
    raw = os.getenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS")
    if raw is None:
        return settings.tool_output_max_tokens
    return _positive_int_env(
        "MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", settings.tool_output_max_tokens
    )


def file_page_max_tokens() -> int:
    """read_file 一页的 token 上限。

    和 workspace_root() 同一个理由：**每次调用重读环境变量**。settings 是 import
    期一次性构造的，读它的话测试 monkeypatch 改 env 也不起作用；而分页上限正是
    测试最想调的那个旋钮（要构造"一个文件有多页"的场景）。

    没设 env 时用 settings.file_page_max_tokens（默认 context_window // 12）。
    坏值走 _positive_int_env：退回默认 + stderr 告警，不 import log（会成环）。

    ★ 一页永远不超过运行时的单次工具输出上限。 这是真机跑出来的教训：
      一页若比单次上限大，运行时会在 read_file 说"这就是全部"（has_more=false）
      **之后**把这一页截短 —— 模型于是收到一个自相矛盾的信号："没有下一页了，
      可内容明显被截了"。它只能去猜 offset、翻并不存在的页（真机上就是这么烧光
      调用预算的）。把一页压在单次上限之内，运行时就不会再动它，分页协议才是
      自洽的：模型看到的每一页都是完整的，翻页提示永远可信。

    注意这**不**是把两个旋钮绑死：分页上限仍是独立配置（页该多大由它决定），
    这里只是加一道"不得超过单次上限"的天花板。默认配置下（页 = 窗口//12、
      单次 = 窗口//10）本来就满足，天花板不生效。
    """
    raw = os.getenv("MINI_AGENT_FILE_PAGE_MAX_TOKENS")
    if raw is None:
        value = settings.file_page_max_tokens
    else:
        value = _positive_int_env(
            "MINI_AGENT_FILE_PAGE_MAX_TOKENS", settings.file_page_max_tokens
        )
    cap = _tool_output_max_tokens()
    return min(value, cap) if cap else value


def delegate_max_turns() -> int:
    """子代理自己的 IterationBudget。

    和 file_page_max_tokens() 同一个理由：**每次调用重读环境变量**。子代理的
    轮数上限正是测试最想调的那个旋钮（要构造"子代理跑不完"的场景）。
    没设 env 时用 settings.delegate_max_turns。
    """
    raw = os.getenv("MINI_AGENT_DELEGATE_MAX_TURNS")
    if raw is None:
        return settings.delegate_max_turns
    return _positive_int_env("MINI_AGENT_DELEGATE_MAX_TURNS", settings.delegate_max_turns)


def delegate_max_spawn() -> int:
    """一棵会话树总共能开几个子代理。

    同上，每次重读 env。**下限是 1**：配成 0 等于彻底关掉委派 —— 那样的话
    模型看得见 delegate_task 却永远调不成，比看不见更糟（它会反复重试）。
    想关掉委派，把 toolset 里的 "delegate" 去掉就行。
    """
    raw = os.getenv("MINI_AGENT_DELEGATE_MAX_SPAWN")
    if raw is None:
        return settings.delegate_max_spawn
    value = _positive_int_env(
        "MINI_AGENT_DELEGATE_MAX_SPAWN", settings.delegate_max_spawn
    )
    return max(1, value)


settings = _load_settings()
