"""M4：子代理委派（delegate_task）。

★ 为什么它是**状态工具**、不走 registry。 普通工具的 handler 只拿到
  (name, args)，是纯函数；委派要读父会话的 depth、要在同一个库里建子会话、
  要拿父的 toolset 求交集 —— 这些都是 agent 的内部状态，registry 给不了。
  所以它在 **loop 里被拦截**（见 agent.Agent._execute_tool_calls）。
  但它的 **schema 必须出现在给模型的 tools 列表里**（见 agent.Agent._tool_defs），
  否则模型根本不知道能调它 —— 可见性和执行路径因此是分开的。

★ 三个硬约束（都来自 Hermes 的真实做法，缺一个就失去意义）：
  1. **隔离**：子代理是全新对话（零父历史）、独立 session、独立 budget。
     父的上下文里只有"委派调用"和"最终 summary"，**看不到**子的中间推理和
     工具调用 —— 子的一切落在**子 session** 的库里。这是委派最大的价值：
     父的上下文不会被子代理的探索过程撑爆。
  2. **最小权限**：子 toolset ⊆ 父 toolset。模型点名要的工具集，父没有的
     一律丢掉（并把丢掉的告诉模型，免得它以为工具可用）。
  3. **禁递归**：子代理身上没有 delegate_task，深度到顶直接拒绝。
     两道闸：toolset 交集里剔掉 "delegate"，再加深度检查 —— 前者防"模型
     看得见"，后者防"模型硬调"。只有一道的话，绕过去就无限递归。

★ 委派是**同步阻塞**的：父在这次 tool 调用里等子跑完。Hermes 也是这样
  （batch 并行是它的可选项，本 MVP 不做）。
"""

import json
from typing import Any, Optional

from mini_agent.log import get_logger

logger = get_logger(__name__)

# 委派能力所在的 toolset。父的 toolset 里没有它 → 不向模型暴露 delegate_task，
# 模型硬调也会被拒绝（见 handle_delegate_task 的"未启用"分支）。
DELEGATE_TOOLSET = "delegate"

DELEGATE_TASK_NAME = "delegate_task"

# ★ 子代理身上**永远**剥掉的 toolset。这里放的是 toolset 名（不是工具名）——
#   registry 是按 toolset 过滤的，剔掉 toolset 就等于剔掉它下面所有工具。
#   "delegate" 剔掉 → 子代理看不见 delegate_task → 禁递归的第一道闸。
BLOCKED_FOR_CHILD = frozenset({DELEGATE_TOOLSET})

# 递归深度上限。0 = root，1 = 父的直接子代理。父的 depth >= 这个值就拒绝再往下派。
# 等价 Hermes 的 MAX_DEPTH = 1（parent(0) -> child(1)，孙子默认拒绝）。
MAX_DEPTH = 1

# 模型可以传的参数。多了/少了都报错，不静默忽略 —— 静默忽略会让模型以为
# 参数生效了（比如它以为 context 传下去了）。
_ALLOWED_ARGS = ("goal", "context", "toolsets")

# 子代理的系统提示：它是个"临时工"，专注一件事，不该跟父抢方向盘。
CHILD_SYSTEM_PROMPT = (
    "You are a focused subagent working on a specific delegated task. "
    "Complete it using the tools available to you, then report back concisely. "
    "Your final message is returned to the parent agent as the task summary."
)

# 子代理收到的任务说明。四段式总结要求来自 Hermes（原文照搬的形状）：
# 让父拿到的 summary 结构固定，父不用猜子干了啥。
CHILD_TASK_TEMPLATE = (
    "YOUR TASK:\n{goal}\n\n"
    "{context_block}"
    "Complete this task using the tools available to you. "
    "When finished, provide a clear, concise summary of:\n"
    "- What you did\n"
    "- What you found or accomplished\n"
    "- Any files you created or modified\n"
    "- Any issues encountered\n\n"
    "Be thorough but concise -- your response is returned to the parent agent."
)

# 给模型看的工具定义（OpenAI / DeepSeek 的形状）。
#
# ★ 与 registry 里的工具定义形状必须一致（{"type":"function","function":{...}}），
#   否则 DeepSeek 会拒这一整个 tools 数组 —— 那会让整个 agent 不可用，
#   而不是因为"多了个委派工具"。这里手写一份而不是复用 registry 的
#   _to_openai_tool_schema：那个函数吃的是 ToolEntry，而这个工具**不在注册表里**。
DELEGATE_TASK_SCHEMA = {
    "type": "function",
    "function": {
        "name": DELEGATE_TASK_NAME,
        "description": (
            "把一个**独立的子任务**委派给一个全新的子代理跑完，再把它的总结拿回来。"
            "适合：需要大量探索/试错、但中间过程你并不关心的活（比如翻遍一个目录、"
            "逐个文件找线索）。\n"
            "子代理与你的对话**完全隔离**：它看不到你的历史，你也看不到它的中间"
            "推理和工具调用 —— 你只会拿到它最后的总结。所以凡是它最后必须告诉你的"
            "事实，都要写进 goal，或者由你提供 context。\n"
            "子代理能用的工具集**不会超过你**（它只能拿到你的工具集的一个子集），"
            "并且**不能再委派**。委派是同步的：调用返回时子代理已经跑完。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": (
                        "交给子代理的任务描述，要具体到它能独立完成。"
                        "子代理看不到你的上下文，所以路径、参数、约束都要写清楚。"
                    ),
                },
                "context": {
                    "type": "string",
                    "description": (
                        "可选：子代理需要的额外信息（背景、已知约束、期望的输出格式）。"
                        "**不会**自动带上你的对话历史 —— 要传什么就写在这里。"
                    ),
                },
                "toolsets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "可选：子代理可以用的工具集（如 file / web / math）。"
                        "只能从**你自己有**的工具集里选 —— 越权的会被丢掉。"
                        "不给就用你的全部工具集。"
                    ),
                },
            },
            "required": ["goal"],
        },
    },
}


def _err(message: str, **extra: Any) -> str:
    """工具的错误契约：{"error": ...}，绝不抛、绝不返回裸字符串。"""
    payload = {"error": message}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _parse_args(args: Any) -> tuple[Optional[dict], Optional[str]]:
    """校验模型给的参数。返回 (参数, 错误信息)，二者必有一个是 None。"""
    if not isinstance(args, dict):
        return None, "delegate_task 的参数必须是一个对象"
    unknown = sorted(set(args) - set(_ALLOWED_ARGS))
    if unknown:
        return None, f"delegate_task 不认识这些参数: {unknown}（可用: {list(_ALLOWED_ARGS)}）"
    goal = args.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        return None, "goal 必须是非空字符串"
    context = args.get("context")
    if context is None:
        context = ""
    if not isinstance(context, str):
        return None, "context 必须是字符串"
    toolsets = args.get("toolsets")
    if toolsets is None:
        parsed_toolsets: Optional[list[str]] = None
    elif isinstance(toolsets, str):
        # 模型偶尔把单元素数组写成裸字符串。接受它，但别当成两个工具集。
        parsed_toolsets = [toolsets]
    elif isinstance(toolsets, list) and all(isinstance(t, str) for t in toolsets):
        parsed_toolsets = list(toolsets)
    else:
        return None, "toolsets 必须是字符串数组"
    return {"goal": goal, "context": context, "toolsets": parsed_toolsets}, None


def handle_delegate_task(
    parent,
    *,
    parent_session_id: str,
    args: Any,
    cancel_check=None,
) -> str:
    """跑一次委派，返回给模型的 JSON 字符串（**永不抛异常**）。

    parent 是父 agent 实例；parent_session_id 是父当前在跑的会话（深度、
    谱系都从库里读 —— agent 实例是无状态的，实例上记不住"我是第几层"）。

    cancel_check 从父透传给子：父被取消时子必须一起停，否则用户按了取消，
    子代理还在烧 token。
    """
    # 局部 import：agent.py 在模块层 import 本模块，本模块再在模块层 import
    # agent 就是循环依赖。函数体里 import 只在调用时发生，那时 agent 已加载完。
    from mini_agent.agent import Agent, TaskCancelled
    from mini_agent.config import delegate_max_spawn, delegate_max_turns

    parsed, parse_error = _parse_args(args)
    if parse_error:
        return _err(parse_error)

    # 委派能力本身有没有开？模型看不见的就不该能调。
    parent_toolset = set(parent.toolset or ())
    if DELEGATE_TOOLSET not in parent_toolset:
        return _err("本 agent 未启用委派能力（toolset 里没有 'delegate'）")

    db = parent.db
    # session_lineage 返回 (parent_session_id, depth, spawn_budget_used)
    _parent_id, parent_depth, _used = db.session_lineage(parent_session_id)

    # ---- 闸 1：递归深度 ----
    if parent_depth >= MAX_DEPTH:
        return _err(
            f"已达到最大委派深度 {MAX_DEPTH}：子代理不能再往下派。"
            "请直接自己做这件事，或把结论写进下一次委派。",
            depth=parent_depth,
            max_depth=MAX_DEPTH,
        )

    # ---- 闸 2：toolset 父子交集 ----
    explicit = set(parsed["toolsets"]) if parsed["toolsets"] else set()
    requested = explicit if explicit else set(parent_toolset)
    child_toolset = (requested & parent_toolset) - BLOCKED_FOR_CHILD
    # 报回去的只有**模型点名要、却被丢掉**的那些：父没有的 + 明令禁用的。
    # 模型没点名时（requested = 父的全集），"delegate" 被剥掉是设计如此，
    # 不是"模型要的东西没到手"，报出来反而是噪音。
    unavailable = sorted((explicit - parent_toolset) | (explicit & BLOCKED_FOR_CHILD))

    # ---- 闸 3：全树 spawn 预算（按任务计） ----
    root_sid = db.root_session_id(parent_session_id)
    spawn_limit = delegate_max_spawn()
    if not db.try_consume_spawn(root_sid, spawn_limit):
        return _err(
            f"本次任务的委派名额已用尽（上限 {spawn_limit}）。"
            "请在当前上下文里自己把这件事做完。",
            spawn_limit=spawn_limit,
        )

    # ---- 建子会话（谱系链）+ 子 agent ----
    child_sid = db.create_session(parent_session_id=parent_session_id, depth=parent_depth + 1)
    child = Agent(
        db=db,
        toolset=child_toolset or None,
        system_prompt=CHILD_SYSTEM_PROMPT,
        max_turns=delegate_max_turns(),
        # 压缩与工具输出上限**继承父的**：子代理跑在同一个库里、同一套运行时
        # 配置下，用另一套会让"父看到的预算"和"子实际花的预算"对不上。
        compressor=parent.compressor,
        policy=parent.policy,
        max_tool_output_tokens=parent.max_tool_output_tokens,
        max_tool_output_round_tokens=parent.max_tool_output_round_tokens,
    )

    ctx_block = f"CONTEXT:\n{parsed['context']}\n\n" if parsed["context"] else ""
    user_message = CHILD_TASK_TEMPLATE.format(
        goal=parsed["goal"], context_block=ctx_block
    )

    logger.info(
        "委派：parent=%s depth=%d child=%s toolsets=%s 不可用=%s",
        parent_session_id, parent_depth, child_sid,
        sorted(child_toolset), unavailable,
    )

    try:
        result = child.run_conversation(
            child_sid, user_message, cancel_check=cancel_check
        )
    except TaskCancelled:
        # 取消要**原样上抛**：它不是"委派失败"，是整个任务被叫停了。
        # 吞掉它的话，父会以为子代理正常跑完了（或者失败了），然后继续往下走 ——
        # 而用户已经按了取消。子会话保持 running，和父一样的语义。
        raise
    except Exception as e:
        logger.exception("子代理 %s 执行失败 parent=%s", child_sid, parent_session_id)
        return _err(
            f"子代理执行失败: {type(e).__name__}: {e}",
            child_session_id=child_sid,
        )

    try:
        db.end_session(child_sid)
    except Exception:
        logger.exception("子会话 %s 收尾失败（结果已拿到，不影响父）", child_sid)

    summary = result.get("final_response") or ""
    payload = {
        "status": "completed" if result.get("completed") else "incomplete",
        "summary": summary,
        "child_session_id": child_sid,
        "used_turns": result.get("used_turns"),
        "child_toolsets": sorted(child_toolset),
    }
    if unavailable:
        payload["unavailable_toolsets"] = unavailable
    return json.dumps(payload, ensure_ascii=False)
