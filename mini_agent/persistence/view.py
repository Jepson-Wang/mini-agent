"""上下文视图的**渲染**:把检查点 summary 渲染进一段消息列表。

★ 为什么这份代码在 persistence 包里。 渲染规则(前缀、分隔符、合并还是单插一条)
  过去写在 context/compressor.py 里,可持久化层要复用它就只能反过来 import
  context 层 —— 而项目的依赖方向是 context → persistence,反着来会成环。
  把这份"纯渲染"下沉到 persistence 内部(context/compressor 只做 re-export),
  两个层都只依赖 persistence,方向不变,而且**只有一份实现**。
  两份实现迟早渲染出不同字节,而前缀字节一变,DeepSeek 的上下文缓存就全丢 ——
  压缩省下的 token 又被延迟和价格赔回去。

★ 本模块只 import mini_agent.schema 和标准库。 它不认识 sqlite、不认识检查点表,
  也不认识 context 层:输入是"一段消息 + 它们的 seq + 一份 summary 原文",
  输出是"渲染后的视图"(消息列表 + 同步的 seq 列表)。
"""
from __future__ import annotations

from mini_agent.schema import Message


# 渲染 summary 时加的固定前缀。固定 = 压缩之后的请求前缀**逐字节可复现**,
# DeepSeek 的上下文缓存(cache hit 要求前缀完全相同)才有机会命中;同一检查点
# 渲染两次得到不同字节,每次请求都是缓存未命中,压缩省下的 token 又被延迟
# 和价格赔回去。方括号大写标记同时提醒模型"这不是用户的原话"。
SUMMARY_PREFIX = "[CONTEXT COMPACTION] 以下是此前对话的摘要，之后是原始对话的延续。\n\n"

# 合并进原有 user 消息时的分隔符:让模型一眼看出"摘要 | 用户原话"两段。
_SUMMARY_SEPARATOR = "\n\n---\n\n"


def apply_summary(
    messages: list[Message],
    seqs: list[int | None],
    summary: str | None,
) -> tuple[list[Message], list[int | None]]:
    """把检查点 summary 渲染进消息视图(D4:summary 一律以 role="user" 出现)。

    规则:
      - summary 为 None(没有生效的检查点)→ 原样返回内容的**副本**。
      - 第一条保留消息是 assistant(压缩边界正好在一轮工具调用中途)→ 在它前面
        插一条独立的 user summary。
      - 第一条保留消息是 user → 把 summary 拼到这条 user 的内容前面,用
        "\\n\\n---\\n\\n" 隔开,**不另起一条**。

    为什么要合并:请求里 system 之后的第一条必须是 user,而且**不能出现连续两条
    user**(DeepSeek 对连续同 role 的容忍度没有保证,而且两条 user 在语义上就是
    "两个不同的发言者",模型容易只回应后一条、把摘要当成可有可无的前言)。
    合并之后"摘要 + 用户原话"仍是**一条** user 消息、一次发言。

    ★ 只生成内存视图,不改入参。 入参里的 Message 可能还被别处引用(比如去算
      fingerprint 或做别的视图),就地改 content 会让"库里是什么"和"内存里是什么"
      悄悄分叉。model_copy 出一份新对象,原来的对象一个字段都不动。
    ★ 渲染确定性:只用字符串拼接,不读时间、不读随机数、不依赖 dict 顺序;
      同一 (messages, summary) 必然产出同样的字节。
    ★ seqs 与 messages 同步变更:合成/合并出来的那条 seq 为 None —— 它不是库里的
      原始行。把合并后的消息记成原来那条 user 的 seq 会让下游以为"库里就是这段
      带摘要的内容",于是边界、幂等、落库判断全错。
    """
    if summary is None:
        # 返回新列表:调用方可以随意往里 append,不会影响这里收到的列表。
        return list(messages), list(seqs)
    if len(messages) != len(seqs):
        raise ValueError(
            f"apply_summary: messages({len(messages)}) 与 seqs({len(seqs)}) 长度不一致"
        )

    summary_text = SUMMARY_PREFIX + summary
    if messages and messages[0].role == "user":
        head = messages[0]
        merged = head.model_copy(
            update={"content": summary_text + _SUMMARY_SEPARATOR + (head.content or "")}
        )
        return [merged, *messages[1:]], [None, *seqs[1:]]

    # 空列表或第一条是 assistant:独立插入。空列表时也插 —— 一段"只有摘要"的
    # 上下文虽然没什么可答的,但它至少形状合法(第一条是 user)。
    return [Message(role="user", content=summary_text), *messages], [None, *seqs]
