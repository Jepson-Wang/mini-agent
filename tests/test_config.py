"""配置层的约束。目前只有一条，但它值得单独一个文件：密钥不能进 repr。"""
from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.config import DEFAULT_WORKSPACE_NAME, Settings, workspace_root


# ---------------------------------------------------------------------------
# 密钥不得出现在 repr 里
# ---------------------------------------------------------------------------

def test_repr_hides_secrets():
    """dataclass 默认的 __repr__ 会把每个字段原样打出来。

    也就是说一句 logger.debug("settings=%s", settings) 就能把真 API key 写进
    日志系统 —— 而日志通常是收集走、长期保存、很多人能看的。异常处理器打印
    帧局部变量时同理。

    对照 Go 那侧：密钥字段一律 yaml:"-"，启动日志只打"带没带凭证"这个布尔值。
    这条用例是同一条规矩在 Python 上的护栏。
    """
    s = Settings(deepseek_api_key="sk-REAL-KEY-DO-NOT-LOG",
                 grpc_token="TOKEN-DO-NOT-LOG")
    r = repr(s)

    assert "sk-REAL-KEY-DO-NOT-LOG" not in r
    assert "TOKEN-DO-NOT-LOG" not in r
    # 但非密钥字段还要看得见，否则 repr 就没用了。
    assert "deepseek-flash" in r or "model=" in r


def test_str_hides_secrets_too():
    """dataclass 的 __str__ 默认就是 __repr__，顺手钉住 —— 日志里更常见的是 %s。"""
    s = Settings(deepseek_api_key="sk-REAL-KEY", grpc_token="TOKEN-X")
    assert "sk-REAL-KEY" not in str(s)
    assert "TOKEN-X" not in str(s)


# ---------------------------------------------------------------------------
# 沙箱根目录的默认值（和 test_file_tools 里那两条互补：这里只看 config 本身）
# ---------------------------------------------------------------------------

def test_default_workspace_hangs_off_home(monkeypatch):
    monkeypatch.delenv("MINI_AGENT_WORKSPACE", raising=False)
    s = Settings(deepseek_api_key="x", home=Path("/tmp/whatever"))
    # 构造 Settings 时不读 env，默认值就是挂在 DEFAULT_HOME 下面的那个。
    assert s.workspace.name == DEFAULT_WORKSPACE_NAME


def test_env_overrides_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("MINI_AGENT_WORKSPACE", str(tmp_path / "ws"))
    assert workspace_root() == (tmp_path / "ws").resolve()


# ---------------------------------------------------------------------------
# M3：context_window 必须是正数
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", ["0", "-5"])
def test_non_positive_context_window_falls_back_to_default(monkeypatch, capsys, raw):
    """window ≤ 0 时阈值也 ≤ 0 → 每次请求前都判定要压缩。

    这是和 ratio 越界同一类的坏值：不报错，只悄悄把行为换成"每轮都多一次总结
    调用、压完还超"。所以在读 env 时就挡掉，退回默认值并在 stderr 告警
    （config 不 import log，会成环）。
    """
    from mini_agent.config import _positive_int_env

    monkeypatch.setenv("MINI_AGENT_CONTEXT_WINDOW", raw)
    assert _positive_int_env("MINI_AGENT_CONTEXT_WINDOW", 128_000) == 128_000
    err = capsys.readouterr().err
    assert "MINI_AGENT_CONTEXT_WINDOW" in err and "正整数" in err


def test_positive_context_window_is_used(monkeypatch):
    from mini_agent.config import _positive_int_env

    monkeypatch.setenv("MINI_AGENT_CONTEXT_WINDOW", "64000")
    assert _positive_int_env("MINI_AGENT_CONTEXT_WINDOW", 128_000) == 64_000


def test_default_model_is_deepseek_flash(monkeypatch):
    """未设 MINI_AGENT_MODEL 时默认 deepseek-flash（旧别名 deepseek-v4-flash 已退役）。"""
    from mini_agent.config import _load_settings

    monkeypatch.delenv("MINI_AGENT_MODEL", raising=False)
    assert _load_settings().model == "deepseek-flash"
    assert Settings(deepseek_api_key="x").model == "deepseek-flash"


# ---------------------------------------------------------------------------
# 轮次总闸 < 单次上限：合法但要说出来
# ---------------------------------------------------------------------------

def test_round_cap_below_per_call_cap_warns_on_stderr(monkeypatch, capsys):
    """★ 显式把总闸配得比单次上限小 → stderr 告警。

    这是合法配置（"这一轮最多产出这么多"），只是**单次上限从此永远不可达**
    —— 有效上限取两者小的。不说的话，运维会以为那个单次上限还在起作用。
    """
    from mini_agent.config import _load_settings

    monkeypatch.setenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", "12800")
    monkeypatch.setenv("MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS", "1000")

    s = _load_settings()
    err = capsys.readouterr().err
    assert s.tool_output_round_max_tokens == 1000
    assert "MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS" in err
    assert "不可达" in err


def test_default_config_does_not_warn(monkeypatch, capsys):
    """默认配置下总闸不小于单次上限，不该有任何告警。"""
    from mini_agent.config import _load_settings

    monkeypatch.delenv("MINI_AGENT_TOOL_OUTPUT_MAX_TOKENS", raising=False)
    monkeypatch.delenv("MINI_AGENT_TOOL_OUTPUT_ROUND_MAX_TOKENS", raising=False)

    s = _load_settings()
    err = capsys.readouterr().err
    assert s.tool_output_round_max_tokens >= s.tool_output_max_tokens
    assert "不可达" not in err


# ---------------------------------------------------------------------------
# 并发上限必须是正数
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", ["0", "-5", "abc"])
def test_grpc_max_workers_bad_value_falls_back_to_default(monkeypatch, capsys, raw):
    """MINI_AGENT_GRPC_MAX_WORKERS 配坏了必须退回默认值 16。

    ★ 0 是这里最危险的一个：它是**合法**的整数，能被解析出来，于是
      _TaskSlots(0) → **每个任务都被拒**（RESOURCE_EXHAUSTED）。Agent 起来了、
      /health 是好的、日志里全是"并发任务数已达上限"，却没有任何地方说
      "你的上限配成了 0" —— 一个静默的全拒状态。

      更早的时候这个值是直接喂给 ThreadPoolExecutor(max_workers=) 的，
      0 会 ValueError 启动即崩。**失败模式从"崩"退化成"静默全拒"，后者
      更坏**：崩至少会说一句话。所以读 env 时用 _positive_int_env 挡掉。
    """
    from mini_agent.config import _load_settings

    monkeypatch.setenv("MINI_AGENT_GRPC_MAX_WORKERS", raw)
    s = _load_settings()
    assert s.grpc_max_workers == 16
    err = capsys.readouterr().err
    assert "MINI_AGENT_GRPC_MAX_WORKERS" in err


def test_grpc_max_workers_positive_value_is_used(monkeypatch):
    """正常的正数照常用 —— 挡坏值不能把好值也挡了。"""
    from mini_agent.config import _load_settings

    monkeypatch.setenv("MINI_AGENT_GRPC_MAX_WORKERS", "32")
    assert _load_settings().grpc_max_workers == 32

