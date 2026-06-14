"""CLI 入口(Click + Rich).

设计原则
--------
1. **统一入口**: 所有子命令统一挂到 :data:`cli`, 通过
   ``python -m src.cli.main <subcmd>`` 或 ``fmfd <subcmd>`` 触发。
2. **统一配置**: 进入主入口时主动加载 :func:`src.config.get_settings`
   单例, 子命令内部统一读取, 避免散落硬编码。
3. **统一日志**: 使用 :class:`rich.logging.RichHandler` 接管标准 logging,
   关键事件(子命令进入、参数摘要、耗时)在终端以彩色面板呈现。
4. **零 LLM 主路径**: 所有 CLI 子命令均为确定性命令 + Rich 美化输出。

子命令清单
----------
* ``enroll``  建档 + 匹配提示            (T20 ✅ 已实装)
* ``lookup``  读卡/输入 + 匹配           (T21 ✅ 已实装)
* ``merge``   人工二次确认合并           (T22 ✅ 已实装)
* ``audit``   主索引健康度审计           (T23 ✅ 已实装)
* ``demo``    场景演示 + Rich 彩色提示    (T24 ✅ 已实装)
* ``report``  端到端报告生成             (T27 ✅ 已实装)
"""

from __future__ import annotations

import logging
import sys
from typing import Dict, Optional

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel

from src import __version__
from src.config import get_settings

# 已实装的子命令: 在子命令挂载阶段真实 import
from src.cli.enroll import enroll as _enroll_cmd  # noqa: E402
from src.cli.lookup import lookup as _lookup_cmd  # noqa: E402
from src.cli.merge import merge as _merge_cmd  # noqa: E402
from src.cli.audit import audit as _audit_cmd  # noqa: E402
from src.cli.demo import demo as _demo_cmd  # noqa: E402
from src.cli.report import report as _report_cmd  # noqa: E402

# ---------------------------------------------------------------------------
# 全局 Rich Console(子命令共享)
# ---------------------------------------------------------------------------

# force_terminal=None 表示自动检测 TTY;windows 下 rich 会自动适配
_console: Console = Console(stderr=False, force_terminal=None, soft_wrap=False)

# stderr 专用 console(用于日志, 不与 stdout 主输出混排)
_err_console: Console = Console(stderr=True, force_terminal=None, soft_wrap=False)


# ---------------------------------------------------------------------------
# Logging 接管
# ---------------------------------------------------------------------------


def _setup_logging(level: str = "INFO") -> None:
    """接管 root logger, 挂上 RichHandler.

    关键设计
    --------
    * 使用 ``RichHandler`` 接管所有 ``logging`` 调用, 与 :data:`_err_console`
      绑定, 日志走 stderr, 主输出(stdout)留给数据/表格。
    * 幂等: 重复调用只调整 level, 不重复挂 handler, 避免重复打印。
    * 屏蔽 :mod:`pypinyin` 等嘈杂模块的 DEBUG 输出。
    """
    root = logging.getLogger()
    level_upper = level.upper()
    numeric_level = getattr(logging, level_upper, None)
    if not isinstance(numeric_level, int):
        raise ValueError(
            f"Invalid log level: {level!r} (expected DEBUG/INFO/WARNING/ERROR/CRITICAL)"
        )

    # 检查是否已经挂过 RichHandler, 若有则只更新 level
    has_rich = any(isinstance(h, RichHandler) for h in root.handlers)
    if not has_rich:
        handler = RichHandler(
            console=_err_console,
            rich_tracebacks=True,
            show_path=False,
            show_time=True,
            show_level=True,
            markup=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)

    root.setLevel(numeric_level)
    # 抑制 pypinyin / opencc 等第三方库的冗余日志
    logging.getLogger("pypinyin").setLevel(max(numeric_level, logging.WARNING))
    logging.getLogger("opencc").setLevel(max(numeric_level, logging.WARNING))


_LOGGER = logging.getLogger("src.cli.main")


# ---------------------------------------------------------------------------
# 子命令注册(全部 T20-T27 已实装, 无占位)
# ---------------------------------------------------------------------------


# 已实装的子命令: name → 真实 click command
_IMPLEMENTED_TASKS = {
    "enroll": _enroll_cmd,
    "lookup": _lookup_cmd,
    "merge": _merge_cmd,
    "audit": _audit_cmd,
    "demo": _demo_cmd,
    "report": _report_cmd,
}

# 占位子命令(全部 T20-T27 已实装, 当前为空)
_PENDING_TASKS: Dict[str, str] = {}


def _make_pending_command(name: str) -> click.Command:
    """构造一个『即将实装』的 click 占位命令.

    当前所有子命令均已实装, 本函数保留以备未来新增子命令占位用。
    """
    # 当前所有子命令均已实装, 若需新增子命令占位, 把它加进
    # :data:`_PENDING_TASKS` 即可, 此函数自动接管。
    _pending = _PENDING_TASKS.get(name, "TBD")

    @click.command(
        name=name,
        help=(
            f"[yellow](占位)[/yellow] {name} 子命令 — 即将在 "
            f"{_pending} 中实现。"
        ),
    )
    @click.pass_context
    def _cmd(ctx: click.Context, **_: object) -> None:
        _console.print(
            Panel(
                f"[bold yellow]{name}[/bold yellow] 子命令尚未实现。\n"
                f"计划在 [cyan]{_pending}[/cyan] 中实装。\n\n"
                f"当前可用的子命令: [green]'enroll lookup merge audit demo report'[/green]\n"
                f"使用 [cyan]python -m src.cli.main --help[/cyan] 查看完整帮助。",
                title=f"[bold]{name}[/bold] — pending",
                border_style="yellow",
            )
        )
        # 退出码 2 表示『命令可用但暂未实装』
        sys.exit(2)

    return _cmd


# ---------------------------------------------------------------------------
# CLI Group
# ---------------------------------------------------------------------------


@click.group(
    name="fmfd",
    help=(
        "健康卡跨院通用『主索引边角化解助手』 — \n"
        "在前台/自助机端把生僻字/同音字/简繁体/间隔符/OCR 误差等『小错位』\n"
        "安静地化解为『系统里可能匹配 X 个相近档案』的提示。\n\n"
        "[dim]零 LLM 主路径, 纯规则 + 离线匹配, 中文实务优先。[/dim]"
    ),
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 100,
    },
)
@click.version_option(
    __version__,
    "-V",
    "--version",
    prog_name="fmfd",
    message="%(prog)s, version %(version)s",
)
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False),
    default=None,
    help="日志级别(覆盖 .env 中的 LOG_LEVEL); 默认 INFO",
)
@click.option(
    "--no-color",
    is_flag=True,
    default=False,
    help="禁用 Rich 彩色输出(便于 CI / 管道捕获)",
)
@click.pass_context
def cli(
    ctx: click.Context,
    log_level: Optional[str],
    no_color: bool,
) -> None:
    """fmfd 统一入口."""
    # 0) 提前声明 global, 这样 _setup_logging 内的 _err_console 引用
    #    不会触发 Python 编译器的『local-before-global』 SyntaxError。
    global _console, _err_console

    # 1) 先确保 ctx.obj 存在, 子命令可通过 ctx.obj['settings'] 读取
    ctx.ensure_object(dict)

    # 2) 加载 settings 单例(已经在 _setup_logging 之前完成,
    #    这样 log_level 选项能覆盖 settings.log_level)
    try:
        settings = get_settings()
    except Exception as exc:  # pragma: no cover - 容错兜底
        _err_console.print(f"[bold red]加载 settings 失败:[/bold red] {exc}")
        settings = None

    # 3) 确定日志级别: CLI 参数 > settings.log_level > INFO
    effective_level = (
        log_level
        or (settings.log_level if settings is not None else "INFO")
        or "INFO"
    )

    # 4) no-color 时降级到无 console(no_color=False 时保持 auto)
    if no_color:
        _console = Console(stderr=False, force_terminal=False, no_color=True, soft_wrap=False)
        _err_console = Console(stderr=True, force_terminal=False, no_color=True, soft_wrap=False)

    _setup_logging(effective_level)

    # 5) 把常用对象塞到 ctx.obj, 子命令统一读取
    ctx.obj["console"] = _console
    ctx.obj["err_console"] = _err_console
    ctx.obj["settings"] = settings
    ctx.obj["log_level"] = effective_level

    _LOGGER.debug(
        "fmfd v%s 进入, log_level=%s, settings_loaded=%s",
        __version__,
        effective_level,
        settings is not None,
    )


# ---------------------------------------------------------------------------
# 注册子命令
# ---------------------------------------------------------------------------

# 当前阶段(全部 T20-T27 已实装, 无占位): 注册全部 6 个子命令,
# 使 `fmfd --help` 与各 `fmfd <subcmd> --help` 均可工作。

# 1) 实装子命令
for _name, _cmd in _IMPLEMENTED_TASKS.items():
    cli.add_command(_cmd)

# 2) 占位子命令(当前为空, 保留扩展点)
for _name in _PENDING_TASKS:
    cli.add_command(_make_pending_command(_name))


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """自测: 验证 cli group 注册、--help、--version 工作正常."""
    from click.testing import CliRunner

    runner = CliRunner(mix_stderr=False)

    # 1) --version
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0, f"--version 退出码 {result.exit_code}: {result.output}"
    assert "fmfd, version" in result.output, f"--version 输出异常: {result.output!r}"
    assert __version__ in result.output, f"--version 未含 __version__: {result.output!r}"

    # 2) --help
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0, f"--help 退出码 {result.exit_code}: {result.output}"
    for name in _IMPLEMENTED_TASKS:
        assert name in result.output, f"--help 未列出子命令 {name}: {result.output!r}"
    for name in _PENDING_TASKS:
        assert name in result.output, f"--help 未列出子命令 {name}: {result.output!r}"
    assert "--log-level" in result.output
    assert "--no-color" in result.output

    # 3) 每个子命令 --help(实装 + 占位)
    for name in list(_IMPLEMENTED_TASKS) + list(_PENDING_TASKS):
        result = runner.invoke(cli, [name, "--help"])
        # 子命令 --help 也应能跑通
        assert result.exit_code == 0, f"{name} --help 退出码 {result.exit_code}: {result.output}"
        assert name in result.output, f"{name} --help 输出异常: {result.output!r}"

    # 4) 占位子命令执行 -> sys.exit(2) (pending 状态)
    for name in _PENDING_TASKS:
        result = runner.invoke(cli, [name])
        assert result.exit_code == 2, f"{name} 执行退出码 {result.exit_code} (期望 2)"
        assert "尚未实现" in result.output or "pending" in result.output, (
            f"{name} 输出未提示 pending: {result.output!r}"
        )

    # 5) --log-level DEBUG 校验生效
    # 6) --no-color 不影响 --help 退出码
    result = runner.invoke(cli, ["--no-color", "--help"])
    assert result.exit_code == 0

    # 7) ctx.obj 内容(通过自定义命令探针)
    @cli.command(name="_probe")
    @click.pass_context
    def _probe(ctx: click.Context) -> None:
        """仅自测用: 验证 ctx.obj 内容."""
        obj = ctx.obj
        assert "console" in obj
        assert "err_console" in obj
        assert "settings" in obj
        assert obj["settings"] is not None
        assert obj["log_level"] in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        _console.print("PROBE_OK")

    result = runner.invoke(cli, ["--log-level", "INFO", "_probe"])
    assert result.exit_code == 0, f"_probe 失败: {result.output}"
    assert "PROBE_OK" in result.output

    # 5b) --log-level DEBUG 走通(用 _probe 验证 ctx.obj.log_level)
    result = runner.invoke(cli, ["--log-level", "DEBUG", "_probe"])
    assert result.exit_code == 0, f"--log-level DEBUG 失败: {result.output}"
    assert "PROBE_OK" in result.output

    # 5c) 非法 log-level (走 _probe 但 log_level 校验失败)
    result = runner.invoke(cli, ["--log-level", "VERBOSE", "_probe"])
    assert result.exit_code != 0, "非法 log-level 应被 click 拦截"
    assert "PROBE_OK" not in result.output

    # 清理临时命令,避免污染后续运行
    # 注意: cli._commands 是 dict, 直接 pop
    cli.commands.pop("_probe", None)

    _LOGGER.info("cli._self_test: 全部通过")


if __name__ == "__main__":
    # 作为模块被 ``python -m src.cli.main`` 调用时, 走标准 click 入口
    # (bin/fmfd 脚本与 ``python -m src.cli.main <subcmd>`` 都通过 cli() 触发)
    #
    # 若环境变量 ``FMFD_SELFTEST=1`` 或显式传 ``--self-test``, 跑自测。
    import os as _os
    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        cli(obj={})
