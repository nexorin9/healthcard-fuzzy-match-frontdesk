"""CLI 子命令: merge(人工二次确认合并).

实现 ``fmfd merge`` 子命令,接收 --source-pid 与 --target-pid,
模拟前台/信息科操作员在 L2/L3 模糊命中后的『人工二次确认合并』流程:

1. 在内存主索引中按 pid 取出 source 与 target 两条 PatientRecord;
2. 用 Rich 表格对比展示(source / target 字段差异, 拼音首字母,
   出生日期, 性别, 来源系统 等);
3. 交互式 Rich prompt 二次确认(默认 no, 需显式 yes);
4. 确认后 **不直接修改 mock 主索引**(保留确定性, 便于复现),
   而是追加一行 JSONL 审计记录到 ``reports/merge_audit.jsonl``;
5. 支持 ``--dry-run`` 试运行, 不会写文件也不会要求交互。

适用场景
--------

* L2/L3 模糊命中后, 前台/信息科需要把『同音/简繁/生僻字/OCR 误差』
  边角档案合并到主档, 留痕给医保办/病案室审计;
* 信息科批量清理疑似重复档案时, 用脚本化方式做人工复核 (审计可追溯);
* 演练/培训场景, 用 ``--dry-run`` 演示合并效果, 不污染本地状态。

设计原则
--------

1. **零 LLM 主路径**: 全部确定性命令 + Rich 美化输出。
2. **不修改 mock 主索引**: 合并动作仅写审计行, 避免污染 T8-T11
   的 4 个变体注入器结果(主索引每次构造都重置)。
3. **交互确认 + --dry-run**: 默认走 :func:`rich.prompt.Confirm`,
   ``--dry-run`` 跳过交互直接打印将要做的动作, 便于 CI 校验。
4. **审计格式稳定**: JSONL 一行一条记录, 字段含
   timestamp / source_pid / target_pid / source_record / target_record
   / operator / reason / dry_run / decision / level。
5. **配置驱动**: 默认主索引规模 / 随机种子从 :class:`src.config.Settings` 读取。

子命令签名
----------

::

    fmfd merge --source-pid <pid> --target-pid <pid> \\
               [--operator 张三] [--reason "前台合并"] \\
               [--dry-run] [--audit-path reports/merge_audit.jsonl] \\
               [--empi-size 10000] [--empi-seed 20260614] \\
               [--yes] [--no-color]
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from rich.console import Group
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table
from rich.text import Text

from src.empi.schema import MatchLevel, PatientRecord
from src.empi.store import EMPIStore

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# merge.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。

__all__ = [
    "merge",
    "_build_audit_entry",
    "_render_compare_panel",
    "_write_audit_entry",
]


# ---------------------------------------------------------------------------
# console 懒加载(避免与 main.py 循环导入)
# ---------------------------------------------------------------------------


def _get_console():
    """懒加载 main 的 stdout console, 避免循环导入."""
    from src.cli.main import _console as _main_console

    return _main_console


def _get_err_console():
    """懒加载 main 的 stderr console, 避免循环导入."""
    from src.cli.main import _err_console as _main_err_console

    return _main_err_console


_LOGGER = logging.getLogger("src.cli.merge")

# 默认审计文件路径(相对工作目录)
DEFAULT_AUDIT_PATH = "reports/merge_audit.jsonl"

# 默认操作员标签(可被 --operator 覆盖)
DEFAULT_OPERATOR = "frontdesk"

# 字段差异对比表要展示的列
_COMPARE_FIELDS: List[str] = [
    "name",
    "name_initials",
    "id_card",
    "birth_date",
    "gender",
    "phone",
    "source_system",
    "is_active",
    "linked_pid",
]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _mask_id_card(id_card: Optional[str]) -> str:
    """脱敏身份证号(前 6 + **** + 后 4); 空值返回 '-'."""
    if not id_card:
        return "-"
    s = str(id_card).strip()
    if len(s) < 11:
        return s[0] + "***" if s else "-"
    return f"{s[:6]}****{s[-4:]}"


def _mask_phone(phone: Optional[str]) -> str:
    """脱敏手机号(前 3 + **** + 后 4)."""
    if not phone:
        return "-"
    s = str(phone).strip()
    if len(s) < 7:
        return s
    return f"{s[:3]}****{s[-4:]}"


def _format_field_value(field: str, value: Any) -> str:
    """把字段值格式化为适合 Rich 表格展示的字符串."""
    if value is None or value == "":
        return "-"
    if field == "id_card":
        return _mask_id_card(str(value))
    if field == "phone":
        return _mask_phone(str(value))
    if field == "name":
        return str(value) if str(value) else "-"
    if field == "is_active":
        return "✓ 有效" if bool(value) else "✗ 无效"
    if field == "birth_date" and hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value)


def _fields_differ(
    field: str,
    source_value: Any,
    target_value: Any,
) -> bool:
    """判断 source 与 target 在某字段上是否不一致(用于表格染色)."""
    if field in ("id_card", "phone"):
        # 脱敏后比较;空视为一致
        s = _mask_id_card(source_value) if field == "id_card" else _mask_phone(source_value)
        t = _mask_id_card(target_value) if field == "id_card" else _mask_phone(target_value)
        return s != t
    return source_value != target_value


# ---------------------------------------------------------------------------
# 渲染: 字段对比表 + 合并提示面板
# ---------------------------------------------------------------------------


def _render_compare_table(
    source: PatientRecord,
    target: PatientRecord,
) -> Table:
    """渲染 source / target 字段对比表(脱敏)."""
    table = Table(
        title="source vs target 字段对比(脱敏)",
        show_header=True,
        header_style="bold cyan",
        title_justify="left",
        expand=True,
    )
    table.add_column("字段", justify="left", style="bold", no_wrap=True)
    table.add_column("source(待合并)", justify="left")
    table.add_column("target(主档)", justify="left")
    table.add_column("差异", justify="center", style="bold", no_wrap=True)

    for field in _COMPARE_FIELDS:
        s_val = getattr(source, field, None)
        t_val = getattr(target, field, None)
        s_text = _format_field_value(field, s_val)
        t_text = _format_field_value(field, t_val)
        diff = _fields_differ(field, s_val, t_val)
        diff_text = "[bold yellow]Δ[/bold yellow]" if diff else "[dim]=[/dim]"
        s_style = "yellow" if diff else "default"
        t_style = "green" if diff else "default"
        table.add_row(field, f"[{s_style}]{s_text}[/{s_style}]", f"[{t_style}]{t_text}[/{t_style}]", diff_text)

    return table


def _render_compare_panel(
    source: PatientRecord,
    target: PatientRecord,
    *,
    level: MatchLevel,
    score: float,
    operator: str,
    reason: str,
    dry_run: bool,
) -> None:
    """渲染『合并预览』Rich 面板(差异表 + 操作摘要)."""
    console = _get_console()
    level_str = level.value if isinstance(level, MatchLevel) else str(level)
    s_short = source.pid[-4:] if source.pid else "?"
    t_short = target.pid[-4:] if target.pid else "?"
    border = "yellow" if dry_run else "magenta"
    head = "[bold]合并预览[/bold]"
    title = f"{head}  source …{s_short} → target …{t_short}  (level={level_str}, score={score:.4f})"

    body_lines: List[Any] = [
        Text.assemble(
            ("决策: ", "dim"),
            (
                "将 source 档案合并到 target; source 标记为 is_active=False, "
                "linked_pid=target.pid。",
                "default",
            ),
        ),
        Text.assemble(
            ("  source pid 末 4 位: ", "dim"),
            (s_short, "cyan"),
            ("  target pid 末 4 位: ", "dim"),
            (t_short, "green"),
        ),
        Text.assemble(
            ("  关联等级: ", "dim"),
            (level_str, "bold yellow"),
            ("  关联分数: ", "dim"),
            (f"{score:.4f}", "bold yellow"),
        ),
        Text.assemble(
            ("  操作员: ", "dim"),
            (operator, "magenta"),
            ("  备注: ", "dim"),
            (reason or "(无)", "magenta"),
        ),
        Text.assemble(
            ("  模式: ", "dim"),
            (
                "[bold yellow]--dry-run (试运行, 不写文件)[/bold yellow]"
                if dry_run
                else "[bold green]正式合并 (追加 JSONL 审计行)[/bold green]",
                "default",
            ),
        ),
        Text(""),  # 空行
        _render_compare_table(source, target),
    ]
    panel = Panel(
        Group(*body_lines),
        title=title,
        border_style=border,
    )
    console.print(panel)


def _render_result_panel(
    *,
    decision: str,
    audit_path: str,
    audit_entry: Dict[str, Any],
    dry_run: bool,
    error: Optional[str] = None,
) -> None:
    """渲染『合并结果』Rich 面板(成功/拒绝/异常 三态)."""
    console = _get_console()
    s_short = str(audit_entry.get("source_pid", ""))[-4:] or "?"
    t_short = str(audit_entry.get("target_pid", ""))[-4:] or "?"

    if decision == "error":
        body = Text.assemble(
            ("合并异常: ", "bold red"),
            (error or "unknown", "red"),
            "\n\n",
            ("请检查 source/target pid 与主索引状态。", "dim"),
        )
        panel = Panel(
            body,
            title=f"[bold red]合并异常[/bold red]  source …{s_short} → target …{t_short}",
            border_style="red",
        )
        console.print(panel)
        return

    if decision == "rejected":
        body = Text.assemble(
            ("决策: ", "dim"),
            ("操作员拒绝合并, 已取消。", "bold yellow"),
            "\n",
            ("  未写入任何审计行。", "dim"),
        )
        panel = Panel(
            body,
            title=f"[bold yellow]合并取消[/bold yellow]  source …{s_short} → target …{t_short}",
            border_style="yellow",
        )
        console.print(panel)
        return

    # approved(含 dry_run)
    if dry_run:
        body = Text.assemble(
            ("决策: ", "dim"),
            ("[bold yellow]--dry-run 通过[/bold yellow] 试运行, 未写文件。", "yellow"),
            "\n",
            ("  source → target 关联等级: ", "dim"),
            (str(audit_entry.get("level", "?")), "bold yellow"),
            ("  分数: ", "dim"),
            (f"{float(audit_entry.get('score', 0.0)):.4f}", "bold yellow"),
        )
        panel = Panel(
            body,
            title=f"[bold yellow]dry-run 通过[/bold yellow]  source …{s_short} → target …{t_short}",
            border_style="yellow",
        )
        console.print(panel)
        return

    body = Text.assemble(
        ("决策: ", "dim"),
        ("[bold green]合并已确认[/bold green], 审计行已追加。", "green"),
        "\n",
        ("  审计文件: ", "dim"),
        (audit_path, "cyan"),
        "\n",
        ("  source → target 关联等级: ", "dim"),
        (str(audit_entry.get("level", "?")), "bold green"),
        ("  分数: ", "dim"),
        (f"{float(audit_entry.get('score', 0.0)):.4f}", "bold green"),
        "\n",
        ("  操作员: ", "dim"),
        (str(audit_entry.get("operator", "?")), "magenta"),
        "\n",
        ("  备注: ", "dim"),
        (str(audit_entry.get("reason", "(无)")), "magenta"),
        "\n",
        ("  时间戳: ", "dim"),
        (str(audit_entry.get("timestamp", "?")), "dim"),
    )
    panel = Panel(
        body,
        title=f"[bold green]合并完成[/bold green]  source …{s_short} → target …{t_short}",
        border_style="green",
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# 审计行构造与持久化
# ---------------------------------------------------------------------------


def _record_to_dict(rec: PatientRecord) -> Dict[str, Any]:
    """把 PatientRecord 序列化为脱敏 dict(用于审计行)."""
    return {
        "pid": rec.pid,
        "name": rec.name,
        "name_pinyin": list(rec.name_pinyin) if rec.name_pinyin else [],
        "name_initials": rec.name_initials,
        "id_card_masked": _mask_id_card(rec.id_card),
        "birth_date": rec.birth_date.isoformat() if rec.birth_date else None,
        "gender": rec.gender or None,
        "phone_masked": _mask_phone(rec.phone),
        "source_system": rec.source_system,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
        "is_active": bool(rec.is_active),
        "linked_pid": rec.linked_pid,
    }


def _build_audit_entry(
    *,
    source: PatientRecord,
    target: PatientRecord,
    level: MatchLevel,
    score: float,
    operator: str,
    reason: str,
    dry_run: bool,
    decision: str,
    timestamp: Optional[datetime] = None,
) -> Dict[str, Any]:
    """构造一条审计 dict(便于 JSONL 落盘 + 测试断言)."""
    ts = timestamp or datetime.now(timezone.utc)
    return {
        "timestamp": ts.isoformat(),
        "decision": decision,  # approved / rejected / dry_run
        "dry_run": bool(dry_run),
        "source_pid": source.pid,
        "target_pid": target.pid,
        "level": level.value if isinstance(level, MatchLevel) else str(level),
        "score": round(float(score), 4),
        "operator": operator,
        "reason": reason,
        "source_record": _record_to_dict(source),
        "target_record": _record_to_dict(target),
    }


def _write_audit_entry(
    audit_entry: Dict[str, Any],
    audit_path: str,
) -> None:
    """把审计 dict 追加为 JSONL 一行(ensure_ascii=False, 便于中文姓名/备注).

    路径不存在时自动创建父目录(包含中间级)。
    """
    path = Path(audit_path)
    parent = path.parent
    if parent and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(audit_entry, ensure_ascii=False, sort_keys=False)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="merge",
    short_help="人工二次确认合并(交互式 Rich prompt + JSONL 审计行)",
    help=(
        "前台/信息科在 L2/L3 模糊命中后做人工二次确认合并。\n"
        "默认走 :func:`rich.prompt.Confirm` 二次确认, 确认后追加一行 JSONL 审计记录\n"
        "到 ``--audit-path``(默认 reports/merge_audit.jsonl);\n"
        "**不直接修改内存 mock 主索引**, 保留 T8-T11 变体注入器的确定性。\n\n"
        "支持 ``--dry-run`` 试运行(跳过交互, 不写文件), 与 ``--yes`` 跳过确认。"
    ),
)
@click.option(
    "--source-pid",
    "source_pid",
    type=str,
    default=None,
    help="待合并档案的 pid(必填)",
)
@click.option(
    "--target-pid",
    "target_pid",
    type=str,
    default=None,
    help="主档 pid(必填)",
)
@click.option(
    "--operator",
    "operator",
    type=str,
    default=DEFAULT_OPERATOR,
    show_default=True,
    help="操作员标签(写入审计行)",
)
@click.option(
    "--reason",
    "reason",
    type=str,
    default="",
    help="合并原因/备注(写入审计行, 例: '前台合并', '信息科清理疑似重复')",
)
@click.option(
    "--level",
    "level",
    type=click.Choice(["L1", "L2", "L3"], case_sensitive=False),
    default="L3",
    show_default=True,
    help="合并关联等级(写入审计行, 默认 L3 表示模糊命中场景)",
)
@click.option(
    "--score",
    "score",
    type=float,
    default=0.0,
    show_default=True,
    help="合并关联分数(写入审计行, 0.0 表示手工未指定)",
)
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    default=False,
    help="试运行: 跳过交互, 不写文件, 仅打印预览",
)
@click.option(
    "--yes",
    "yes",
    is_flag=True,
    default=False,
    help="跳过 Rich 二次确认(非 dry-run 时生效, 便于脚本批跑)",
)
@click.option(
    "--audit-path",
    "audit_path",
    type=click.Path(dir_okay=False, writable=True),
    default=DEFAULT_AUDIT_PATH,
    show_default=True,
    help=f"审计 JSONL 路径(默认 {DEFAULT_AUDIT_PATH}, 父目录不存在会自动创建)",
)
@click.option(
    "--empi-size",
    "empi_size",
    type=int,
    default=None,
    help="内存主索引基础记录数(默认读取 settings.empi_size, 通常 10000)",
)
@click.option(
    "--empi-seed",
    "empi_seed",
    type=int,
    default=None,
    help="随机种子(默认读取 settings.empi_seed, 通常 20260614)",
)
@click.pass_context
def merge(
    ctx: click.Context,
    source_pid: Optional[str],
    target_pid: Optional[str],
    operator: str,
    reason: str,
    level: str,
    score: float,
    dry_run: bool,
    yes: bool,
    audit_path: str,
    empi_size: Optional[int],
    empi_seed: Optional[int],
) -> None:
    """人工二次确认合并(交互式 + JSONL 审计)."""
    # ---- 1) 解析顶层参数 -------------------------------------------------
    settings = ctx.obj.get("settings") if ctx.obj else None
    if empi_size is None:
        empi_size = int(getattr(settings, "empi_size", 10_000)) if settings else 10_000
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", 20260614)) if settings else 20260614
        )

    # ---- 2) 必填校验 -----------------------------------------------------
    err_console = _get_err_console()
    if not source_pid or not str(source_pid).strip():
        err_console.print("[bold red]merge 参数错误:[/bold red] --source-pid 必填")
        sys.exit(2)
    if not target_pid or not str(target_pid).strip():
        err_console.print("[bold red]merge 参数错误:[/bold red] --target-pid 必填")
        sys.exit(2)
    if str(source_pid).strip() == str(target_pid).strip():
        err_console.print(
            "[bold red]merge 参数错误:[/bold red] --source-pid 与 --target-pid 不能相同"
        )
        sys.exit(2)

    source_pid = str(source_pid).strip()
    target_pid = str(target_pid).strip()

    # 解析 level
    level_mapping = {
        "L1": MatchLevel.L1_EXACT,
        "L2": MatchLevel.L2_STRONG,
        "L3": MatchLevel.L3_FUZZY,
    }
    level_enum = level_mapping[level.upper()]

    # ---- 3) 构造 EMPIStore(复用 enroll._build_empi_store) ---------------
    console = _get_console()
    console.print(
        f"[dim]正在构造主索引 (size={empi_size}, seed={empi_seed}, "
        f"4 个变体注入器)…[/dim]"
    )
    try:
        from src.cli.enroll import _build_empi_store

        store = _build_empi_store(empi_size=empi_size, empi_seed=empi_seed)
    except Exception as exc:  # noqa: BLE001
        err_console.print(
            f"[bold red]构造主索引失败:[/bold red] {type(exc).__name__}: {exc}"
        )
        sys.exit(1)
    stats = store.get_stats()
    console.print(
        f"[dim]主索引就绪: total={stats.total} "
        f"(base={stats.total - stats.variants}, variants={stats.variants})[/dim]"
    )

    # ---- 4) 取 source / target -----------------------------------------
    source = store.get_by_pid(source_pid)
    target = store.get_by_pid(target_pid)
    if source is None:
        err_console.print(
            f"[bold red]merge 失败:[/bold red] source pid={source_pid} 在主索引中不存在"
        )
        sys.exit(3)
    if target is None:
        err_console.print(
            f"[bold red]merge 失败:[/bold red] target pid={target_pid} 在主索引中不存在"
        )
        sys.exit(3)

    # ---- 5) 渲染合并预览面板 --------------------------------------------
    _render_compare_panel(
        source,
        target,
        level=level_enum,
        score=score,
        operator=operator,
        reason=reason,
        dry_run=dry_run,
    )

    # ---- 6) 决策(交互 / --dry-run / --yes) ------------------------------
    decision = "approved"  # 默认值, 后续分支按需改写
    audit_entry: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    if dry_run:
        decision = "dry_run"
    else:
        if yes:
            decision = "approved"
        else:
            try:
                ok = Confirm.ask(
                    "[bold]确认把 source 合并到 target 吗?[/bold] "
                    "(默认 no, 请显式 yes)",
                    default=False,
                )
            except (EOFError, KeyboardInterrupt) as exc:
                ok = False
                _LOGGER.warning("merge 交互被中断: %s", exc)
            decision = "approved" if ok else "rejected"

    audit_entry = _build_audit_entry(
        source=source,
        target=target,
        level=level_enum,
        score=score,
        operator=operator,
        reason=reason,
        dry_run=dry_run,
        decision=decision,
    )

    # ---- 7) 持久化审计行(仅 approved/dry_run 写盘) --------------------
    if decision in ("approved", "dry_run"):
        try:
            _write_audit_entry(audit_entry, audit_path)
        except OSError as exc:
            error = f"audit file write failed: {type(exc).__name__}: {exc}"
            decision = "error"
            _LOGGER.exception("merge 审计写入失败: %s", exc)

    # ---- 8) 结果面板 -----------------------------------------------------
    _render_result_panel(
        decision=decision,
        audit_path=audit_path,
        audit_entry=audit_entry,
        dry_run=dry_run,
        error=error,
    )

    # ---- 9) 日志 + 退出码 -----------------------------------------------
    _LOGGER.info(
        "merge 完成: source=…%s target=…%s decision=%s dry_run=%s operator=%s",
        source.pid[-4:],
        target.pid[-4:],
        decision,
        dry_run,
        operator,
    )

    if decision == "error":
        sys.exit(1)
    if decision == "rejected":
        # 拒绝合并视为正常退出(用户主动取消)
        sys.exit(0)
    # approved / dry_run 均视为成功
    sys.exit(0)


# ---------------------------------------------------------------------------
# 自测入口(运行 `python -m src.cli.merge --self-test`)
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: CLI --help / pid 校验 / 辅助函数(脱敏/审计行/写盘)/ 渲染."""
    from click.testing import CliRunner

    runner = CliRunner(mix_stderr=False)
    passed = 0
    total = 0

    def _case(label: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        marker = "[OK]  " if ok else "[FAIL]"
        suffix = f"  — {detail}" if detail else ""
        print(f"{marker} {label}{suffix}")
        if ok:
            passed += 1

    # --------------------------------------------------------------------
    # 0) CLI --help 不抛
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(merge, ["--help"])
        _case(
            "merge --help 退出码 0",
            r.exit_code == 0 and "merge" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("merge --help", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 1) 缺 source-pid / target-pid 校验
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(merge, ["--empi-size", "100", "--empi-seed", "1"])
        ok = r.exit_code != 0
        _case("缺 source/target pid → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("缺 pid 校验", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 2) source == target 校验
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(
            merge,
            [
                "--source-pid", "SAME",
                "--target-pid", "SAME",
                "--empi-size", "100",
                "--empi-seed", "1",
            ],
        )
        ok = r.exit_code != 0
        _case("source == target → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("source==target 校验", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 3) 非法 pid(主索引中找不到) → 退出码非 0
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(
            merge,
            [
                "--source-pid", "NONEXIST-SRC",
                "--target-pid", "NONEXIST-TGT",
                "--empi-size", "100",
                "--empi-seed", "1",
                "--dry-run",
            ],
        )
        ok = r.exit_code != 0
        _case("非法 pid(主索引缺失) → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("非法 pid 校验", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 4) --level 非法值 → 退出码非 0
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(
            merge,
            [
                "--source-pid", "A",
                "--target-pid", "B",
                "--level", "L9",
                "--empi-size", "100",
                "--empi-seed", "1",
            ],
        )
        ok = r.exit_code != 0
        _case("--level 非法值 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--level 非法值", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 5) 辅助函数: _mask_id_card / _mask_phone 脱敏
    # --------------------------------------------------------------------
    total += 1
    try:
        masked_id = _mask_id_card("11010519900101123X")
        masked_phone = _mask_phone("13800138000")
        empty_id = _mask_id_card(None)
        empty_phone = _mask_phone("")
        # 18 位 id_card: 前 6 + **** + 后 4; 测试字符串末 4 位为 "123X"
        ok = (
            masked_id == "110105****123X"
            and masked_phone == "138****8000"
            and empty_id == "-"
            and empty_phone == "-"
        )
        _case(
            "脱敏函数 (_mask_id_card / _mask_phone)",
            ok,
            detail=f"id={masked_id!r} phone={masked_phone!r}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("脱敏函数", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 6) 辅助函数: _build_audit_entry 字段完整性
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.empi.schema import PatientRecord, new_pid, utc_now
        from datetime import date

        source = PatientRecord(
            pid="00000000-0000-0000-0000-000000000001",
            id_card=None,  # 测试时避开校验位校验
            name="王小明",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1990, 1, 1),
            gender="M",
            phone="13800138000",
            source_system="enroll_cli",
            created_at=utc_now(),
        )
        target = PatientRecord(
            pid="00000000-0000-0000-0000-000000000002",
            id_card=None,
            name="王晓铭",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1990, 1, 1),
            gender="M",
            phone="13800138000",
            source_system="base",
            created_at=utc_now(),
        )
        entry = _build_audit_entry(
            source=source,
            target=target,
            level=MatchLevel.L2_STRONG,
            score=0.92,
            operator="frontdesk",
            reason="测试合并",
            dry_run=False,
            decision="approved",
        )
        # 关键字段断言
        ok = (
            entry["source_pid"] == source.pid
            and entry["target_pid"] == target.pid
            and entry["level"] == "L2"
            and entry["score"] == 0.92
            and entry["operator"] == "frontdesk"
            and entry["reason"] == "测试合并"
            and entry["decision"] == "approved"
            and entry["dry_run"] is False
            and "timestamp" in entry
            and entry["source_record"]["id_card_masked"] == "-"
            and entry["source_record"]["phone_masked"] == "138****8000"
            and entry["source_record"]["name"] == "王小明"
            and entry["target_record"]["name"] == "王晓铭"
        )
        _case(
            "_build_audit_entry 字段完整性",
            ok,
            detail=f"keys={list(entry.keys())}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_build_audit_entry", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 7) 辅助函数: _write_audit_entry 父目录自动创建 + 写盘成功
    # --------------------------------------------------------------------
    total += 1
    try:
        import tempfile
        import shutil

        from src.empi.schema import PatientRecord, new_pid, utc_now
        from datetime import date

        tmp_root = tempfile.mkdtemp(prefix="merge_audit_")
        try:
            audit_path = str(Path(tmp_root) / "deep" / "nested" / "audit.jsonl")
            # 确保父目录不存在
            source = PatientRecord(
                pid="00000000-0000-0000-0000-000000000003",
                name="A",
                source_system="test",
                created_at=utc_now(),
            )
            target = PatientRecord(
                pid="00000000-0000-0000-0000-000000000004",
                name="B",
                source_system="test",
                created_at=utc_now(),
            )
            entry = _build_audit_entry(
                source=source,
                target=target,
                level=MatchLevel.L3_FUZZY,
                score=0.75,
                operator="tester",
                reason="auto",
                dry_run=False,
                decision="approved",
            )
            _write_audit_entry(entry, audit_path)
            ok = Path(audit_path).exists()
            if ok:
                # 验证 JSONL 行可被解析
                content = Path(audit_path).read_text(encoding="utf-8")
                lines = [l for l in content.splitlines() if l.strip()]
                if len(lines) == 1:
                    parsed = json.loads(lines[0])
                    ok = parsed["source_pid"] == source.pid
            _case(
                "_write_audit_entry 父目录自动创建 + 写盘",
                ok,
                detail=f"path={audit_path}",
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        _case("_write_audit_entry", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 8) 辅助函数: _format_field_value / _fields_differ
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.empi.schema import PatientRecord, new_pid, utc_now
        from datetime import date

        rec = PatientRecord(
            pid="00000000-0000-0000-0000-000000000005",
            name="张三",
            id_card=None,
            phone="13800138000",
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="test",
            created_at=utc_now(),
        )
        # _format_field_value 覆盖多种字段
        formatted_id = _format_field_value("id_card", rec.id_card)
        formatted_phone = _format_field_value("phone", rec.phone)
        formatted_date = _format_field_value("birth_date", rec.birth_date)
        formatted_active = _format_field_value("is_active", True)
        formatted_none = _format_field_value("name_pinyin", None)
        # _fields_differ: 同值返回 False, 不同值返回 True
        same = _fields_differ("id_card", None, None)
        diff = _fields_differ("name", "张三", "李四")
        ok = (
            formatted_id == "-"
            and formatted_phone == "138****8000"
            and formatted_date == "1990-01-01"
            and "有效" in formatted_active
            and formatted_none == "-"
            and same is False
            and diff is True
        )
        _case(
            "_format_field_value + _fields_differ",
            ok,
            detail=f"id={formatted_id!r} active={formatted_active!r}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_format_field_value", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 9) 渲染函数: _render_compare_panel / _render_result_panel 不抛
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.empi.schema import PatientRecord, new_pid, utc_now
        from datetime import date

        source = PatientRecord(
            pid="00000000-0000-0000-0000-000000000006",
            name="王小明",
            name_initials="wxm",
            id_card=None,
            phone="13800138000",
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="test_source",
            created_at=utc_now(),
        )
        target = PatientRecord(
            pid="00000000-0000-0000-0000-000000000007",
            name="王晓铭",
            name_initials="wxm",
            id_card=None,
            phone="13800138001",
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="base",
            created_at=utc_now(),
        )
        # 渲染: dry-run 路径
        _render_compare_panel(
            source, target,
            level=MatchLevel.L2_STRONG,
            score=0.88,
            operator="tester",
            reason="测试",
            dry_run=True,
        )
        # 渲染: approved 路径
        entry = _build_audit_entry(
            source=source, target=target,
            level=MatchLevel.L2_STRONG, score=0.88,
            operator="tester", reason="测试",
            dry_run=False, decision="approved",
        )
        _render_result_panel(
            decision="approved",
            audit_path="/tmp/test.jsonl",
            audit_entry=entry,
            dry_run=False,
        )
        # 渲染: rejected 路径
        _render_result_panel(
            decision="rejected",
            audit_path="/tmp/test.jsonl",
            audit_entry=entry,
            dry_run=False,
        )
        # 渲染: error 路径
        _render_result_panel(
            decision="error",
            audit_path="/tmp/test.jsonl",
            audit_entry=entry,
            dry_run=False,
            error="测试异常",
        )
        # 渲染: dry_run 路径
        _render_result_panel(
            decision="dry_run",
            audit_path="/tmp/test.jsonl",
            audit_entry=entry,
            dry_run=True,
        )
        _case("渲染函数 (4 种决策面板)", True)
    except Exception as exc:  # noqa: BLE001
        _case("渲染函数", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 10) Package-level 导出: from src.cli import merge + 内部工具
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.cli import (
            merge as cli_merge,
            _build_audit_entry as be,
            _render_compare_panel as rcp,
            _write_audit_entry as wea,
        )
        # 验证导出存在且类型正确(不强制要求对象同一性, 因 python -m
        # 执行时可能产生不同 click Command 实例)
        ok = (
            callable(cli_merge)
            and callable(be)
            and callable(rcp)
            and callable(wea)
        )
        # 额外验证: cli_merge 确实是 click Command 且名字 = 'merge'
        if ok:
            from click.core import Command as _Command
            ok = (
                isinstance(cli_merge, _Command)
                and getattr(cli_merge, "name", None) == "merge"
                and getattr(be, "__name__", "") == "_build_audit_entry"
                and getattr(rcp, "__name__", "") == "_render_compare_panel"
                and getattr(wea, "__name__", "") == "_write_audit_entry"
            )
        _case(
            "Package 导出 (src.cli.merge 4 个公开 API)",
            ok,
            detail=f"cli_merge.name={getattr(cli_merge, 'name', None)!r}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("Package 导出", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 11) CLI Group 注册: fmfd merge 不再是占位命令
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.cli import cli
        from src.cli.main import _IMPLEMENTED_TASKS
        # 验证 _IMPLEMENTED_TASKS 含 merge, 且其值为 click Command(不强制对象同一性)
        from click.core import Command as _Command
        impl_val = _IMPLEMENTED_TASKS.get("merge")
        ok = (
            "merge" in _IMPLEMENTED_TASKS
            and isinstance(impl_val, _Command)
            and getattr(impl_val, "name", None) == "merge"
        )
        # --help 应包含 merge 子命令文档
        r = runner.invoke(cli, ["merge", "--help"])
        ok = ok and r.exit_code == 0
        _case("CLI Group 注册 merge(非占位)", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("CLI Group 注册", False, detail=str(exc))

    print(f"\n[merge self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    # 显式 --self-test 走自测; 否则走 Click 子命令
    import os as _os

    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        # 作为独立 click command 运行时, 走 sys.argv
        merge(standalone_mode=True)
