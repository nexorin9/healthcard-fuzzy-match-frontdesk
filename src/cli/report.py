"""CLI 子命令: report(端到端报告生成).

实现 ``fmfd report`` 子命令, 面向信息科 / 病案室 / 医保办 / 院领导,
**一行命令** 把主索引体检 + 前台场景演示 + 脱敏台账 三件事打包到
``reports/report_<ts>.md`` + ``reports/ledger_<ts>.csv``, 便于周报
/月报/整改通知直接粘贴。

适用场景
--------

* **信息科周报**: 周一 9 点, 跑一次 ``fmfd report``, 直接拿 Markdown
  粘贴到院办 OA / 医务科周报 / 病案室台账;
* **医保办整改**: DRG 结算前, 把潜在重复清单 + 整改建议段打印给
  信息科 + 临床科室;
* **等级评审 / 飞行检查**: 准备主索引健康度证据材料时, 一次性导出
  完整 Markdown + 脱敏台账 CSV(可附进评审包);
* **培训现场**: 跑一遍报告后, 把 Markdown 转 PDF, 边角化案例段
  投影给学员看。

设计原则
--------

1. **零 LLM 主路径**: 全部确定性 SQL/规则 + Rich 美化输出。
2. **不修改主索引**: 复用 :func:`src.cli.enroll._build_empi_store`
   构造, **不**调用 :meth:`EMPIStore.insert_many` / ``set_active``。
3. **可裁剪步骤**: ``--only-audit`` / ``--only-demo`` / ``--only-ledger``
   单独跑其中 1–2 步, 便于增量更新报告;
4. **可演练**: ``--no-save`` 演练一次, 不污染 ``reports/`` 目录;
5. **脱敏兜底**: Markdown 报告走 :func:`markdown_report.write_markdown`
   内置的 ``_validate_report_no_pii``, CSV 走
   :func:`ledger.write_ledger` 的 ``validate=True``。
6. **可配置输出目录**: ``--out-dir`` 默认 ``reports/``, 便于把报告
   集中落到指定路径(可被 .gitignore 排除)。

子命令签名
----------

::

    fmfd report [--db-path :memory:] [--empi-size 5000] [--empi-seed 20260614] \\
                [--out-dir reports] [--top-n 10] \\
                [--l2-score 0.85] [--l3-score 0.70] [--scan-limit 1000] \\
                [--difficulty easy|medium|hard] [--top-k 3] \\
                [--only-audit | --only-demo | --only-ledger] \\
                [--no-save] [--json-output PATH] [--no-color]
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# report.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。
from src.empi.schema import PatientRecord

__all__ = [
    "report",
    "_run_audit_phase",
    "_run_demo_phase",
    "_run_ledger_phase",
    "_render_summary_panel",
    "_build_report_payload",
    "_ts_for_filename",
    "_resolve_out_paths",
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


_LOGGER = logging.getLogger("src.cli.report")

# ---------------------------------------------------------------------------
# 默认参数
# ---------------------------------------------------------------------------

# 默认报告输出目录(被 .gitignore 排除)
DEFAULT_REPORTS_DIR = "reports"

# 默认 Markdown 文件名前缀
DEFAULT_MD_PREFIX = "report"

# 默认 ledger CSV 文件名前缀
DEFAULT_LEDGER_PREFIX = "ledger"

# 默认主索引规模(report 比 audit 小, 跑得快, demo 跑得动)
DEFAULT_EMPI_SIZE = 5_000

# 默认随机种子
DEFAULT_EMPI_SEED = 20260614

# 复用 audit/demo 默认阈值(避免散落硬编码)
DEFAULT_L2_SCORE = 0.85
DEFAULT_L3_SCORE = 0.70
DEFAULT_DUPS_SCAN_LIMIT = 1_000
DEFAULT_TOP_N = 10
DEFAULT_DEMO_TOP_K = 3


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _ts_for_filename() -> str:
    """生成文件名后缀的时间戳(本地时区, 形如 20260614-231200)."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _now_iso() -> str:
    """UTC ISO8601 时间戳."""
    return datetime.now(timezone.utc).isoformat()


def _resolve_out_paths(
    out_dir: str,
    *,
    md_prefix: str = DEFAULT_MD_PREFIX,
    ledger_prefix: str = DEFAULT_LEDGER_PREFIX,
    timestamp: Optional[str] = None,
) -> Tuple[Path, Path]:
    """根据 --out-dir + 时间戳解析 Markdown 与 ledger 实际写入路径.

    路径形如:
        <out_dir>/<md_prefix>_<YYYYMMDD-HHMMSS>.md
        <out_dir>/<ledger_prefix>_<YYYYMMDD-HHMMSS>.csv

    Args:
        out_dir:    输出目录(由 Click 校验存在/可创建)。
        md_prefix:  Markdown 文件名前缀。
        ledger_prefix:  ledger CSV 文件名前缀。
        timestamp:  可选时间戳覆盖(便于测试)。

    Returns:
        (md_path, ledger_path) 均为 :class:`Path`, 父目录可能尚未创建。
    """
    ts = timestamp or _ts_for_filename()
    md = Path(out_dir) / f"{md_prefix}_{ts}.md"
    ledger = Path(out_dir) / f"{ledger_prefix}_{ts}.csv"
    return md, ledger


def _ensure_out_dir(out_dir: str) -> Path:
    """确保 out_dir 存在(不存在则创建), 返回 Path."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# 阶段 1: audit(健康度指标 + 潜在重复扫描)
# ---------------------------------------------------------------------------


def _run_audit_phase(
    store,
    *,
    l2_score: float = DEFAULT_L2_SCORE,
    l3_score: float = DEFAULT_L3_SCORE,
    scan_limit: int = DEFAULT_DUPS_SCAN_LIMIT,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """跑 audit 阶段, 返回 (metrics, dup_metrics, elapsed_ms).

    复用 :func:`src.cli.audit._compute_health_metrics` 与
    :func:`src.cli.audit._find_potential_duplicates`, **不**写库。

    Args:
        store:        已就绪的 :class:`EMPIStore` 实例。
        l2_score:     L2 阈值。
        l3_score:     L3 阈值。
        scan_limit:   扫描档案上限。

    Returns:
        (metrics, dup_metrics, elapsed_ms) 三元组。
    """
    from src.cli.audit import _compute_health_metrics, _find_potential_duplicates

    started = time.perf_counter()
    metrics = _compute_health_metrics(store)
    dup_metrics = _find_potential_duplicates(
        store,
        l2_score_threshold=l2_score,
        l3_score_threshold=l3_score,
        scan_limit=scan_limit,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return metrics, dup_metrics, elapsed_ms


# ---------------------------------------------------------------------------
# 阶段 2: demo(场景演示 + 汇总统计)
# ---------------------------------------------------------------------------


def _run_demo_phase(
    store,
    *,
    difficulty: Optional[str] = None,
    top_k: int = DEFAULT_DEMO_TOP_K,
) -> Tuple[List[Dict[str, Any]], Any, float]:
    """跑 demo 阶段, 返回 (scenarios, summary, elapsed_ms).

    复用 :func:`src.cli.demo._build_demo_scenarios` 与
    :func:`src.cli.demo._run_demo_scenarios`, **不**渲染 Rich 面板
    (报告场景下避免 stdout 噪声)。

    Args:
        store:      已就绪的 :class:`EMPIStore` 实例。
        difficulty: 难度过滤(可选)。
        top_k:      候选档案展示行数。

    Returns:
        (scenarios, summary, elapsed_ms) 三元组。
    """
    from src.cli.demo import _build_demo_scenarios, _run_demo_scenarios

    started = time.perf_counter()
    scenarios = _build_demo_scenarios(store, difficulty_filter=difficulty)
    summary = _run_demo_scenarios(
        store, scenarios, top_k=top_k, pause=False
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return scenarios, summary, elapsed_ms


# ---------------------------------------------------------------------------
# 阶段 3: ledger(脱敏台账)
# ---------------------------------------------------------------------------


def _run_ledger_phase(
    store,
    out_path: Path,
    *,
    sample_limit: int = 1_000,
) -> Tuple[Path, int]:
    """跑 ledger 阶段, 写脱敏台账 CSV, 返回 (写入路径, 写入条数).

    为避免在演示场景下写入 10 万级主索引, 默认 ``sample_limit=1000`` —
    取前 N 条 is_active=1 的记录脱敏写出; 信息科需要全量时可调大或
    走 ``fmfd audit`` 单独导出。

    Args:
        store:       已就绪的 :class:`EMPIStore` 实例。
        out_path:    CSV 输出路径(父目录自动创建)。
        sample_limit: 取样上限(默认 1000)。

    Returns:
        (写入路径, 写入条数) 二元组。
    """
    from src.report import write_ledger

    records: List[PatientRecord] = store.list_all(
        only_active=True, limit=sample_limit
    )
    written = write_ledger(records, out_path, validate=True)
    return written, len(records)


# ---------------------------------------------------------------------------
# 报告 payload 拼装
# ---------------------------------------------------------------------------


def _build_report_payload(
    metrics: Dict[str, Any],
    dup_metrics: Dict[str, Any],
    summary: Any,
    *,
    empi_size: int,
    empi_seed: int,
    elapsed_ms: float,
    top_n: int = DEFAULT_TOP_N,
) -> Dict[str, Any]:
    """拼装 report 阶段结果 dict(供 render_markdown 与 JSON 输出共用).

    Args:
        metrics:      audit 阶段的健康度指标。
        dup_metrics:  audit 阶段的潜在重复扫描结果。
        summary:      demo 阶段的 :class:`DemoSummary` 实例。
        empi_size:    主索引规模(展示用)。
        empi_seed:    随机种子(展示用)。
        elapsed_ms:   报告生成总耗时(展示用)。
        top_n:        变体档案/重复档案展示行数。

    Returns:
        dict 含:
            * audit_result:  兼容 markdown_report.render_markdown 的形态
            * scenarios_result: 同上
            * empi_size / empi_seed / elapsed_ms: 展示用元数据
    """
    audit_result = {
        "metrics": metrics,
        "duplicates": {
            "scanned": dup_metrics.get("scanned", 0),
            "total_pairs": dup_metrics.get("total_pairs", 0),
            "l2_pairs": dup_metrics.get("l2_pairs", 0),
            "l3_pairs": dup_metrics.get("l3_pairs", 0),
            "pairs": dup_metrics.get("pairs", []),
        },
    }
    scenarios_result = summary.to_dict() if summary is not None else {}
    return {
        "audit_result": audit_result,
        "scenarios_result": scenarios_result,
        "empi_size": empi_size,
        "empi_seed": empi_seed,
        "elapsed_ms": round(elapsed_ms, 3),
        "top_n": top_n,
    }


# ---------------------------------------------------------------------------
# 渲染: 端到端汇总面板
# ---------------------------------------------------------------------------


def _render_summary_panel(
    *,
    audit_result: Dict[str, Any],
    scenarios_result: Dict[str, Any],
    ledger_path: Optional[Path],
    md_path: Optional[Path],
    empi_size: int,
    empi_seed: int,
    elapsed_ms: float,
    no_save: bool,
    only_audit: bool,
    only_demo: bool,
    only_ledger: bool,
) -> None:
    """渲染『端到端报告』Rich 面板.

    Args:
        audit_result:       _build_report_payload['audit_result']
        scenarios_result:   _build_report_payload['scenarios_result']
        ledger_path:        ledger 实际写入路径(None 表示跳过)
        md_path:            Markdown 实际写入路径(None 表示跳过)
        empi_size:          主索引规模
        empi_seed:          随机种子
        elapsed_ms:         报告生成耗时
        no_save:            演练模式(不写盘)
        only_audit:         只跑 audit
        only_demo:          只跑 demo
        only_ledger:        只跑 ledger
    """
    console = _get_console()

    # 步骤执行汇总
    steps_run: List[str] = []
    if only_audit:
        steps_run.append("audit")
    elif only_demo:
        steps_run.append("demo")
    elif only_ledger:
        steps_run.append("ledger")
    else:
        steps_run.extend(["audit", "demo", "ledger"])

    # 健康度摘要
    metrics = audit_result.get("metrics", {}) or {}
    total = int(metrics.get("total", 0))
    variant_ratio = float(metrics.get("variant_ratio", 0.0))
    dup = audit_result.get("duplicates", {}) or {}
    l2_pairs = int(dup.get("l2_pairs", 0))
    l3_pairs = int(dup.get("l3_pairs", 0))

    # demo 摘要
    total_scenarios = int(scenarios_result.get("total", 0))
    correct = int(scenarios_result.get("correct", 0))
    accuracy = float(scenarios_result.get("accuracy", 0.0))
    avg_elapsed_ms = float(scenarios_result.get("avg_elapsed_ms", 0.0))

    head = Text.assemble(
        ("fmfd report — 端到端报告生成 — ", "bold cyan"),
        (f"size={empi_size:,}", "default"),
        (" seed=", "default"),
        (f"{empi_seed}", "default"),
        (" 耗时 ", "default"),
        (f"{elapsed_ms:.1f} ms", "dim"),
    )

    # 写入路径 / 演练提示
    if no_save:
        save_line = Text.assemble(
            ("  持久化: ", "default"),
            ("[bold yellow]--no-save 演练模式, 未写盘[/bold yellow]", "default"),
        )
    else:
        if md_path is not None:
            md_line = f"  Markdown: [bold cyan]{md_path}[/bold cyan]"
        else:
            md_line = "  Markdown: [dim](未生成)[/dim]"
        if ledger_path is not None:
            ledger_line = f"  ledger CSV: [bold cyan]{ledger_path}[/bold cyan]"
        else:
            ledger_line = "  ledger CSV: [dim](未生成)[/dim]"
        save_line = Text(md_line + "\n" + ledger_line)

    steps_table = Table(
        title="执行步骤",
        show_header=True,
        header_style="bold cyan",
        title_justify="left",
        expand=True,
    )
    steps_table.add_column("步骤", justify="left", style="bold")
    steps_table.add_column("状态", justify="center")
    steps_table.add_column("耗时", justify="right", style="dim")
    for s in steps_run:
        steps_table.add_row(s, "[green]✓ 完成[/green]", f"{elapsed_ms:.1f} ms")

    body_lines: List[Any] = [
        head,
        Text(""),
        save_line,
        Text(""),
        steps_table,
        Text(""),
    ]

    # 审计摘要(始终展示, 即便 only_demo 也展示)
    if "audit" in steps_run:
        audit_table = Table(
            title="审计摘要",
            show_header=True,
            header_style="bold cyan",
            title_justify="left",
            expand=True,
        )
        audit_table.add_column("指标", justify="left", style="bold")
        audit_table.add_column("值", justify="right", style="cyan")
        audit_table.add_row("总记录", f"{total:,}")
        audit_table.add_row("变体占比", f"{variant_ratio * 100:.2f}%")
        audit_table.add_row("L2 重复对", f"{l2_pairs:,}")
        audit_table.add_row("L3 重复对", f"{l3_pairs:,}")
        body_lines.append(audit_table)
        body_lines.append(Text(""))

    # demo 摘要
    if "demo" in steps_run:
        demo_table = Table(
            title="演示摘要",
            show_header=True,
            header_style="bold cyan",
            title_justify="left",
            expand=True,
        )
        demo_table.add_column("指标", justify="left", style="bold")
        demo_table.add_column("值", justify="right", style="cyan")
        demo_table.add_row("场景总数", f"{total_scenarios}")
        demo_table.add_row("达到预期", f"{correct}")
        demo_table.add_row("正确率", f"{accuracy * 100:.2f}%")
        demo_table.add_row("平均响应", f"{avg_elapsed_ms:.1f} ms")
        body_lines.append(demo_table)
        body_lines.append(Text(""))

    # ledger 摘要
    if "ledger" in steps_run:
        ledger_table = Table(
            title="脱敏台账",
            show_header=True,
            header_style="bold cyan",
            title_justify="left",
            expand=True,
        )
        ledger_table.add_column("项", justify="left", style="bold")
        ledger_table.add_column("值", justify="left", style="cyan")
        if no_save or ledger_path is None:
            ledger_table.add_row("状态", "[dim]未生成[/dim]")
        else:
            ledger_table.add_row("路径", str(ledger_path))
        body_lines.append(ledger_table)
        body_lines.append(Text(""))

    panel = Panel(
        Group(*body_lines),
        title="[bold cyan]fmfd report — 端到端报告汇总[/bold cyan]",
        border_style="cyan",
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="report",
    short_help="端到端报告生成 (audit + demo + ledger 一行命令)",
    help=(
        "**一行命令** 把主索引体检 + 前台场景演示 + 脱敏台账 三件事\n"
        "打包到 reports/report_<ts>.md + reports/ledger_<ts>.csv。\n\n"
        "可裁剪步骤:\n"
        "  --only-audit    只跑 audit (健康度 + 重复扫描)\n"
        "  --only-demo     只跑 demo (场景演示 + 汇总)\n"
        "  --only-ledger   只跑 ledger (脱敏台账)\n"
        "  --no-save       演练模式 (不写盘)\n\n"
        "**不修改主索引**, 全部读 + 复用 ``fmfd audit`` / ``fmfd demo`` 内部函数。"
    ),
)
@click.option(
    "--db-path",
    "db_path",
    type=str,
    default=None,
    help="SQLite 数据库路径(默认 None = :memory:, 即在内存中构造主索引)",
)
@click.option(
    "--empi-size",
    "empi_size",
    type=int,
    default=None,
    help="内存主索引基础记录数(默认 5000, 与 demo 一致)",
)
@click.option(
    "--empi-seed",
    "empi_seed",
    type=int,
    default=None,
    help="随机种子(默认 20260614)",
)
@click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False, dir_okay=True),
    default=DEFAULT_REPORTS_DIR,
    show_default=True,
    help=(
        "报告输出目录(默认 reports/); Markdown 与 CSV 都会落到该目录下, "
        "并以 <prefix>_<YYYYMMDD-HHMMSS> 命名"
    ),
)
@click.option(
    "--top-n",
    "top_n",
    type=int,
    default=DEFAULT_TOP_N,
    show_default=True,
    help="变体档案 / 重复档案 / 边角案例展示行数(传入 markdown_report.render_markdown)",
)
@click.option(
    "--l2-score",
    "l2_score",
    type=float,
    default=DEFAULT_L2_SCORE,
    show_default=True,
    help="audit 阶段 L2 候选视为『潜在重复』的最低分(默认 0.85)",
)
@click.option(
    "--l3-score",
    "l3_score",
    type=float,
    default=DEFAULT_L3_SCORE,
    show_default=True,
    help="audit 阶段 L3 候选视为『潜在重复』的最低分(默认 0.70)",
)
@click.option(
    "--scan-limit",
    "scan_limit",
    type=int,
    default=DEFAULT_DUPS_SCAN_LIMIT,
    show_default=True,
    help="audit 阶段潜在重复扫描的档案上限(避免 10 万级主索引拖慢报告)",
)
@click.option(
    "--difficulty",
    "difficulty",
    type=click.Choice(["easy", "medium", "hard"], case_sensitive=False),
    default=None,
    help="demo 阶段难度过滤(easy / medium / hard, 默认全部)",
)
@click.option(
    "--top-k",
    "top_k",
    type=int,
    default=DEFAULT_DEMO_TOP_K,
    show_default=True,
    help="demo 阶段每个场景候选档案展示行数",
)
@click.option(
    "--ledger-sample",
    "ledger_sample",
    type=int,
    default=1_000,
    show_default=True,
    help="ledger 阶段脱敏写入的记录数(默认 1000, 避免在演示规模下生成过大 CSV)",
)
@click.option(
    "--only-audit",
    "only_audit",
    is_flag=True,
    default=False,
    help="只跑 audit 阶段(健康度 + 重复扫描 + Markdown 报告)",
)
@click.option(
    "--only-demo",
    "only_demo",
    is_flag=True,
    default=False,
    help="只跑 demo 阶段(场景演示 + 汇总 + Markdown 报告)",
)
@click.option(
    "--only-ledger",
    "only_ledger",
    is_flag=True,
    default=False,
    help="只跑 ledger 阶段(脱敏台账 CSV)",
)
@click.option(
    "--no-save",
    "no_save",
    is_flag=True,
    default=False,
    help="演练模式: 不写 Markdown / CSV 到磁盘(只输出 Rich 汇总面板)",
)
@click.option(
    "--json-output",
    "json_output",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="(可选) 同时输出 JSON 指标, 便于二次处理 / CI 校验",
)
@click.pass_context
def report(
    ctx: click.Context,
    db_path: Optional[str],
    empi_size: Optional[int],
    empi_seed: Optional[int],
    out_dir: str,
    top_n: int,
    l2_score: float,
    l3_score: float,
    scan_limit: int,
    difficulty: Optional[str],
    top_k: int,
    ledger_sample: int,
    only_audit: bool,
    only_demo: bool,
    only_ledger: bool,
    no_save: bool,
    json_output: Optional[str],
) -> None:
    """端到端报告生成: audit + demo + ledger 一行命令."""
    # ---- 1) 解析顶层参数 -------------------------------------------------
    settings = ctx.obj.get("settings") if ctx.obj else None
    if empi_size is None:
        empi_size = (
            int(getattr(settings, "empi_size", DEFAULT_EMPI_SIZE))
            if settings else DEFAULT_EMPI_SIZE
        )
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", DEFAULT_EMPI_SEED))
            if settings else DEFAULT_EMPI_SEED
        )

    # ---- 2) 参数校验 ------------------------------------------------------
    err_console = _get_err_console()
    only_count = sum(bool(x) for x in (only_audit, only_demo, only_ledger))
    if only_count > 1:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] "
            "--only-audit / --only-demo / --only-ledger 互斥, 只能选一个"
        )
        sys.exit(2)
    if empi_size <= 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --empi-size 必须 > 0"
        )
        sys.exit(2)
    if empi_seed < 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --empi-seed 必须 >= 0"
        )
        sys.exit(2)
    if top_n <= 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --top-n 必须 > 0"
        )
        sys.exit(2)
    if top_k <= 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --top-k 必须 > 0"
        )
        sys.exit(2)
    if ledger_sample <= 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --ledger-sample 必须 > 0"
        )
        sys.exit(2)
    if not (0.0 <= l2_score <= 1.0) or not (0.0 <= l3_score <= 1.0):
        err_console.print(
            "[bold red]report 参数错误:[/bold red] "
            "--l2-score / --l3-score 必须在 [0, 1] 之间"
        )
        sys.exit(2)
    if scan_limit <= 0:
        err_console.print(
            "[bold red]report 参数错误:[/bold red] --scan-limit 必须 > 0"
        )
        sys.exit(2)

    # ---- 3) 构造 EMPIStore(复用 enroll._build_empi_store) ----------------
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

    # ---- 4) 准备输出目录(仅非演练模式) --------------------------------
    if not no_save:
        try:
            _ensure_out_dir(out_dir)
        except OSError as exc:
            err_console.print(
                f"[bold red]创建输出目录失败:[/bold red] {type(exc).__name__}: {exc}"
            )
            sys.exit(1)

    # ---- 5) 三阶段执行 ---------------------------------------------------
    total_started = time.perf_counter()
    metrics: Dict[str, Any] = {}
    dup_metrics: Dict[str, Any] = {}
    audit_elapsed_ms = 0.0
    demo_elapsed_ms = 0.0
    ledger_written: Optional[Path] = None
    ledger_count = 0
    scenarios: List[Dict[str, Any]] = []
    summary: Any = None

    # 决定要跑哪几个阶段
    if only_audit:
        phases = ["audit"]
    elif only_demo:
        phases = ["demo"]
    elif only_ledger:
        phases = ["ledger"]
    else:
        phases = ["audit", "demo", "ledger"]

    if "audit" in phases:
        console.print("[dim]→ 阶段 1/3 audit: 健康度指标 + 潜在重复扫描…[/dim]")
        metrics, dup_metrics, audit_elapsed_ms = _run_audit_phase(
            store,
            l2_score=l2_score,
            l3_score=l3_score,
            scan_limit=scan_limit,
        )
        console.print(
            f"[dim]  audit 完成: total={metrics.get('total', 0):,} "
            f"variants={metrics.get('variants', 0):,} "
            f"L2_pairs={dup_metrics.get('l2_pairs', 0):,} "
            f"L3_pairs={dup_metrics.get('l3_pairs', 0):,} "
            f"耗时 {audit_elapsed_ms:.1f} ms[/dim]"
        )

    if "demo" in phases:
        console.print("[dim]→ 阶段 2/3 demo: 场景演示 + 汇总…[/dim]")
        scenarios, summary, demo_elapsed_ms = _run_demo_phase(
            store,
            difficulty=difficulty,
            top_k=top_k,
        )
        console.print(
            f"[dim]  demo 完成: scenarios={len(scenarios)} "
            f"correct={summary.correct}/{summary.total} "
            f"accuracy={summary.accuracy * 100:.2f}% "
            f"耗时 {demo_elapsed_ms:.1f} ms[/dim]"
        )

    if "ledger" in phases:
        console.print("[dim]→ 阶段 3/3 ledger: 脱敏台账 CSV…[/dim]")
        if no_save:
            console.print("[dim]  ledger 跳过: --no-save 演练模式[/dim]")
        else:
            try:
                ledger_path_tmp, ledger_count = _run_ledger_phase(
                    store,
                    out_path=Path(out_dir) / f"{DEFAULT_LEDGER_PREFIX}_{_ts_for_filename()}.csv",
                    sample_limit=ledger_sample,
                )
                ledger_written = ledger_path_tmp
                console.print(
                    f"[dim]  ledger 完成: {ledger_count:,} 条 → "
                    f"{ledger_written}[/dim]"
                )
            except (OSError, ValueError) as exc:
                err_console.print(
                    f"[bold red]ledger 失败:[/bold red] "
                    f"{type(exc).__name__}: {exc}"
                )
                sys.exit(1)

    total_elapsed_ms = (time.perf_counter() - total_started) * 1000.0

    # ---- 6) 拼装 payload + Markdown 报告(非演练模式) --------------------
    md_path: Optional[Path] = None
    payload: Dict[str, Any] = {}
    if not no_save and ("audit" in phases or "demo" in phases):
        # 兼容只跑其一: 缺失的阶段用空 payload
        from src.report import render_markdown, write_markdown

        if "audit" not in phases:
            metrics = {}
            dup_metrics = {}
        if "demo" not in phases:
            summary = None
        payload = _build_report_payload(
            metrics,
            dup_metrics,
            summary,
            empi_size=empi_size,
            empi_seed=empi_seed,
            elapsed_ms=total_elapsed_ms,
            top_n=top_n,
        )
        try:
            md_text = render_markdown(
                payload["audit_result"],
                payload["scenarios_result"],
                empi_size=payload["empi_size"],
                empi_seed=payload["empi_seed"],
                elapsed_ms=payload["elapsed_ms"],
                top_n=payload["top_n"],
            )
            md_path = Path(out_dir) / f"{DEFAULT_MD_PREFIX}_{_ts_for_filename()}.md"
            write_markdown(md_text, str(md_path), validate_no_pii=True)
            console.print(
                f"[dim]  Markdown 报告完成: {md_path} "
                f"({len(md_text.encode('utf-8'))} bytes)[/dim]"
            )
        except (OSError, ValueError) as exc:
            err_console.print(
                f"[bold red]Markdown 报告失败:[/bold red] "
                f"{type(exc).__name__}: {exc}"
            )
            sys.exit(1)

    # ---- 7) JSON 指标(可选) ---------------------------------------------
    if json_output:
        if not payload:
            # 仅 ledger 阶段无 payload, 构造一个最小骨架
            payload = _build_report_payload(
                metrics, dup_metrics, summary,
                empi_size=empi_size, empi_seed=empi_seed,
                elapsed_ms=total_elapsed_ms, top_n=top_n,
            )
        json_blob = {
            "timestamp": _now_iso(),
            "empi_size": empi_size,
            "empi_seed": empi_seed,
            "elapsed_ms": round(total_elapsed_ms, 3),
            "phases": phases,
            "no_save": no_save,
            "out_dir": out_dir,
            "audit": payload.get("audit_result", {}),
            "scenarios": payload.get("scenarios_result", {}),
            "ledger": {
                "path": str(ledger_written) if ledger_written else None,
                "count": ledger_count,
            },
            "md_report": str(md_path) if md_path else None,
        }
        try:
            json_path = Path(json_output)
            if json_path.parent and not json_path.parent.exists():
                json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(
                json.dumps(json_blob, ensure_ascii=False, indent=2, sort_keys=False),
                encoding="utf-8",
            )
            console.print(f"[dim]  JSON 指标完成: {json_path}[/dim]")
        except OSError as exc:
            err_console.print(
                f"[bold red]写 JSON 指标失败:[/bold red] "
                f"{type(exc).__name__}: {exc}"
            )
            sys.exit(1)

    # ---- 8) 渲染 Rich 汇总面板 -----------------------------------------
    # 兼容 only_*: 缺失阶段补空 payload
    if not payload:
        payload = _build_report_payload(
            metrics, dup_metrics, summary,
            empi_size=empi_size, empi_seed=empi_seed,
            elapsed_ms=total_elapsed_ms, top_n=top_n,
        )
    _render_summary_panel(
        audit_result=payload["audit_result"],
        scenarios_result=payload["scenarios_result"],
        ledger_path=ledger_written,
        md_path=md_path,
        empi_size=empi_size,
        empi_seed=empi_seed,
        elapsed_ms=total_elapsed_ms,
        no_save=no_save,
        only_audit=only_audit,
        only_demo=only_demo,
        only_ledger=only_ledger,
    )

    # ---- 9) 日志 + 退出码 -----------------------------------------------
    _LOGGER.info(
        "report 完成: phases=%s empi_size=%s empi_seed=%s "
        "elapsed_ms=%.1f no_save=%s md=%s ledger=%s",
        "+".join(phases),
        empi_size,
        empi_seed,
        total_elapsed_ms,
        no_save,
        str(md_path) if md_path else "(none)",
        str(ledger_written) if ledger_written else "(none)",
    )
    sys.exit(0)


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: --help / 参数校验 / 三阶段端到端 / --no-save / --only-* 互斥."""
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

    # 0) CLI --help 不抛
    total += 1
    try:
        r = runner.invoke(report, ["--help"])
        _case(
            "report --help 退出码 0",
            r.exit_code == 0 and "report" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("report --help", False, detail=str(exc))

    # 1) --only-* 互斥校验
    total += 1
    try:
        r = runner.invoke(
            report,
            ["--only-audit", "--only-demo", "--empi-size", "100"],
        )
        ok = r.exit_code != 0
        _case(
            "--only-audit + --only-demo 互斥 → 退出码非 0",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--only-* 互斥", False, detail=str(exc))

    # 2) --empi-size <= 0 校验
    total += 1
    try:
        r = runner.invoke(report, ["--empi-size", "0"])
        ok = r.exit_code != 0
        _case("--empi-size 0 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--empi-size 0", False, detail=str(exc))

    # 3) --l2-score 越界校验
    total += 1
    try:
        r = runner.invoke(report, ["--l2-score", "1.5"])
        ok = r.exit_code != 0
        _case("--l2-score 1.5 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--l2-score 1.5", False, detail=str(exc))

    # 4) --top-k <= 0 校验
    total += 1
    try:
        r = runner.invoke(report, ["--top-k", "0"])
        ok = r.exit_code != 0
        _case("--top-k 0 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--top-k 0", False, detail=str(exc))

    # 5) --no-save 演练模式
    total += 1
    try:
        r = runner.invoke(
            report,
            [
                "--empi-size", "300",
                "--empi-seed", "20260614",
                "--no-save",
                "--scan-limit", "100",
            ],
        )
        ok = r.exit_code == 0
        has_summary = "fmfd report" in r.output and "审计摘要" in r.output
        _case(
            "--no-save 演练模式端到端",
            ok and has_summary,
            detail=f"exit={r.exit_code} summary={has_summary}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--no-save 演练", False, detail=str(exc))

    # 6) --only-audit 单独跑
    total += 1
    try:
        r = runner.invoke(
            report,
            [
                "--empi-size", "300",
                "--empi-seed", "20260614",
                "--only-audit",
                "--scan-limit", "100",
            ],
        )
        ok = r.exit_code == 0
        has_audit = "审计摘要" in r.output
        # only-audit 阶段不应该出现 demo 摘要
        no_demo = "演示摘要" not in r.output
        _case(
            "--only-audit 单独跑(无 demo 段)",
            ok and has_audit and no_demo,
            detail=f"exit={r.exit_code} audit={has_audit} no_demo={no_demo}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--only-audit", False, detail=str(exc))

    # 7) --only-ledger 单独跑(写盘 + 落文件)
    total += 1
    try:
        import tempfile
        import shutil

        tmp_root = tempfile.mkdtemp(prefix="report_ledger_")
        try:
            r = runner.invoke(
                report,
                [
                    "--empi-size", "300",
                    "--empi-seed", "20260614",
                    "--only-ledger",
                    "--out-dir", tmp_root,
                    "--ledger-sample", "50",
                ],
            )
            ok = r.exit_code == 0
            files = list(Path(tmp_root).glob("ledger_*.csv"))
            has_file = len(files) == 1
            # 校验 CSV 头部
            header_ok = False
            row_count = 0
            if has_file:
                content = files[0].read_text(encoding="utf-8-sig")
                lines = content.splitlines()
                header_ok = "masked_pid" in lines[0] and "name_initial" in lines[0]
                row_count = len(lines) - 1
            _case(
                "--only-ledger 单独跑(写 ledger_*.csv)",
                ok and has_file and header_ok and row_count > 0,
                detail=f"exit={r.exit_code} files={len(files)} rows={row_count}",
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        _case("--only-ledger", False, detail=str(exc))

    # 8) 端到端(全量, 写盘 + 落 md + csv)
    total += 1
    try:
        import tempfile
        import shutil

        tmp_root = tempfile.mkdtemp(prefix="report_e2e_")
        try:
            r = runner.invoke(
                report,
                [
                    "--empi-size", "300",
                    "--empi-seed", "20260614",
                    "--out-dir", tmp_root,
                    "--scan-limit", "100",
                    "--ledger-sample", "50",
                ],
            )
            ok = r.exit_code == 0
            md_files = list(Path(tmp_root).glob("report_*.md"))
            csv_files = list(Path(tmp_root).glob("ledger_*.csv"))
            has_md = len(md_files) == 1
            has_csv = len(csv_files) == 1
            # 校验 md 至少含关键段
            md_ok = False
            if has_md:
                content = md_files[0].read_text(encoding="utf-8")
                md_ok = (
                    "健康度总览" in content
                    and "潜在重复档案" in content
                    and "演示场景正确率" in content
                    and "整改建议" in content
                )
            _case(
                "端到端(全量): 写 md + csv + 关键段命中",
                ok and has_md and has_csv and md_ok,
                detail=(
                    f"exit={r.exit_code} md={len(md_files)} "
                    f"csv={len(csv_files)} md_ok={md_ok}"
                ),
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        _case("端到端", False, detail=str(exc))

    # 9) _resolve_out_paths 工具函数
    total += 1
    try:
        md, ledger = _resolve_out_paths(
            "reports", md_prefix="r", ledger_prefix="l", timestamp="20260101-120000"
        )
        ok = (
            md.name == "r_20260101-120000.md"
            and ledger.name == "l_20260101-120000.csv"
            and str(md.parent) == "reports"
        )
        _case(
            "_resolve_out_paths 路径拼接",
            ok,
            detail=f"md={md.name} ledger={ledger.name}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_resolve_out_paths", False, detail=str(exc))

    # 10) _build_report_payload 兼容空 summary / 空 metrics
    total += 1
    try:
        from src.cli.demo import _summarize_demo_results, DemoResult

        results = [
            DemoResult(
                scenario_id="t", difficulty="easy", scenario_type="card_read",
                description="d", input_name="X", expected_min_level="L1",
                decision="l1_short_circuit", top_match_level="L1",
                top_match_pid="p", candidate_count=1, elapsed_ms=10.0,
                is_correct=True,
            )
        ]
        summary = _summarize_demo_results(results)
        payload = _build_report_payload(
            metrics={}, dup_metrics={}, summary=summary,
            empi_size=100, empi_seed=1, elapsed_ms=10.0,
        )
        ok = (
            "audit_result" in payload
            and "scenarios_result" in payload
            and payload["audit_result"]["metrics"] == {}
            and payload["scenarios_result"]["total"] == 1
        )
        _case(
            "_build_report_payload 兼容空 metrics",
            ok,
            detail=f"keys={list(payload.keys())}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_build_report_payload", False, detail=str(exc))

    # 11) --difficulty 过滤 (only-demo)
    total += 1
    try:
        r = runner.invoke(
            report,
            [
                "--empi-size", "300",
                "--empi-seed", "20260614",
                "--only-demo",
                "--difficulty", "hard",
                "--no-save",
            ],
        )
        ok = r.exit_code == 0
        has_demo = "演示摘要" in r.output
        no_audit = "审计摘要" not in r.output
        _case(
            "--only-demo --difficulty hard 端到端",
            ok and has_demo and no_audit,
            detail=f"exit={r.exit_code} demo={has_demo} no_audit={no_audit}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--only-demo --difficulty", False, detail=str(exc))

    # 12) --json-output 落 JSON
    total += 1
    try:
        import tempfile
        import shutil

        tmp_root = tempfile.mkdtemp(prefix="report_json_")
        try:
            json_path = str(Path(tmp_root) / "metrics.json")
            r = runner.invoke(
                report,
                [
                    "--empi-size", "300",
                    "--empi-seed", "20260614",
                    "--no-save",
                    "--json-output", json_path,
                    "--scan-limit", "100",
                ],
            )
            ok = r.exit_code == 0
            json_exists = Path(json_path).exists()
            json_ok = False
            if json_exists:
                blob = json.loads(Path(json_path).read_text(encoding="utf-8"))
                json_ok = (
                    "phases" in blob
                    and "audit" in blob
                    and "scenarios" in blob
                    and "elapsed_ms" in blob
                )
            _case(
                "--json-output 落 JSON 指标",
                ok and json_exists and json_ok,
                detail=f"exit={r.exit_code} exists={json_exists} json_ok={json_ok}",
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        _case("--json-output", False, detail=str(exc))

    print(f"\n=== report self-test: {passed}/{total} PASSED ===")
    return 0 if passed == total else 1


if __name__ == "__main__":
    import os as _os
    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        sys.exit(_self_test())
    # 作为模块调用: 走 click 入口
    report(obj={})
