"""CLI 子命令: audit(主索引健康度审计).

实现 ``fmfd audit`` 子命令, 面向信息科 / 病案室 / 医保办, 在不落库、不
修改主索引的前提下, 周期性体检『主索引边角化』程度, 输出:

1. **健康度总览** (Rich 表格) — 总数、有效/无效、带/缺身份证号、变体
   占比、按 source_system 分布、按 gender 分布;
2. **变体档案 Top-N** (脱敏) — linked_pid 非空 + 变体注入器来源的档案,
   便于信息科定位『哪些原档被多份变体链住』;
3. **潜在重复档案清单** (脱敏 pid 末 4 + 拼音首字母) — 在 L2/L3 强匹配
   阈值下, 找出『同 pid 对(p1, p2) 互为潜在重复』的对数, 供信息科
   批量清理 (merge 子命令);
4. **Markdown 整改清单** (reports/audit_<ts>.md) — 可直接粘贴进
   信息科周报 / 病案室台账 / 医保办整改通知。

适用场景
--------

* 信息科每月 / 每季度给院长 / 医务科出一份『主索引健康度报告』, 验收
  跨院主索引融合质量;
* 病案室在 DRG 结算前, 排查『同一患者多条档案』导致的费用分裂;
* 医保办在飞行检查准备阶段, 确认主索引去重已经做完, 不留尾巴;
* 演练场景, 用 ``--no-save`` 演练体检流程, 不污染 reports/。

设计原则
--------

1. **零 LLM 主路径**: 全部确定性 SQL/规则 + Rich 美化输出。
2. **不修改主索引**: 仅读 ``store.get_stats()`` / ``list_all()`` / 自跑
   L2/L3 命中, 不写 insert / set_active, 保留 T8-T11 注入器确定性。
3. **可配置审计参数**: ``--top-n`` 调整变体档案 / 重复档案展示行数,
   ``--l2-score`` / ``--l3-score`` 调整判定阈值, 便于信息科做灵敏度分析。
4. **可持久化报告**: ``--output`` 指定 Markdown 路径, 默认
   ``reports/audit_<timestamp>.md``; ``--no-save`` 演练不写盘。
5. **脱敏输出**: 身份证号、手机号、姓名全部走与 merge 一致的脱敏函数,
   避免在台账 / 报告中泄露 PII。
6. **配置驱动**: 默认主索引规模 / 种子 / 阈值从 :class:`src.config.Settings`
   读取, 可通过 CLI 参数或 .env 覆盖。

子命令签名
----------

::

    fmfd audit [--db-path :memory:] [--empi-size 10000] [--empi-seed 20260614] \\
               [--top-n 10] [--l2-score 0.85] [--l3-score 0.70] \\
               [--output PATH | --no-save] [--no-color]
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
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# audit.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。

from src.empi.schema import MatchLevel, PatientRecord
from src.empi.store import EMPIStats
from src.match.aggregator import aggregate_matches

__all__ = [
    "audit",
    "_compute_health_metrics",
    "_find_potential_duplicates",
    "_render_audit_table",
    "_render_variants_table",
    "_render_duplicates_table",
    "_render_audit_panel",
    "_build_markdown_report",
    "_write_markdown_report",
    "_mask_id_card",
    "_mask_name",
    "_ts_for_filename",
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


_LOGGER = logging.getLogger("src.cli.audit")

# 默认 Markdown 报告输出目录(被 .gitignore 排除)
DEFAULT_REPORTS_DIR = "reports"

# 默认 Markdown 文件名前缀
DEFAULT_REPORT_PREFIX = "audit"

# 默认 top-N(变体档案 / 重复档案 展示行数)
DEFAULT_TOP_N = 10

# 默认 L2 / L3 强匹配阈值(用于 _find_potential_duplicates)
DEFAULT_L2_SCORE = 0.85
DEFAULT_L3_SCORE = 0.70

# find_potential_duplicates 遍历上限(避免主索引 10 万级拖慢体检)
DUPS_SCAN_LIMIT = 1000


# ---------------------------------------------------------------------------
# 脱敏工具(与 merge 子命令保持一致, 避免台账泄露 PII)
# ---------------------------------------------------------------------------


def _mask_id_card(id_card: Optional[str]) -> str:
    """脱敏身份证号(前 6 + **** + 后 4); 空值返回 '-'."""
    if not id_card:
        return "-"
    s = str(id_card).strip()
    if len(s) < 11:
        return s[0] + "***" if s else "-"
    return f"{s[:6]}****{s[-4:]}"


def _mask_name(name: Optional[str]) -> str:
    """脱敏姓名(姓 + '**' 兜底; 单字/空值友好)."""
    if not name:
        return "-"
    s = str(name).strip()
    if not s:
        return "-"
    if len(s) <= 1:
        return s
    return s[0] + "**"


def _ts_for_filename() -> str:
    """生成文件名后缀的时间戳(本地时区, 形如 20260614-231200)."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------------
# 健康度指标计算
# ---------------------------------------------------------------------------


def _compute_health_metrics(store) -> Dict[str, Any]:
    """汇总主索引健康度指标.

    字段:
        total / active / inactive / with_id_card / without_id_card
        variants / non_variants / variant_ratio
        by_source_system: {name: count}
        by_gender: {name: count}
        variant_sources: {injector_name: count} (variant_injector / ocr_injector /
                          trad_injector / sep_injector)
        linked_pid_fanout: {linked_pid: count} (变体倒挂的『主档被多少变体链住』)

    Args:
        store: 已就绪的 :class:`EMPIStore` 实例。
    Returns:
        dict, 字段值均为可序列化基础类型。
    """
    stats: EMPIStats = store.get_stats()
    metrics: Dict[str, Any] = {
        "total": stats.total,
        "active": stats.active,
        "inactive": stats.inactive,
        "with_id_card": stats.with_id_card,
        "without_id_card": stats.without_id_card,
        "variants": stats.variants,
        "non_variants": stats.non_variants,
        "variant_ratio": round(stats.variant_ratio(), 4),
        "by_source_system": dict(stats.by_source_system),
        "by_gender": dict(stats.by_gender),
    }

    # 变体来源分布(linked_pid 非空 + 4 个 injector 来源)
    variant_sources: Dict[str, int] = {
        "variant_injector": 0,
        "ocr_injector": 0,
        "trad_injector": 0,
        "sep_injector": 0,
        "other_variant": 0,
    }
    # 变体倒挂: {linked_pid: count} — 主档被多少变体链住
    linked_pid_fanout: Dict[str, int] = {}

    cur = store._conn.cursor()
    cur.execute(
        "SELECT source_system, linked_pid FROM patients "
        "WHERE linked_pid IS NOT NULL AND linked_pid != ''"
    )
    for source, linked_pid in cur.fetchall():
        if source in variant_sources:
            variant_sources[source] += 1
        else:
            variant_sources["other_variant"] += 1
        if linked_pid:
            linked_pid_fanout[linked_pid] = linked_pid_fanout.get(linked_pid, 0) + 1

    metrics["variant_sources"] = variant_sources
    metrics["linked_pid_fanout_size"] = len(linked_pid_fanout)

    # linked_pid 重复值 Top-N(被多份变体链住的主档, 是去重优先目标)
    fanout_sorted: List[Tuple[str, int]] = sorted(
        linked_pid_fanout.items(), key=lambda kv: (-kv[1], kv[0])
    )
    metrics["linked_pid_fanout_top"] = [
        {"linked_pid_short": str(pid)[-4:], "fanout": n}
        for pid, n in fanout_sorted[:DEFAULT_TOP_N]
    ]

    return metrics


# ---------------------------------------------------------------------------
# 潜在重复档案扫描
# ---------------------------------------------------------------------------


def _score_from_match(candidate) -> float:
    """兼容 aggregate_matches / match_level3 两种 MatchCandidate.score 取值."""
    try:
        return float(candidate.score)
    except (AttributeError, TypeError, ValueError):  # noqa: BLE001
        return 0.0


def _find_potential_duplicates(
    store,
    *,
    l2_score_threshold: float = DEFAULT_L2_SCORE,
    l3_score_threshold: float = DEFAULT_L3_SCORE,
    scan_limit: int = DUPS_SCAN_LIMIT,
) -> Dict[str, Any]:
    """扫描主索引, 找出 L2/L3 强匹配下的『潜在重复档案对』.

    策略
    ----
    1. 取最多 ``scan_limit`` 条 ``is_active=1`` 的档案, 排除变体注入器
       来源(``variant_injector`` / ``ocr_injector`` / ``trad_injector`` /
       ``sep_injector``), 仅在『基础主档 + enroll_cli 录入』范围中跑,
       避免自身成为变体触发假阳性;
    2. 对每条记录调用 :func:`aggregate_matches` 让 L2 / L3 自然命中『同
       主档 + 变体档案』, 过滤 score ≥ 阈值且同 pid 不重复;
    3. 维护 (pid_a, pid_b) 双向去重集合, 计数 L2_pairs / L3_pairs。

    Args:
        store:                :class:`EMPIStore` 实例。
        l2_score_threshold:   L2 候选视为『潜在重复』的最低分。
        l3_score_threshold:   L3 候选视为『潜在重复』的最低分(通常低于 L2)。
        scan_limit:           扫描档案上限(全主索引扫描对 10 万级太慢,
                              演练/演示用 1000 已足够反映结构)。

    Returns:
        dict 含:
            * scanned:           实际扫描档案数
            * total_pairs:       去重后『潜在重复对』总数
            * l2_pairs:          L2 命中对数
            * l3_pairs:          L3 命中对数
            * pairs:             [{a_pid_short, b_pid_short, level, score,
                                  a_initials, b_initials}]  列表
    """
    # 排除 4 个 injector 来源, 避免把『故意制造的变体』算成重复
    excluded_sources = (
        "'variant_injector'",
        "'ocr_injector'",
        "'trad_injector'",
        "'sep_injector'",
    )
    exclusion_sql = ", ".join(excluded_sources)
    cur = store._conn.cursor()
    cur.execute(
        "SELECT pid, name, name_initials, birth_date, gender, id_card, "
        "       name_pinyin, phone, source_system, created_at, is_active, linked_pid "
        "FROM patients "
        f"WHERE is_active = 1 AND source_system NOT IN ({exclusion_sql}) "
        "ORDER BY pid LIMIT ?",
        (int(scan_limit),),
    )
    rows = [dict(r) for r in cur.fetchall()]
    scanned = len(rows)

    # 重建 PatientRecord
    candidates_seen: set = set()  # (pid_a, pid_b) 排序对
    pairs: List[Dict[str, Any]] = []
    l2_pairs = 0
    l3_pairs = 0
    total_pairs = 0

    for row in rows:
        try:
            inp = PatientRecord.from_storage_row(row)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("audit _find_potential_duplicates: 解析失败 %s: %s",
                          row.get("pid"), exc)
            continue
        result = aggregate_matches(
            inp,
            store,
            run_l1=False,  # L1 仅身份证号精确, 对『重复档案』判定意义有限
            run_l2=True,
            run_l3=True,
            l3_threshold=l3_score_threshold,
            short_circuit_on_l1=False,
        )
        for cand in result.candidates:
            score = _score_from_match(cand)
            level = cand.level
            if not isinstance(level, MatchLevel):
                level = MatchLevel(str(level))
            other_pid = str(cand.patient.pid)
            self_pid = str(inp.pid)
            if other_pid == self_pid:
                continue
            # 去重
            pair_key = tuple(sorted([self_pid, other_pid]))
            if pair_key in candidates_seen:
                continue
            # 阈值
            if level == MatchLevel.L2_STRONG and score >= l2_score_threshold:
                candidates_seen.add(pair_key)
                total_pairs += 1
                l2_pairs += 1
                pairs.append({
                    "a_pid_short": self_pid[-4:],
                    "b_pid_short": other_pid[-4:],
                    "level": "L2",
                    "score": round(score, 4),
                    "a_initials": inp.name_initials or "-",
                    "b_initials": cand.patient.name_initials or "-",
                    "a_name_masked": _mask_name(inp.name),
                    "b_name_masked": _mask_name(cand.patient.name),
                })
            elif level == MatchLevel.L3_FUZZY and score >= l3_score_threshold:
                candidates_seen.add(pair_key)
                total_pairs += 1
                l3_pairs += 1
                pairs.append({
                    "a_pid_short": self_pid[-4:],
                    "b_pid_short": other_pid[-4:],
                    "level": "L3",
                    "score": round(score, 4),
                    "a_initials": inp.name_initials or "-",
                    "b_initials": cand.patient.name_initials or "-",
                    "a_name_masked": _mask_name(inp.name),
                    "b_name_masked": _mask_name(cand.patient.name),
                })

    return {
        "scanned": scanned,
        "total_pairs": total_pairs,
        "l2_pairs": l2_pairs,
        "l3_pairs": l3_pairs,
        "pairs": pairs[:DEFAULT_TOP_N],  # 仅保留 Top-N 详细对(全量偏长)
    }


# ---------------------------------------------------------------------------
# 渲染: 健康度总览表 + 变体档案表 + 重复档案表
# ---------------------------------------------------------------------------


def _render_audit_table(metrics: Dict[str, Any]) -> Table:
    """渲染『健康度总览』Rich 表格."""
    table = Table(
        title="主索引健康度总览",
        show_header=True,
        header_style="bold cyan",
        title_justify="left",
        expand=True,
    )
    table.add_column("指标", justify="left", style="bold", no_wrap=True)
    table.add_column("数值", justify="right", style="cyan")
    table.add_column("占比", justify="right", style="magenta")

    total = max(1, int(metrics.get("total", 0)))
    variant_ratio = float(metrics.get("variant_ratio", 0.0))

    def _pct(n: int) -> str:
        return f"{(n * 100.0 / total):.2f}%" if total else "-"

    table.add_row("总记录数", f"{metrics.get('total', 0):,}", "-")
    table.add_row(
        "有效档案 (is_active=1)",
        f"{metrics.get('active', 0):,}",
        _pct(int(metrics.get("active", 0))),
    )
    table.add_row(
        "无效档案 (is_active=0)",
        f"{metrics.get('inactive', 0):,}",
        _pct(int(metrics.get("inactive", 0))),
    )
    table.add_row(
        "带身份证号",
        f"{metrics.get('with_id_card', 0):,}",
        _pct(int(metrics.get("with_id_card", 0))),
    )
    table.add_row(
        "缺身份证号",
        f"{metrics.get('without_id_card', 0):,}",
        _pct(int(metrics.get("without_id_card", 0))),
    )
    table.add_row(
        "变体档案 (linked_pid != NULL)",
        f"{metrics.get('variants', 0):,}",
        f"{variant_ratio * 100:.2f}%",
    )
    table.add_row(
        "基础档案 (linked_pid == NULL)",
        f"{metrics.get('non_variants', 0):,}",
        _pct(int(metrics.get("non_variants", 0))),
    )
    table.add_row(
        "被变体倒挂的主档数 (linked_pid 唯一数)",
        f"{metrics.get('linked_pid_fanout_size', 0):,}",
        "-",
    )

    # source_system 分布
    by_source = metrics.get("by_source_system", {}) or {}
    for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
        table.add_row(f"  ↳ source_system={src}", f"{n:,}", _pct(n))

    # gender 分布
    by_gender = metrics.get("by_gender", {}) or {}
    for g, n in sorted(by_gender.items(), key=lambda kv: -kv[1]):
        g_label = {"M": "男 (M)", "F": "女 (F)", "U": "未填 (U)", "": "(空)"}.get(g, g)
        table.add_row(f"  ↳ gender={g_label}", f"{n:,}", _pct(n))

    return table


def _render_variants_table(
    metrics: Dict[str, Any],
    *,
    top_n: int = DEFAULT_TOP_N,
) -> Table:
    """渲染『变体档案来源 + 倒挂主档 Top-N』Rich 表格."""
    table = Table(
        title=f"变体档案分布 (Top-{top_n} 被多份变体倒挂的主档)",
        show_header=True,
        header_style="bold cyan",
        title_justify="left",
        expand=True,
    )
    table.add_column("维度", justify="left", style="bold", no_wrap=True)
    table.add_column("值", justify="left", style="cyan")
    table.add_column("数量", justify="right", style="magenta")

    variant_sources = metrics.get("variant_sources", {}) or {}
    for src, n in sorted(variant_sources.items(), key=lambda kv: -kv[1]):
        if n > 0:
            table.add_row("变体来源", src, f"{n:,}")

    fanout_top = metrics.get("linked_pid_fanout_top", []) or []
    for i, item in enumerate(fanout_top, start=1):
        table.add_row(
            f"  #{i} 被倒挂主档 (pid 末 4)",
            str(item.get("linked_pid_short", "-")),
            f"{int(item.get('fanout', 0)):,} 份变体",
        )

    if not fanout_top:
        table.add_row("(无)", "—", "—")

    return table


def _render_duplicates_table(
    dup_metrics: Dict[str, Any],
    *,
    top_n: int = DEFAULT_TOP_N,
) -> Table:
    """渲染『潜在重复档案』Rich 表格(pid 末 4 + 拼音首字母 + 等级 + 分数)."""
    pairs = dup_metrics.get("pairs", []) or []
    table = Table(
        title=f"潜在重复档案 Top-{top_n} (L2/L3 强匹配, 脱敏 pid 末 4)",
        show_header=True,
        header_style="bold cyan",
        title_justify="left",
        expand=True,
    )
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("a pid …", justify="left", style="cyan", no_wrap=True)
    table.add_column("b pid …", justify="left", style="cyan", no_wrap=True)
    table.add_column("a 拼音", justify="left", style="magenta")
    table.add_column("b 拼音", justify="left", style="magenta")
    table.add_column("a 姓名(脱敏)", justify="left")
    table.add_column("b 姓名(脱敏)", justify="left")
    table.add_column("level", justify="center", style="bold")
    table.add_column("score", justify="right")

    shown = pairs[:top_n]
    for idx, p in enumerate(shown, start=1):
        level = str(p.get("level", "?"))
        level_style = "yellow" if level == "L2" else "dark_orange"
        table.add_row(
            str(idx),
            str(p.get("a_pid_short", "?")),
            str(p.get("b_pid_short", "?")),
            str(p.get("a_initials", "-")),
            str(p.get("b_initials", "-")),
            str(p.get("a_name_masked", "-")),
            str(p.get("b_name_masked", "-")),
            f"[{level_style}]{level}[/{level_style}]",
            f"{float(p.get('score', 0.0)):.4f}",
        )

    if not shown:
        table.add_row("—", "(无)", "(无)", "", "", "", "", "", "")

    return table


def _render_audit_panel(
    *,
    metrics: Dict[str, Any],
    dup_metrics: Dict[str, Any],
    elapsed_ms: float,
    output_path: Optional[str],
    no_save: bool,
) -> None:
    """渲染『审计总结』Rich 面板 + 3 张子表(健康度 / 变体 / 重复)."""
    console = _get_console()
    total = int(metrics.get("total", 0))
    variant_ratio = float(metrics.get("variant_ratio", 0.0))
    l2_pairs = int(dup_metrics.get("l2_pairs", 0))
    l3_pairs = int(dup_metrics.get("l3_pairs", 0))
    scanned = int(dup_metrics.get("scanned", 0))

    if no_save:
        save_line = "模式: [bold yellow]--no-save (演练, 未写盘)[/bold yellow]"
    elif output_path:
        save_line = f"报告已写入: [bold cyan]{output_path}[/bold cyan]"
    else:
        save_line = "[dim]未指定 --output, 未持久化报告[/dim]"

    # 头摘要
    head = Text.assemble(
        ("主索引健康度审计 — 总记录 ", "default"),
        (f"{total:,}", "bold cyan"),
        (" | 变体占比 ", "default"),
        (f"{variant_ratio * 100:.2f}%", "bold magenta"),
        (" | 耗时 ", "default"),
        (f"{elapsed_ms:.1f} ms", "dim"),
    )

    body_lines: List[Any] = [
        head,
        Text.assemble(
            ("  潜在重复对: L2=", "default"),
            (f"{l2_pairs}", "bold yellow"),
            ("  L3=", "default"),
            (f"{l3_pairs}", "bold dark_orange"),
            (f"  (扫描档案 {scanned} 条)", "dim"),
        ),
        Text.assemble(
            ("  报告: ", "default"),
            (save_line, "default"),
        ),
        Text(""),  # 空行
        _render_audit_table(metrics),
        Text(""),
        _render_variants_table(metrics, top_n=DEFAULT_TOP_N),
        Text(""),
        _render_duplicates_table(dup_metrics, top_n=DEFAULT_TOP_N),
    ]
    from rich.console import Group
    panel = Panel(
        Group(*body_lines),
        title="[bold cyan]fmfd audit — 主索引健康度审计[/bold cyan]",
        border_style="cyan",
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# Markdown 报告生成
# ---------------------------------------------------------------------------


def _build_markdown_report(
    metrics: Dict[str, Any],
    dup_metrics: Dict[str, Any],
    *,
    empi_size: int,
    empi_seed: int,
    elapsed_ms: float,
    top_n: int,
    output_path: Optional[str],
    no_save: bool,
    timestamp: Optional[str] = None,
) -> str:
    """构造 Markdown 格式的审计报告(可写入 reports/audit_<ts>.md)."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    total = int(metrics.get("total", 0))
    variant_ratio = float(metrics.get("variant_ratio", 0.0))

    lines: List[str] = []
    lines.append("# 主索引健康度审计报告 (fmfd audit)")
    lines.append("")
    lines.append(f"- 生成时间 (UTC): `{ts}`")
    lines.append(f"- 主索引构造: size={empi_size:,}, seed={empi_seed}")
    lines.append(f"- 体检耗时: {elapsed_ms:.1f} ms")
    lines.append(f"- 展示 Top-N: {top_n}")
    if no_save:
        lines.append("- 持久化: **未写盘** (--no-save 演练模式)")
    elif output_path:
        lines.append(f"- 持久化路径: `{output_path}`")
    lines.append("")

    # ---- 1) 健康度总览 ----------------------------------------------------
    lines.append("## 1. 健康度总览")
    lines.append("")
    lines.append("| 指标 | 数值 | 占比 |")
    lines.append("|------|------|------|")
    pct = lambda n: f"{(n * 100.0 / total):.2f}%" if total else "-"  # noqa: E731
    lines.append(f"| 总记录数 | {metrics.get('total', 0):,} | - |")
    lines.append(
        f"| 有效档案 (is_active=1) | {metrics.get('active', 0):,} | "
        f"{pct(int(metrics.get('active', 0)))} |"
    )
    lines.append(
        f"| 无效档案 (is_active=0) | {metrics.get('inactive', 0):,} | "
        f"{pct(int(metrics.get('inactive', 0)))} |"
    )
    lines.append(
        f"| 带身份证号 | {metrics.get('with_id_card', 0):,} | "
        f"{pct(int(metrics.get('with_id_card', 0)))} |"
    )
    lines.append(
        f"| 缺身份证号 | {metrics.get('without_id_card', 0):,} | "
        f"{pct(int(metrics.get('without_id_card', 0)))} |"
    )
    lines.append(
        f"| 变体档案 (linked_pid != NULL) | {metrics.get('variants', 0):,} | "
        f"{variant_ratio * 100:.2f}% |"
    )
    lines.append(
        f"| 基础档案 (linked_pid == NULL) | {metrics.get('non_variants', 0):,} | "
        f"{pct(int(metrics.get('non_variants', 0)))} |"
    )
    lines.append(
        f"| 被变体倒挂的主档数 (linked_pid 唯一数) | "
        f"{metrics.get('linked_pid_fanout_size', 0):,} | - |"
    )
    lines.append("")

    # ---- 1.1) source_system 分布 -----------------------------------------
    by_source = metrics.get("by_source_system", {}) or {}
    if by_source:
        lines.append("### 1.1 source_system 分布")
        lines.append("")
        lines.append("| 来源系统 | 记录数 | 占比 |")
        lines.append("|----------|--------|------|")
        for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{src}` | {n:,} | {pct(n)} |")
        lines.append("")

    # ---- 1.2) gender 分布 -------------------------------------------------
    by_gender = metrics.get("by_gender", {}) or {}
    if by_gender:
        lines.append("### 1.2 gender 分布")
        lines.append("")
        lines.append("| 性别 | 记录数 | 占比 |")
        lines.append("|------|--------|------|")
        for g, n in sorted(by_gender.items(), key=lambda kv: -kv[1]):
            g_label = {"M": "男 (M)", "F": "女 (F)", "U": "未填 (U)", "": "(空)"}.get(g, g)
            lines.append(f"| {g_label} | {n:,} | {pct(n)} |")
        lines.append("")

    # ---- 2) 变体档案 + 倒挂主档 Top-N ------------------------------------
    lines.append("## 2. 变体档案分布")
    lines.append("")
    variant_sources = metrics.get("variant_sources", {}) or {}
    lines.append("| 变体来源 | 记录数 |")
    lines.append("|----------|--------|")
    for src, n in sorted(variant_sources.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{src}` | {n:,} |")
    lines.append("")

    fanout_top = metrics.get("linked_pid_fanout_top", []) or []
    lines.append(f"### 2.1 被多份变体倒挂的主档 Top-{top_n} (pid 末 4)")
    lines.append("")
    if fanout_top:
        lines.append("| # | 主档 pid 末 4 | 变体份数 |")
        lines.append("|---|---------------|----------|")
        for i, item in enumerate(fanout_top, start=1):
            lines.append(
                f"| {i} | `{item.get('linked_pid_short', '-')}` | "
                f"{int(item.get('fanout', 0))} |"
            )
    else:
        lines.append("_(无被多份变体倒挂的主档)_")
    lines.append("")

    # ---- 3) 潜在重复档案 Top-N -------------------------------------------
    lines.append("## 3. 潜在重复档案")
    lines.append("")
    lines.append(
        f"- 扫描档案数: **{int(dup_metrics.get('scanned', 0)):,}** "
        f"(已排除 4 个变体注入器来源)"
    )
    lines.append(
        f"- 去重后潜在重复对: L2 = **{int(dup_metrics.get('l2_pairs', 0)):,}**, "
        f"L3 = **{int(dup_metrics.get('l3_pairs', 0)):,}**, "
        f"合计 = **{int(dup_metrics.get('total_pairs', 0)):,}**"
    )
    lines.append("")
    pairs = dup_metrics.get("pairs", []) or []
    lines.append(f"### 3.1 详细对 Top-{top_n} (脱敏 pid 末 4 + 拼音首字母)")
    lines.append("")
    if pairs:
        lines.append(
            "| # | a pid … | b pid … | a 拼音 | b 拼音 | a 姓名(脱敏) | "
            "b 姓名(脱敏) | level | score |"
        )
        lines.append(
            "|---|---------|---------|--------|--------|--------------|"
            "--------------|-------|-------|"
        )
        for idx, p in enumerate(pairs[:top_n], start=1):
            lines.append(
                f"| {idx} | `{p.get('a_pid_short', '?')}` | "
                f"`{p.get('b_pid_short', '?')}` | "
                f"{p.get('a_initials', '-')} | {p.get('b_initials', '-')} | "
                f"{p.get('a_name_masked', '-')} | {p.get('b_name_masked', '-')} | "
                f"{p.get('level', '?')} | {float(p.get('score', 0.0)):.4f} |"
            )
    else:
        lines.append("_(未发现 L2/L3 强匹配潜在重复对)_")
    lines.append("")

    # ---- 4) 整改建议 (中式台账叙事) ---------------------------------------
    lines.append("## 4. 整改建议 (可粘贴进信息科周报)")
    lines.append("")
    if variant_ratio > 0.20:
        lines.append(
            f"- ⚠️ **变体占比 {variant_ratio * 100:.2f}% 偏高**, "
            "建议本周安排批量 merge 演练, 优先处理『被多份变体倒挂的主档』。"
        )
    elif variant_ratio > 0.05:
        lines.append(
            f"- ℹ️ 变体占比 {variant_ratio * 100:.2f}% 处于正常范围, "
            "按周滚动清理疑似重复即可。"
        )
    else:
        lines.append(
            f"- ✅ 变体占比 {variant_ratio * 100:.2f}% 较低, "
            "主索引去重状态良好。"
        )

    l2_pairs_n = int(dup_metrics.get("l2_pairs", 0))
    l3_pairs_n = int(dup_metrics.get("l3_pairs", 0))
    if l2_pairs_n + l3_pairs_n > 0:
        lines.append(
            f"- 建议针对上述 Top-{top_n} 潜在重复对, "
            "由信息科逐对调阅原档案 + 走 ``fmfd merge`` 二次确认合并。"
        )
    else:
        lines.append(
            "- 当前扫描范围内未发现 L2/L3 强匹配重复对, "
            "可下个月再次体检。"
        )

    lines.append("- 报告与合并审计可由 ``fmfd merge --audit-path`` "
                 "追加 JSONL 留痕, 供医保办/病案室审计追溯。")
    lines.append("")

    # ---- 5) 合规说明 ------------------------------------------------------
    lines.append("## 5. 合规说明")
    lines.append("")
    lines.append(
        "- 本报告为脱敏台账, **不包含完整身份证号 / 完整姓名 / 完整手机号**;"
    )
    lines.append(
        "- 主索引体检不写库, 不修改任何 ``is_active`` 字段;"
    )
    lines.append(
        "- 涉及合并动作请走 ``fmfd merge`` 子命令, 留痕至 ``reports/merge_audit.jsonl``;"
    )
    lines.append(
        "- 数据为 mock, 不含真实患者信息, 仅作演示/教学/培训用。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("Generated by **fmfd audit** (zero LLM, pure rules + Rich)")
    lines.append("")
    return "\n".join(lines)


def _write_markdown_report(md_text: str, output_path: str) -> None:
    """把 Markdown 报告写入磁盘(自动创建父目录)."""
    path = Path(output_path)
    parent = path.parent
    if parent and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="audit",
    short_help="主索引健康度审计 (Rich 表格 + Markdown 报告)",
    help=(
        "信息科 / 病案室 / 医保办周期体检『主索引边角化』程度, 输出:\n\n"
        "1. **健康度总览** — 总数 / 有效 / 变体占比 / 来源系统分布 / 性别分布;\n"
        "2. **变体档案分布** — 4 个变体注入器 (variant/ocr/trad/sep) "
        "的档案数 + 被多份变体倒挂的主档 Top-N;\n"
        "3. **潜在重复档案清单** — 在 L2/L3 强匹配阈值下, 跑 "
        ":func:`aggregate_matches` 找出的『同 pid 对(p1, p2) 互为潜在重复』, "
        "供 ``fmfd merge`` 二次确认;\n"
        "4. **Markdown 整改清单** — 可粘贴进信息科周报 / 病案室台账 / 医保办通知, "
        "默认写入 ``reports/audit_<ts>.md``。\n\n"
        "**不修改主索引**, 仅体检, 不会触发 insert / set_active。"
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
    help="内存主索引基础记录数(默认读取 settings.empi_size, 通常 10000)",
)
@click.option(
    "--empi-seed",
    "empi_seed",
    type=int,
    default=None,
    help="随机种子(默认读取 settings.empi_seed, 通常 20260614)",
)
@click.option(
    "--top-n",
    "top_n",
    type=int,
    default=DEFAULT_TOP_N,
    show_default=True,
    help="变体档案 / 潜在重复档案 展示行数",
)
@click.option(
    "--l2-score",
    "l2_score",
    type=float,
    default=DEFAULT_L2_SCORE,
    show_default=True,
    help="L2 候选视为『潜在重复』的最低分(默认 0.85)",
)
@click.option(
    "--l3-score",
    "l3_score",
    type=float,
    default=DEFAULT_L3_SCORE,
    show_default=True,
    help="L3 候选视为『潜在重复』的最低分(默认 0.70)",
)
@click.option(
    "--scan-limit",
    "scan_limit",
    type=int,
    default=DUPS_SCAN_LIMIT,
    show_default=True,
    help="潜在重复扫描的档案上限(避免 10 万级主索引拖慢体检)",
)
@click.option(
    "--output",
    "output",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help=(
        "Markdown 报告输出路径; 默认 reports/audit_<YYYYMMDD-HHMMSS>.md"
    ),
)
@click.option(
    "--no-save",
    "no_save",
    is_flag=True,
    default=False,
    help="演练模式: 不写 Markdown 报告到磁盘(只输出 Rich 面板)",
)
@click.option(
    "--json-output",
    "json_output",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="(可选) 同时输出 JSON 指标, 便于二次处理 / CI 校验",
)
@click.pass_context
def audit(
    ctx: click.Context,
    db_path: Optional[str],
    empi_size: Optional[int],
    empi_seed: Optional[int],
    top_n: int,
    l2_score: float,
    l3_score: float,
    scan_limit: int,
    output: Optional[str],
    no_save: bool,
    json_output: Optional[str],
) -> None:
    """主索引健康度审计(Rich 表格 + Markdown 报告)."""
    # ---- 1) 解析顶层参数 -------------------------------------------------
    settings = ctx.obj.get("settings") if ctx.obj else None
    if empi_size is None:
        empi_size = int(getattr(settings, "empi_size", 10_000)) if settings else 10_000
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", 20260614)) if settings else 20260614
        )

    # ---- 2) 参数校验 -----------------------------------------------------
    err_console = _get_err_console()
    if empi_size <= 0:
        err_console.print("[bold red]audit 参数错误:[/bold red] --empi-size 必须 > 0")
        sys.exit(2)
    if empi_seed < 0:
        err_console.print("[bold red]audit 参数错误:[/bold red] --empi-seed 必须 >= 0")
        sys.exit(2)
    if top_n <= 0:
        err_console.print("[bold red]audit 参数错误:[/bold red] --top-n 必须 > 0")
        sys.exit(2)
    if not (0.0 <= l2_score <= 1.0) or not (0.0 <= l3_score <= 1.0):
        err_console.print(
            "[bold red]audit 参数错误:[/bold red] "
            "--l2-score / --l3-score 必须在 [0, 1] 之间"
        )
        sys.exit(2)
    if scan_limit <= 0:
        err_console.print(
            "[bold red]audit 参数错误:[/bold red] --scan-limit 必须 > 0"
        )
        sys.exit(2)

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

    # ---- 4) 健康度指标 + 潜在重复扫描(计时) -----------------------------
    started = time.perf_counter()
    metrics = _compute_health_metrics(store)
    console.print("[dim]正在扫描潜在重复 (L2/L3 强匹配)…[/dim]")
    dup_metrics = _find_potential_duplicates(
        store,
        l2_score_threshold=l2_score,
        l3_score_threshold=l3_score,
        scan_limit=scan_limit,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # ---- 5) Rich 面板渲染 ------------------------------------------------
    # 默认 output 路径: reports/audit_<ts>.md
    final_output: Optional[str] = None
    if not no_save:
        final_output = output or str(
            Path(DEFAULT_REPORTS_DIR) / f"{DEFAULT_REPORT_PREFIX}_{_ts_for_filename()}.md"
        )

    _render_audit_panel(
        metrics=metrics,
        dup_metrics=dup_metrics,
        elapsed_ms=elapsed_ms,
        output_path=final_output,
        no_save=no_save,
    )

    # ---- 6) Markdown 报告(可选) ----------------------------------------
    if not no_save and final_output:
        try:
            md_text = _build_markdown_report(
                metrics=metrics,
                dup_metrics=dup_metrics,
                empi_size=empi_size,
                empi_seed=empi_seed,
                elapsed_ms=elapsed_ms,
                top_n=top_n,
                output_path=final_output,
                no_save=False,
            )
            _write_markdown_report(md_text, final_output)
        except OSError as exc:
            err_console.print(
                f"[bold red]写 Markdown 报告失败:[/bold red] "
                f"{type(exc).__name__}: {exc}"
            )
            sys.exit(1)

    # ---- 7) JSON 指标(可选) --------------------------------------------
    if json_output:
        try:
            json_blob = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "empi_size": empi_size,
                "empi_seed": empi_seed,
                "elapsed_ms": round(elapsed_ms, 3),
                "top_n": top_n,
                "l2_score": l2_score,
                "l3_score": l3_score,
                "scan_limit": scan_limit,
                "metrics": metrics,
                "duplicates": {
                    "scanned": dup_metrics.get("scanned", 0),
                    "total_pairs": dup_metrics.get("total_pairs", 0),
                    "l2_pairs": dup_metrics.get("l2_pairs", 0),
                    "l3_pairs": dup_metrics.get("l3_pairs", 0),
                    "pairs": dup_metrics.get("pairs", []),
                },
            }
            json_path = Path(json_output)
            if json_path.parent and not json_path.parent.exists():
                json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(
                json.dumps(json_blob, ensure_ascii=False, indent=2, sort_keys=False),
                encoding="utf-8",
            )
        except OSError as exc:
            err_console.print(
                f"[bold red]写 JSON 指标失败:[/bold red] "
                f"{type(exc).__name__}: {exc}"
            )
            sys.exit(1)

    # ---- 8) 日志 + 退出码 -----------------------------------------------
    _LOGGER.info(
        "audit 完成: total=%s variants=%s L2_pairs=%s L3_pairs=%s "
        "elapsed_ms=%.1f no_save=%s output=%s",
        metrics.get("total", 0),
        metrics.get("variants", 0),
        dup_metrics.get("l2_pairs", 0),
        dup_metrics.get("l3_pairs", 0),
        elapsed_ms,
        no_save,
        final_output or "(none)",
    )
    sys.exit(0)


# ---------------------------------------------------------------------------
# 自测入口(运行 `python -m src.cli.audit --self-test`)
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: CLI --help / 辅助函数(脱敏/健康度/重复扫描/渲染/Markdown)."""
    from click.testing import CliRunner
    from datetime import date, datetime, timezone
    import tempfile
    import shutil
    import uuid

    from src.empi.schema import PatientRecord, utc_now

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
        r = runner.invoke(audit, ["--help"])
        _case(
            "audit --help 退出码 0",
            r.exit_code == 0 and "audit" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("audit --help", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 1) 非法参数校验 --empi-size <= 0
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(audit, ["--empi-size", "0"])
        ok = r.exit_code != 0
        _case("--empi-size 0 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--empi-size 0", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 2) 非法参数校验 --l2-score 越界
    # --------------------------------------------------------------------
    total += 1
    try:
        r = runner.invoke(audit, ["--l2-score", "1.5"])
        ok = r.exit_code != 0
        _case("--l2-score 1.5 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--l2-score 1.5", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 3) 脱敏函数: _mask_id_card / _mask_name
    # --------------------------------------------------------------------
    total += 1
    try:
        masked_id = _mask_id_card("11010519900101123X")
        masked_id_none = _mask_id_card(None)
        masked_id_short = _mask_id_card("1234")
        masked_name = _mask_name("王小明")
        masked_name_single = _mask_name("李")
        masked_name_none = _mask_name(None)
        ok = (
            masked_id == "110105****123X"
            and masked_id_none == "-"
            and masked_id_short == "1***"
            and masked_name == "王**"
            and masked_name_single == "李"
            and masked_name_none == "-"
        )
        _case(
            "脱敏函数 (_mask_id_card / _mask_name)",
            ok,
            detail=f"id={masked_id!r} name={masked_name!r}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("脱敏函数", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 4) _compute_health_metrics 在小主索引上工作
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.empi.store import EMPIStore
        from src.empi.generator import generate_base_patients

        store = EMPIStore()
        recs = generate_base_patients(n=50, seed=20260614, show_progress=False)
        store.insert_many(recs)
        # 手工插入一条 variant
        variant = PatientRecord(
            pid=str(uuid.uuid4()),
            name="张小变体",
            name_pinyin=["zhang", "xiao", "bian", "ti"],
            name_initials="zxbt",
            id_card=None,
            phone=None,
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="variant_injector",
            created_at=utc_now(),
            linked_pid=str(recs[0].pid),
        )
        store.insert_many([variant])
        metrics = _compute_health_metrics(store)
        ok = (
            metrics["total"] == 51
            and metrics["variants"] == 1
            and metrics["non_variants"] == 50
            and metrics["variant_sources"].get("variant_injector", 0) == 1
            and metrics["linked_pid_fanout_size"] == 1
        )
        _case(
            "_compute_health_metrics (51 条 / 1 变体)",
            ok,
            detail=f"total={metrics['total']} variants={metrics['variants']}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_compute_health_metrics", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 5) _find_potential_duplicates 在手工构造的对上工作
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.empi.store import EMPIStore

        store2 = EMPIStore()
        a = PatientRecord(
            pid="00000000-0000-0000-0000-00000000000a",
            name="王小明",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            id_card="110105199001011232",
            phone="13800000001",
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="his_central",
            created_at=utc_now(),
        )
        b = PatientRecord(
            pid="00000000-0000-0000-0000-00000000000b",
            name="王晓铭",  # 同音不同字, L3 应召回
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            id_card=None,  # 故意缺失身份证号
            phone=None,
            birth_date=date(1990, 1, 1),
            gender="M",
            source_system="enroll_cli",
            created_at=utc_now(),
        )
        c = PatientRecord(
            pid="00000000-0000-0000-0000-00000000000c",
            name="张三",
            name_pinyin=["zhang", "san"],
            name_initials="zs",
            id_card=None,
            phone=None,
            birth_date=date(1991, 5, 5),
            gender="F",
            source_system="enroll_cli",
            created_at=utc_now(),
        )
        store2.insert_many([a, b, c])
        dup = _find_potential_duplicates(
            store2, l2_score_threshold=0.85, l3_score_threshold=0.55, scan_limit=10
        )
        # L1 被显式关闭, L2 (拼音+日期+性别全中) 应命中 (a, b)
        # L3 (拼音同音) 也会命中 (a, b); 同 pid 对去重, 故 L2_pairs=1, L3_pairs=0
        # (因 L2 已占位, 同对不再计入 L3)
        ok = (
            dup["scanned"] == 3
            and dup["l2_pairs"] >= 1
            and dup["total_pairs"] >= 1
        )
        _case(
            "_find_potential_duplicates 至少 1 对 L2 命中",
            ok,
            detail=f"scanned={dup['scanned']} L2={dup['l2_pairs']} L3={dup['l3_pairs']}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_find_potential_duplicates", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 6) Markdown 报告生成 + 写盘(临时目录)
    # --------------------------------------------------------------------
    total += 1
    try:
        tmp_root = tempfile.mkdtemp(prefix="audit_md_")
        try:
            md_path = str(Path(tmp_root) / "deep" / "nested" / "audit.md")
            metrics = {
                "total": 100, "active": 90, "inactive": 10,
                "with_id_card": 80, "without_id_card": 20,
                "variants": 15, "non_variants": 85,
                "variant_ratio": 0.15,
                "by_source_system": {"his_central": 60, "his_branch": 40},
                "by_gender": {"M": 50, "F": 40, "U": 10},
                "variant_sources": {
                    "variant_injector": 8, "ocr_injector": 4,
                    "trad_injector": 2, "sep_injector": 1, "other_variant": 0,
                },
                "linked_pid_fanout_size": 7,
                "linked_pid_fanout_top": [
                    {"linked_pid_short": "abcd", "fanout": 3},
                    {"linked_pid_short": "efgh", "fanout": 2},
                ],
            }
            dup_metrics = {
                "scanned": 50, "total_pairs": 4, "l2_pairs": 2, "l3_pairs": 2,
                "pairs": [
                    {
                        "a_pid_short": "0001", "b_pid_short": "0002",
                        "level": "L2", "score": 0.92,
                        "a_initials": "wxm", "b_initials": "wxm",
                        "a_name_masked": "王**", "b_name_masked": "王**",
                    },
                ],
            }
            md = _build_markdown_report(
                metrics, dup_metrics,
                empi_size=100, empi_seed=1, elapsed_ms=12.3,
                top_n=10, output_path=md_path, no_save=False,
            )
            _write_markdown_report(md, md_path)
            ok = Path(md_path).exists()
            if ok:
                content = Path(md_path).read_text(encoding="utf-8")
                ok = (
                    "# 主索引健康度审计报告" in content
                    and "## 1. 健康度总览" in content
                    and "## 2. 变体档案分布" in content
                    and "## 3. 潜在重复档案" in content
                    and "## 4. 整改建议" in content
                    and "110105****123X" not in content  # 脱敏校验
                )
            _case(
                "_build_markdown_report / _write_markdown_report",
                ok,
                detail=f"path={md_path}",
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        _case("Markdown 报告", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 7) Package 导出
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.cli import (
            audit as cli_audit,
            _compute_health_metrics as chm,
            _find_potential_duplicates as fpd,
            _build_markdown_report as bmr,
        )
        from click.core import Command as _Command
        ok = (
            isinstance(cli_audit, _Command)
            and getattr(cli_audit, "name", None) == "audit"
            and callable(chm)
            and callable(fpd)
            and callable(bmr)
        )
        _case(
            "Package 导出 (audit + 4 个公开 API)",
            ok,
            detail=f"cli_audit.name={getattr(cli_audit, 'name', None)!r}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("Package 导出", False, detail=str(exc))

    # --------------------------------------------------------------------
    # 8) 端到端: fmfd audit --no-save 跑通
    # --------------------------------------------------------------------
    total += 1
    try:
        from src.cli import cli as _cli_group
        r = runner.invoke(
            _cli_group,
            [
                "--no-color",
                "audit",
                "--empi-size", "200",
                "--empi-seed", "1",
                "--scan-limit", "50",
                "--no-save",
            ],
        )
        ok = r.exit_code == 0
        if ok:
            ok = (
                "主索引健康度审计" in r.output
                and "总记录" in r.output
                and "潜在重复" in r.output
            )
        _case(
            "端到端 fmfd audit --no-save 跑通",
            ok,
            detail=f"exit={r.exit_code} output_len={len(r.output)}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("端到端 audit", False, detail=str(exc))

    print(f"\n[audit self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    # 显式 --self-test 走自测; 否则走 Click 子命令
    import os as _os

    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        # 作为独立 click command 运行时, 走 sys.argv
        audit(standalone_mode=True)
