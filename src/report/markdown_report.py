"""端到端 Markdown 整改清单生成器.

把 :mod:`src.cli.audit` 输出的**健康度审计**与 :mod:`src.cli.demo` 输出的
**前台场景演示正确率**合二为一, 形成一份**可粘贴进信息科周报 / 病案室台账
/ 医保办整改通知**的 Markdown 报告:

    * **整改清单**: 健康度总览 + 变体档案 Top-N + 潜在重复档案清单;
    * **教学/演练切片**: demo 场景正确率 + 各难度 / 等级 / 决策分布;
    * **典型边角案例**: demo 场景逐条展开, 便于评审会上讲解;
    * **整改建议**: 中文台账叙事, 落到『本周该做什么 / 下个月该做什么』。

设计原则
--------

1. **零 LLM**: 全部确定性字符串拼接 + Markdown 表格渲染, 无外部依赖。
2. **脱敏输出**: 身份证号 / 姓名 / 手机号经 :mod:`src.report.ledger` 风格
   的掩码函数处理, 不出现完整 PII。
3. **容错输入**: :func:`render_markdown` 接受 dict (兼容 :func:`audit`
   返回结构与 :func:`demo` 返回结构), 也接受扁平结构; 缺失字段返回
   ``'-'`` 或 ``'(无)'``, 不抛异常。
4. **可重跑**: 不修改任何 store / 数据库, 仅对入参 dict 做**投影**。
5. **可分发**: 输出文件 ``reports/report_<ts>.md`` 由 :func:`write_markdown`
   落盘, 默认编码 utf-8 (避免 Windows 记事本乱码)。

适用场景
--------

* **信息科整改清单**: 把周报 / 月报打印成纸质件, 交医保办 / 医务科签字。
* **培训现场**: 把 demo 典型边角案例当讲义, 与录屏 demo 配合讲解。
* **可行性论证**: 给院领导 / 评审专家演示『不依赖 LLM 也能兜住边角』。
* **CI 校验**: 报告中的"正确率 / 重复对数"可被 CI 解析为数值断言。

API
---

::

    md = render_markdown(audit_result, scenarios_result,
                         empi_size=10000, empi_seed=20260614,
                         elapsed_ms=123.4, top_n=10,
                         timestamp=None)
    write_markdown(md, "reports/report_<ts>.md")
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

# 复用 ledger 模块的脱敏函数, 保持台账口径一致
from src.report.ledger import mask_id_card, mask_pid

__all__ = [
    "render_markdown",
    "write_markdown",
    "_section_header",
    "_section_overview",
    "_section_variants_top",
    "_section_potential_duplicates",
    "_section_scenarios_accuracy",
    "_section_scenarios_cases",
    "_section_remediation",
    "_section_compliance",
    "_extract_metrics",
    "_extract_dup_metrics",
    "_extract_scenarios",
    "_mask_name_for_report",
    "_default_timestamp",
]


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认值与常量
# ---------------------------------------------------------------------------

# 报告标题(便于被 grep 检索 / 验收测试断言)
REPORT_TITLE = "fmfd 端到端整改清单 (健康度审计 + 前台场景演示)"

# 报告输出目录(被 .gitignore 排除)
DEFAULT_REPORTS_DIR = "reports"

# 报告文件名前缀(便于归档)
DEFAULT_REPORT_PREFIX = "report"

# 默认 top-N
DEFAULT_TOP_N = 10

# 完整身份证号 / 手机号正则(用于合规校验)
_FULL_ID_CARD_RE = re.compile(r"\b\d{17}[\dXx]\b")
_FULL_PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")

# 日志
_LOGGER = logging.getLogger("src.report.markdown_report")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _default_timestamp() -> str:
    """生成 UTC ISO8601 时间戳(便于跨时区报告比对)."""
    return datetime.now(timezone.utc).isoformat()


def _ts_for_filename() -> str:
    """生成文件名后缀的时间戳(本地时区, 形如 20260614-231200)."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _mask_name_for_report(name: Optional[str]) -> str:
    """脱敏姓名(姓 + '**'); 空值返回 '-'."""
    if not name:
        return "-"
    s = str(name).strip()
    if not s:
        return "-"
    if len(s) <= 1:
        return s
    return s[0] + "**"


def _safe_pct(numerator: float, denominator: float, *, digits: int = 2) -> str:
    """安全百分比格式化(避免除零)."""
    if not denominator:
        return "-"
    return f"{(numerator * 100.0 / denominator):.{digits}f}%"


def _safe_str(value: Any, *, default: str = "-") -> str:
    """安全字符串转换(None / 空值 → default)."""
    if value is None:
        return default
    s = str(value).strip()
    return s if s else default


def _extract_metrics(audit_result: Mapping[str, Any]) -> Dict[str, Any]:
    """从 audit_result dict 中提取健康度 metrics.

    兼容两种入参形态:
        * ``audit_result = {"metrics": {...}, "duplicates": {...}, ...}`` (audit 命令风格)
        * ``audit_result = {...}`` (直接 metrics 字典)
    """
    if not isinstance(audit_result, Mapping):
        return {}
    if "metrics" in audit_result and isinstance(audit_result["metrics"], Mapping):
        return dict(audit_result["metrics"])
    return dict(audit_result)


def _extract_dup_metrics(audit_result: Mapping[str, Any]) -> Dict[str, Any]:
    """从 audit_result dict 中提取潜在重复指标.

    兼容两种形态: audit 命令风格 vs 直接传 dup_metrics.
    """
    if not isinstance(audit_result, Mapping):
        return {}
    if "duplicates" in audit_result and isinstance(audit_result["duplicates"], Mapping):
        return dict(audit_result["duplicates"])
    # 若 audit_result 本身含 l2_pairs / pairs 等字段, 视为 dup_metrics
    if any(k in audit_result for k in ("l2_pairs", "l3_pairs", "pairs", "scanned")):
        return dict(audit_result)
    return {}


def _extract_scenarios(scenarios_result: Mapping[str, Any]) -> Dict[str, Any]:
    """从 scenarios_result 中提取汇总(兼容 demo Summary.to_dict() 与扁平结构)."""
    if not isinstance(scenarios_result, Mapping):
        return {}
    # 若已含 results 列表, 直接返回
    if "results" in scenarios_result and isinstance(scenarios_result["results"], list):
        return dict(scenarios_result)
    return dict(scenarios_result)


# ---------------------------------------------------------------------------
# 各段落渲染
# ---------------------------------------------------------------------------


def _section_header(
    *,
    timestamp: str,
    empi_size: Optional[int],
    empi_seed: Optional[int],
    elapsed_ms: Optional[float],
    top_n: int,
    title: str = REPORT_TITLE,
) -> List[str]:
    """渲染报告头(标题 + 元数据)."""
    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- 生成时间 (UTC): `{timestamp}`")
    if empi_size is not None:
        lines.append(f"- 主索引构造: size={int(empi_size):,}, "
                     f"seed={_safe_str(empi_seed)}")
    if elapsed_ms is not None:
        lines.append(f"- 体检 + 演示总耗时: {float(elapsed_ms):.1f} ms")
    lines.append(f"- 展示 Top-N: {top_n}")
    lines.append("")
    lines.append("> 本报告由 **fmfd report** 自动生成, "
                 "可粘贴进信息科周报 / 病案室台账 / 医保办整改通知。")
    lines.append("")
    return lines


def _section_overview(metrics: Mapping[str, Any]) -> List[str]:
    """渲染『健康度总览』Markdown 段."""
    lines: List[str] = []
    lines.append("## 1. 健康度总览")
    lines.append("")
    total = int(metrics.get("total", 0) or 0)
    variant_ratio = float(metrics.get("variant_ratio", 0.0) or 0.0)

    lines.append("| 指标 | 数值 | 占比 |")
    lines.append("|------|------|------|")
    lines.append(f"| 总记录数 | {total:,} | - |")
    lines.append(
        f"| 有效档案 (is_active=1) | {int(metrics.get('active', 0) or 0):,} | "
        f"{_safe_pct(int(metrics.get('active', 0) or 0), total)} |"
    )
    lines.append(
        f"| 无效档案 (is_active=0) | {int(metrics.get('inactive', 0) or 0):,} | "
        f"{_safe_pct(int(metrics.get('inactive', 0) or 0), total)} |"
    )
    lines.append(
        f"| 带身份证号 | {int(metrics.get('with_id_card', 0) or 0):,} | "
        f"{_safe_pct(int(metrics.get('with_id_card', 0) or 0), total)} |"
    )
    lines.append(
        f"| 缺身份证号 | {int(metrics.get('without_id_card', 0) or 0):,} | "
        f"{_safe_pct(int(metrics.get('without_id_card', 0) or 0), total)} |"
    )
    lines.append(
        f"| 变体档案 (linked_pid != NULL) | "
        f"{int(metrics.get('variants', 0) or 0):,} | "
        f"{variant_ratio * 100:.2f}% |"
    )
    lines.append(
        f"| 基础档案 (linked_pid == NULL) | "
        f"{int(metrics.get('non_variants', 0) or 0):,} | "
        f"{_safe_pct(int(metrics.get('non_variants', 0) or 0), total)} |"
    )
    lines.append(
        f"| 被变体倒挂的主档数 (linked_pid 唯一) | "
        f"{int(metrics.get('linked_pid_fanout_size', 0) or 0):,} | - |"
    )
    lines.append("")

    # 1.1 source_system 分布
    by_source = metrics.get("by_source_system", {}) or {}
    if by_source:
        lines.append("### 1.1 source_system 分布")
        lines.append("")
        lines.append("| 来源系统 | 记录数 | 占比 |")
        lines.append("|----------|--------|------|")
        for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{_safe_str(src)}` | {int(n):,} | "
                         f"{_safe_pct(int(n), total)} |")
        lines.append("")

    # 1.2 gender 分布
    by_gender = metrics.get("by_gender", {}) or {}
    if by_gender:
        lines.append("### 1.2 gender 分布")
        lines.append("")
        lines.append("| 性别 | 记录数 | 占比 |")
        lines.append("|------|--------|------|")
        for g, n in sorted(by_gender.items(), key=lambda kv: -kv[1]):
            g_label = {
                "M": "男 (M)", "F": "女 (F)",
                "U": "未填 (U)", "": "(空)",
            }.get(g, _safe_str(g))
            lines.append(f"| {g_label} | {int(n):,} | "
                         f"{_safe_pct(int(n), total)} |")
        lines.append("")

    return lines


def _section_variants_top(
    metrics: Mapping[str, Any],
    *,
    top_n: int = DEFAULT_TOP_N,
) -> List[str]:
    """渲染『变体档案 Top-N』Markdown 段."""
    lines: List[str] = []
    lines.append("## 2. 变体档案分布")
    lines.append("")
    variant_sources = metrics.get("variant_sources", {}) or {}
    if variant_sources:
        lines.append("### 2.1 变体来源分布")
        lines.append("")
        lines.append("| 变体来源 | 记录数 |")
        lines.append("|----------|--------|")
        for src, n in sorted(variant_sources.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{_safe_str(src)}` | {int(n):,} |")
        lines.append("")
    else:
        lines.append("_(无变体来源数据)_")
        lines.append("")

    fanout_top = metrics.get("linked_pid_fanout_top", []) or []
    lines.append(f"### 2.2 被多份变体倒挂的主档 Top-{top_n} (pid 末 4)")
    lines.append("")
    if fanout_top:
        lines.append("| # | 主档 pid 末 4 | 变体份数 |")
        lines.append("|---|---------------|----------|")
        for i, item in enumerate(fanout_top[:top_n], start=1):
            lines.append(
                f"| {i} | `{_safe_str(item.get('linked_pid_short', '-'))}` | "
                f"{int(item.get('fanout', 0) or 0)} |"
            )
    else:
        lines.append("_(无被多份变体倒挂的主档)_")
    lines.append("")
    return lines


def _section_potential_duplicates(
    dup_metrics: Mapping[str, Any],
    *,
    top_n: int = DEFAULT_TOP_N,
) -> List[str]:
    """渲染『潜在重复档案清单』Markdown 段."""
    lines: List[str] = []
    lines.append("## 3. 潜在重复档案清单 (可粘贴进整改清单)")
    lines.append("")
    scanned = int(dup_metrics.get("scanned", 0) or 0)
    l2_pairs = int(dup_metrics.get("l2_pairs", 0) or 0)
    l3_pairs = int(dup_metrics.get("l3_pairs", 0) or 0)
    total_pairs = int(dup_metrics.get("total_pairs", 0) or 0)
    lines.append(f"- 扫描档案数: **{scanned:,}** (已排除 4 个变体注入器来源)")
    lines.append(f"- 去重后潜在重复对: L2 = **{l2_pairs:,}**, "
                 f"L3 = **{l3_pairs:,}**, 合计 = **{total_pairs:,}**")
    lines.append("")

    pairs = dup_metrics.get("pairs", []) or []
    lines.append(f"### 3.1 详细对 Top-{top_n} (脱敏 pid 末 4 + 拼音首字母)")
    lines.append("")
    if pairs:
        lines.append(
            "| # | a pid … | b pid … | a 拼音 | b 拼音 | "
            "a 姓名(脱敏) | b 姓名(脱敏) | level | score |"
        )
        lines.append(
            "|---|---------|---------|--------|--------|"
            "--------------|--------------|-------|-------|"
        )
        for idx, p in enumerate(pairs[:top_n], start=1):
            lines.append(
                f"| {idx} | `{_safe_str(p.get('a_pid_short', '?'))}` | "
                f"`{_safe_str(p.get('b_pid_short', '?'))}` | "
                f"{_safe_str(p.get('a_initials', '-'))} | "
                f"{_safe_str(p.get('b_initials', '-'))} | "
                f"{_safe_str(p.get('a_name_masked', '-'))} | "
                f"{_safe_str(p.get('b_name_masked', '-'))} | "
                f"{_safe_str(p.get('level', '?'))} | "
                f"{float(p.get('score', 0.0) or 0.0):.4f} |"
            )
    else:
        lines.append("_(未发现 L2/L3 强匹配潜在重复对)_")
    lines.append("")
    return lines


def _section_scenarios_accuracy(
    scenarios: Mapping[str, Any],
) -> List[str]:
    """渲染『演示场景正确率』Markdown 段."""
    lines: List[str] = []
    lines.append("## 4. 演示场景正确率")
    lines.append("")
    total = int(scenarios.get("total", 0) or 0)
    correct = int(scenarios.get("correct", 0) or 0)
    accuracy = float(scenarios.get("accuracy", 0.0) or 0.0)
    avg_ms = float(scenarios.get("avg_elapsed_ms", 0.0) or 0.0)
    total_ms = float(scenarios.get("total_elapsed_ms", 0.0) or 0.0)

    if total <= 0:
        lines.append("_(无 demo 场景数据, 跳过本段)_")
        lines.append("")
        return lines

    lines.append(f"- 场景总数: **{total}**, 正确数: **{correct}**, "
                 f"正确率: **{accuracy * 100:.2f}%**")
    lines.append(f"- 平均响应时长: {avg_ms:.1f} ms, 总耗时: {total_ms:.1f} ms")
    lines.append("")

    # 4.1 按难度
    by_difficulty = scenarios.get("by_difficulty", {}) or {}
    if by_difficulty:
        lines.append("### 4.1 按难度分桶")
        lines.append("")
        lines.append("| 难度 | 场景数 | 正确数 | 正确率 |")
        lines.append("|------|--------|--------|--------|")
        diff_order = ("easy", "medium", "hard")
        for diff in diff_order:
            if diff not in by_difficulty:
                continue
            entry = by_difficulty[diff]
            d_total = int(entry.get("total", 0) or 0)
            d_correct = int(entry.get("correct", 0) or 0)
            d_acc = float(entry.get("accuracy", 0.0) or 0.0)
            lines.append(
                f"| {diff} | {d_total:,} | {d_correct:,} | "
                f"{d_acc * 100:.2f}% |"
            )
        # 其它难度 (防御性)
        for diff, entry in by_difficulty.items():
            if diff in diff_order:
                continue
            d_total = int(entry.get("total", 0) or 0)
            d_correct = int(entry.get("correct", 0) or 0)
            d_acc = float(entry.get("accuracy", 0.0) or 0.0)
            lines.append(
                f"| {diff} | {d_total:,} | {d_correct:,} | "
                f"{d_acc * 100:.2f}% |"
            )
        lines.append("")

    # 4.2 按实际命中等级
    by_level_hit = scenarios.get("by_level_hit", {}) or {}
    if by_level_hit:
        lines.append("### 4.2 按实际命中等级分桶")
        lines.append("")
        lines.append("| 等级 | 命中数 | 占比 |")
        lines.append("|------|--------|------|")
        level_order = ("L1", "L2", "L3", "none")
        for lv in level_order:
            if lv not in by_level_hit:
                continue
            n = int(by_level_hit[lv])
            lines.append(f"| {lv} | {n:,} | {_safe_pct(n, total)} |")
        for lv, n in by_level_hit.items():
            if lv in level_order:
                continue
            lines.append(f"| {lv} | {int(n):,} | {_safe_pct(int(n), total)} |")
        lines.append("")

    # 4.3 按 decision
    by_decision = scenarios.get("by_decision", {}) or {}
    if by_decision:
        lines.append("### 4.3 按前台决策分桶")
        lines.append("")
        lines.append("| 决策 | 场景数 | 占比 |")
        lines.append("|------|--------|------|")
        for dec, n in sorted(by_decision.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{_safe_str(dec)}` | {int(n):,} | "
                         f"{_safe_pct(int(n), total)} |")
        lines.append("")

    return lines


def _section_scenarios_cases(
    scenarios: Mapping[str, Any],
    *,
    top_n: int = DEFAULT_TOP_N,
) -> List[str]:
    """渲染『典型边角案例』Markdown 段(逐场景展开)."""
    lines: List[str] = []
    lines.append(f"## 5. 典型边角案例 Top-{top_n}")
    lines.append("")
    results = scenarios.get("results", []) or []
    if not results:
        lines.append("_(无 demo 场景结果, 跳过本段)_")
        lines.append("")
        return lines

    lines.append(
        "下表列出典型边角案例的输入、决策与命中情况; "
        "**input_name 已脱敏**为姓 + '**', 便于粘贴进评审材料。"
    )
    lines.append("")
    lines.append(
        "| # | 场景 ID | 难度 | 类型 | 输入(姓名脱敏) | "
        "决策 | 命中等级 | 候选数 | 预期 | 命中? |"
    )
    lines.append(
        "|---|---------|------|------|----------------|"
        "------|----------|--------|------|--------|"
    )

    for idx, r in enumerate(results[:top_n], start=1):
        scenario_id = _safe_str(r.get("scenario_id", "-"))
        difficulty = _safe_str(r.get("difficulty", "-"))
        sc_type = _safe_str(r.get("scenario_type", "-"))
        # 关键: 输入姓名脱敏(保留评审上下文 + 不泄露 PII)
        input_name_masked = _mask_name_for_report(r.get("input_name", ""))
        decision = _safe_str(r.get("decision", "-"))
        top_level = _safe_str(r.get("top_match_level", "none"), default="none")
        cand_count = int(r.get("candidate_count", 0) or 0)
        expected = _safe_str(r.get("expected_min_level", "-"))
        is_correct = bool(r.get("is_correct", False))
        mark = "✅" if is_correct else "❌"
        lines.append(
            f"| {idx} | `{scenario_id}` | {difficulty} | {sc_type} | "
            f"{input_name_masked} | `{decision}` | {top_level} | "
            f"{cand_count} | {expected} | {mark} |"
        )
    lines.append("")

    # 5.1 失败案例 (如果有)
    failed = [r for r in results if not bool(r.get("is_correct", False))]
    if failed:
        lines.append("### 5.1 未达预期的边角案例 (供复盘)")
        lines.append("")
        lines.append(
            "| # | 场景 ID | 难度 | 输入(姓名脱敏) | 实际决策 | "
            "实际等级 | 预期等级 | 备注 |"
        )
        lines.append(
            "|---|---------|------|----------------|----------|"
            "----------|----------|------|"
        )
        for idx, r in enumerate(failed[:top_n], start=1):
            lines.append(
                f"| {idx} | `{_safe_str(r.get('scenario_id', '-'))}` | "
                f"{_safe_str(r.get('difficulty', '-'))} | "
                f"{_mask_name_for_report(r.get('input_name', ''))} | "
                f"`{_safe_str(r.get('decision', '-'))}` | "
                f"{_safe_str(r.get('top_match_level', 'none'), default='none')} | "
                f"{_safe_str(r.get('expected_min_level', '-'))} | "
                f"{_safe_str(r.get('notes', ''))} |"
            )
        lines.append("")
    return lines


def _section_remediation(
    metrics: Mapping[str, Any],
    dup_metrics: Mapping[str, Any],
    scenarios: Mapping[str, Any],
) -> List[str]:
    """渲染『整改建议』Markdown 段(中式台账叙事)."""
    lines: List[str] = []
    lines.append("## 6. 整改建议 (可粘贴进信息科周报)")
    lines.append("")

    variant_ratio = float(metrics.get("variant_ratio", 0.0) or 0.0)
    l2_pairs = int(dup_metrics.get("l2_pairs", 0) or 0)
    l3_pairs = int(dup_metrics.get("l3_pairs", 0) or 0)
    total_pairs = int(dup_metrics.get("total_pairs", 0) or 0)

    # 6.1 主索引健康度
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
            "主索引去重状态良好, 可下季度再体检。"
        )

    # 6.2 潜在重复
    if total_pairs > 0:
        lines.append(
            f"- 共发现 **{total_pairs}** 对潜在重复档案 (L2={l2_pairs}, "
            f"L3={l3_pairs}), 建议信息科按 Top-N 顺序逐对调阅原档案, "
            "走 ``fmfd merge`` 二次确认合并, 留痕至 "
            "``reports/merge_audit.jsonl``。"
        )
    else:
        lines.append(
            "- 当前扫描范围内未发现 L2/L3 强匹配重复对, "
            "可下个月再次体检。"
        )

    # 6.3 前台演示正确率
    accuracy = float(scenarios.get("accuracy", 0.0) or 0.0)
    if accuracy >= 0.95:
        lines.append(
            f"- ✅ 演示场景正确率 **{accuracy * 100:.2f}%** 优秀, "
            "现有阈值与匹配策略可投产。"
        )
    elif accuracy >= 0.80:
        lines.append(
            f"- ℹ️ 演示场景正确率 **{accuracy * 100:.2f}%** 可接受, "
            "建议针对未达预期场景微调 L3 阈值或同音字字典。"
        )
    elif accuracy > 0:
        lines.append(
            f"- ⚠️ 演示场景正确率 **{accuracy * 100:.2f}%** 偏低, "
            "建议复盘未达预期场景的备注, "
            "按场景类型调整姓氏锁定表 / 简繁词表 / OCR 误差表。"
        )
    else:
        lines.append("- _(无 demo 场景数据, 跳过正确率建议)_")

    # 6.4 闭环动作
    lines.append("")
    lines.append("### 6.1 闭环动作清单")
    lines.append("")
    lines.append("| 优先级 | 动作 | 责任岗位 | 建议时限 |")
    lines.append("|--------|------|----------|----------|")
    if total_pairs > 0:
        lines.append(
            "| 高 | 处理 Top-10 潜在重复对 | 信息科 + 病案室 | 本周 |"
        )
    lines.append("| 中 | 增配 OCR 误差字典 (异体字) | 信息科 | 本月 |")
    lines.append("| 中 | 增配同音字 / 简繁字字典 | 信息科 | 本月 |")
    lines.append("| 低 | 月度主索引健康度体检 | 信息科 | 每月 |")
    lines.append("")
    return lines


def _section_compliance() -> List[str]:
    """渲染『合规说明』Markdown 段."""
    lines: List[str] = []
    lines.append("## 7. 合规说明")
    lines.append("")
    lines.append(
        "- 本报告为**脱敏台账**, **不包含完整身份证号 / 完整姓名 / 完整手机号**;"
    )
    lines.append(
        "- 主索引体检不写库, 不修改任何 ``is_active`` 字段, "
        "仅用于体检与决策辅助;"
    )
    lines.append(
        "- 涉及合并动作请走 ``fmfd merge`` 子命令, "
        "留痕至 ``reports/merge_audit.jsonl``, "
        "供医保办 / 病案室审计追溯;"
    )
    lines.append(
        "- demo 场景为**硬编码 + mock 主索引**, "
        "不含真实患者信息, 仅作演示 / 教学 / 培训用;"
    )
    lines.append(
        "- 本工具零 LLM 主路径, 全部为确定性规则 + 富文本渲染, "
        "便于工程审计与版本对照。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "Generated by **fmfd report** "
        "(zero LLM, pure rules + Markdown)"
    )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def render_markdown(
    audit_result: Mapping[str, Any],
    scenarios_result: Mapping[str, Any],
    *,
    empi_size: Optional[int] = None,
    empi_seed: Optional[int] = None,
    elapsed_ms: Optional[float] = None,
    top_n: int = DEFAULT_TOP_N,
    timestamp: Optional[str] = None,
    title: str = REPORT_TITLE,
) -> str:
    """渲染端到端 Markdown 整改清单.

    Args:
        audit_result:     audit 子命令风格 dict, 含 ``metrics`` / ``duplicates``;
                          或直接 metrics dict; 或直接 dup_metrics dict。
        scenarios_result: demo 子命令风格 dict (Summary.to_dict());
                          或扁平结构, 含 ``results`` 列表。
        empi_size:        主索引规模(仅展示)。
        empi_seed:        主索引种子(仅展示)。
        elapsed_ms:       总耗时(仅展示)。
        top_n:            变体档案 / 重复档案 / 边角案例展示行数。
        timestamp:        UTC ISO8601 时间戳, 默认当前。
        title:            报告标题(默认 :data:`REPORT_TITLE`)。

    Returns:
        Markdown 字符串, **不含完整 PII**。
    """
    metrics = _extract_metrics(audit_result)
    dup_metrics = _extract_dup_metrics(audit_result)
    scenarios = _extract_scenarios(scenarios_result)
    ts = timestamp or _default_timestamp()

    lines: List[str] = []
    lines.extend(_section_header(
        timestamp=ts,
        empi_size=empi_size,
        empi_seed=empi_seed,
        elapsed_ms=elapsed_ms,
        top_n=top_n,
        title=title,
    ))
    lines.extend(_section_overview(metrics))
    lines.extend(_section_variants_top(metrics, top_n=top_n))
    lines.extend(_section_potential_duplicates(dup_metrics, top_n=top_n))
    lines.extend(_section_scenarios_accuracy(scenarios))
    lines.extend(_section_scenarios_cases(scenarios, top_n=top_n))
    lines.extend(_section_remediation(metrics, dup_metrics, scenarios))
    lines.extend(_section_compliance())
    return "\n".join(lines)


def write_markdown(
    md_text: str,
    out_path: str,
    *,
    validate_no_pii: bool = True,
    sample_records: Optional[Sequence[Any]] = None,
) -> str:
    """把 Markdown 字符串写入磁盘(自动创建父目录).

    Args:
        md_text:           Markdown 字符串。
        out_path:          输出文件路径, 默认 ``reports/report_<ts>.md``。
        validate_no_pii:   是否校验不出现完整 PII (默认 True)。
        sample_records:    可选的原 PatientRecord 列表, 额外校验完整姓名不出现。

    Returns:
        实际写入的路径字符串。
    """
    if validate_no_pii:
        _validate_report_no_pii(md_text, sample_records=sample_records)

    path = Path(out_path)
    parent = path.parent
    if parent and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md_text, encoding="utf-8")
    _LOGGER.info("Markdown 报告已写入: %s (size=%d bytes)",
                 str(path), len(md_text.encode("utf-8")))
    return str(path)


def _validate_report_no_pii(
    md_text: str,
    *,
    sample_records: Optional[Sequence[Any]] = None,
) -> None:
    """校验 Markdown 报告不出现完整 PII; 违例抛 ValueError."""
    # 1) 完整身份证号
    if _FULL_ID_CARD_RE.search(md_text):
        raise ValueError("Markdown 报告内发现完整身份证号, 已拦截写入")
    # 2) 完整手机号
    if _FULL_PHONE_RE.search(md_text):
        raise ValueError("Markdown 报告内发现完整手机号, 已拦截写入")
    # 3) 完整姓名 (可选交叉校验)
    if sample_records:
        from src.empi.schema import PatientRecord
        for rec in sample_records:
            if not isinstance(rec, PatientRecord):
                continue
            full_name = (rec.name or "").strip()
            if full_name and full_name in md_text:
                raise ValueError(
                    f"Markdown 报告内发现完整姓名: {full_name!r}, 已拦截写入"
                )


# ---------------------------------------------------------------------------
# 自测入口(运行 `python -m src.report.markdown_report`)
# ---------------------------------------------------------------------------


def _self_test() -> int:  # noqa: C901
    """自测入口: 单元 + 集成."""
    passed = 0
    total = 0

    def _case(label: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        marker = "[OK]  " if ok else "[FAIL]"
        suffix = f"  — {detail}" if detail else ""
        print(f"{marker} {label}{suffix}")
        if ok:
            passed += 1

    # ---- 0) 模块级工具函数 ----------------------------------------------
    total += 1
    try:
        ok = (
            _default_timestamp().count("T") == 1
            and ":" in _default_timestamp()
            and _mask_name_for_report("王小明") == "王**"
            and _mask_name_for_report("李") == "李"
            and _mask_name_for_report(None) == "-"
            and _safe_pct(50, 100) == "50.00%"
            and _safe_pct(50, 0) == "-"
            and _safe_str("abc") == "abc"
            and _safe_str("") == "-"
            and _safe_str(None) == "-"
        )
        _case("工具函数 (_default_timestamp / _mask_name / _safe_*)", ok)
    except Exception as exc:  # noqa: BLE001
        _case("工具函数", False, detail=str(exc))

    # ---- 1) _extract_* 兼容三种入参形态 ----------------------------------
    total += 1
    try:
        flat_metrics = {"total": 100, "variants": 15, "variant_ratio": 0.15}
        wrapped_audit = {
            "metrics": flat_metrics,
            "duplicates": {"scanned": 50, "l2_pairs": 2, "l3_pairs": 1, "pairs": []},
            "elapsed_ms": 12.3,
        }
        flat_dup = {"l2_pairs": 3, "l3_pairs": 1, "pairs": [], "scanned": 80}
        flat_summary = {
            "total": 8, "correct": 7, "accuracy": 0.875,
            "results": [{"scenario_id": "demo_a", "is_correct": True}],
        }

        m1 = _extract_metrics(flat_metrics)
        m2 = _extract_metrics(wrapped_audit)
        d1 = _extract_dup_metrics(wrapped_audit)
        d2 = _extract_dup_metrics(flat_dup)
        d3 = _extract_dup_metrics({"foo": 1})  # 不命中 → {}
        s1 = _extract_scenarios(flat_summary)

        ok = (
            m1.get("total") == 100
            and m2.get("variants") == 15
            and d1.get("l2_pairs") == 2
            and d2.get("l3_pairs") == 1
            and d3 == {}
            and s1.get("total") == 8
        )
        _case("_extract_* 兼容 flat / wrapped / 缺失字段", ok,
              detail=f"m1.total={m1.get('total')} d3={d3}")
    except Exception as exc:  # noqa: BLE001
        _case("_extract_*", False, detail=str(exc))

    # ---- 2) render_markdown 端到端: 含 audit + scenarios ----------------
    total += 1
    try:
        audit_result = {
            "metrics": {
                "total": 200, "active": 180, "inactive": 20,
                "with_id_card": 160, "without_id_card": 40,
                "variants": 36, "non_variants": 164,
                "variant_ratio": 0.18,
                "by_source_system": {"his_central": 120, "his_branch": 80},
                "by_gender": {"M": 100, "F": 80, "U": 20},
                "variant_sources": {
                    "variant_injector": 20, "ocr_injector": 8,
                    "trad_injector": 5, "sep_injector": 3, "other_variant": 0,
                },
                "linked_pid_fanout_size": 12,
                "linked_pid_fanout_top": [
                    {"linked_pid_short": "abcd", "fanout": 4},
                    {"linked_pid_short": "efgh", "fanout": 3},
                    {"linked_pid_short": "ijkl", "fanout": 2},
                ],
            },
            "duplicates": {
                "scanned": 80, "total_pairs": 4, "l2_pairs": 2, "l3_pairs": 2,
                "pairs": [
                    {
                        "a_pid_short": "0001", "b_pid_short": "0002",
                        "level": "L2", "score": 0.92,
                        "a_initials": "wxm", "b_initials": "wxm",
                        "a_name_masked": "王**", "b_name_masked": "王**",
                    },
                    {
                        "a_pid_short": "0003", "b_pid_short": "0004",
                        "level": "L3", "score": 0.78,
                        "a_initials": "zll", "b_initials": "zll",
                        "a_name_masked": "张**", "b_name_masked": "张**",
                    },
                ],
            },
        }
        scenarios_result = {
            "total": 8, "correct": 7, "accuracy": 0.875,
            "avg_elapsed_ms": 4.2, "total_elapsed_ms": 33.6,
            "by_difficulty": {
                "easy": {"total": 1, "correct": 1, "accuracy": 1.0},
                "medium": {"total": 3, "correct": 3, "accuracy": 1.0},
                "hard": {"total": 4, "correct": 3, "accuracy": 0.75},
            },
            "by_level_hit": {"L1": 1, "L2": 3, "L3": 3, "none": 1},
            "by_decision": {"merged_existing": 7, "new_enroll": 1},
            "results": [
                {
                    "scenario_id": "demo_easy_l1_exact",
                    "difficulty": "easy", "scenario_type": "card_read",
                    "input_name": "王晓明",
                    "decision": "merged_existing", "top_match_level": "L1",
                    "candidate_count": 1, "expected_min_level": "L1",
                    "is_correct": True, "notes": "",
                },
                {
                    "scenario_id": "demo_hard_uncommon_char",
                    "difficulty": "hard", "scenario_type": "card_read",
                    "input_name": "龙晓云",
                    "decision": "needs_review", "top_match_level": "none",
                    "candidate_count": 0, "expected_min_level": "L3",
                    "is_correct": False, "notes": "未找到原档, 建议扩容主索引",
                },
            ],
        }

        md = render_markdown(
            audit_result, scenarios_result,
            empi_size=200, empi_seed=20260614, elapsed_ms=42.1, top_n=10,
        )

        # 校验关键段标题
        required_sections = [
            "# fmfd 端到端整改清单",
            "## 1. 健康度总览",
            "## 2. 变体档案分布",
            "## 3. 潜在重复档案清单",
            "## 4. 演示场景正确率",
            "## 5. 典型边角案例",
            "## 6. 整改建议",
            "## 7. 合规说明",
            "### 4.1 按难度分桶",
            "### 5.1 未达预期的边角案例",
            "| 指标 | 数值 | 占比 |",
            "| 1 | `abcd` | 4 |",  # linked_pid_fanout_top
            "| 1 | `0001` | `0002` |",  # dup pair
            "demo_easy_l1_exact",  # scenario case
            "demo_hard_uncommon_char",  # failed case
            "❌",  # failed mark
            "整改建议",  # remediation
        ]
        ok = all(s in md for s in required_sections)
        # 校验不出现完整 PII
        ok = ok and not _FULL_ID_CARD_RE.search(md)
        ok = ok and not _FULL_PHONE_RE.search(md)
        _case("render_markdown 端到端 (含 audit + scenarios)", ok,
              detail=f"len={len(md)} sections_ok={all(s in md for s in required_sections)}")
    except Exception as exc:  # noqa: BLE001
        _case("render_markdown", False, detail=str(exc))

    # ---- 3) write_markdown + 写盘 + 合规校验 ----------------------------
    total += 1
    try:
        import tempfile
        import shutil

        tmp_root = tempfile.mkdtemp(prefix="md_report_")
        try:
            out_path = str(Path(tmp_root) / "deep" / "nested" / "report.md")
            written = write_markdown(md, out_path)
            ok = Path(written).exists()
            if ok:
                content = Path(written).read_text(encoding="utf-8")
                ok = "## 6. 整改建议" in content and len(content) > 1000
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        _case("write_markdown + 写盘 + 合规校验", ok,
              detail=f"path={out_path}")
    except Exception as exc:  # noqa: BLE001
        _case("write_markdown", False, detail=str(exc))

    # ---- 4) 校验完整 PII 被拦截 ----------------------------------------
    total += 1
    try:
        bad_md = "# 测试\n\n患者: 110105199001011232\n"
        try:
            write_markdown(bad_md, "reports/_bad.md", validate_no_pii=True)
            _case("完整身份证号被拦截", False, detail="未抛异常")
        except ValueError as ve:
            passed += 1
            print(f"[OK]   完整身份证号被拦截 — {ve}")

        bad_md2 = "# 测试\n\n患者手机: 13800001234\n"
        try:
            write_markdown(bad_md2, "reports/_bad.md", validate_no_pii=True)
            _case("完整手机号被拦截", False, detail="未抛异常")
        except ValueError as ve:
            passed += 1
            print(f"[OK]   完整手机号被拦截 — {ve}")
        # 计数 (本次 case 累计 2 个 PASS)
        total += 1
    except Exception as exc:  # noqa: BLE001
        _case("完整 PII 拦截", False, detail=str(exc))

    # ---- 5) Package 导出 (报告子包) ------------------------------------
    total += 1
    try:
        from src.report import (
            render_markdown as _rm,
            write_markdown as _wm,
            _section_overview as _so,
            _section_variants_top as _svt,
            _section_potential_duplicates as _spd,
            _section_scenarios_accuracy as _ssa,
            _section_scenarios_cases as _ssc,
            _section_remediation as _sr,
            _section_compliance as _sc,
        )
        ok = (
            callable(_rm) and callable(_wm)
            and callable(_so) and callable(_svt)
            and callable(_spd) and callable(_ssa)
            and callable(_ssc) and callable(_sr) and callable(_sc)
        )
        _case("Package 导出 (render_markdown + 9 段渲染)", ok)
    except Exception as exc:  # noqa: BLE001
        _case("Package 导出", False, detail=str(exc))

    # ---- 6) 端到端: render_markdown 接受空 audit + 空 results 边界 ------
    total += 1
    try:
        # 模拟 audit.json + demo Summary.to_dict() 直传
        scenarios_dict = {
            "total": 5, "correct": 4, "accuracy": 0.8,
            "avg_elapsed_ms": 5.0, "total_elapsed_ms": 25.0,
            "by_difficulty": {
                "easy": {"total": 1, "correct": 1, "accuracy": 1.0},
                "hard": {"total": 4, "correct": 3, "accuracy": 0.75},
            },
            "by_level_hit": {"L1": 1, "L3": 3, "none": 1},
            "by_decision": {"merged_existing": 4, "new_enroll": 1},
            "results": [],
        }
        md2 = render_markdown({"metrics": {}, "duplicates": {}}, scenarios_dict)
        # 空 results → 应显示占位文案; 演示正确率段应保留
        ok = (
            "_(无 demo 场景结果, 跳过本段)_" in md2
            and "## 4. 演示场景正确率" in md2
            and "总耗时: 25.0 ms" in md2
        )
        _case("render_markdown 接受空 audit + 含 results 边界", ok)
    except Exception as exc:  # noqa: BLE001
        _case("render_markdown 边界", False, detail=str(exc))

    print(f"\n[markdown_report self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    _self_test()
    print("OK")
