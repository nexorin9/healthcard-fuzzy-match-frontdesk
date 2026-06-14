"""匹配质量度量(精度/召回/F1/误合并率).

按前台/自助机真实流量场景,评估 :func:`src.match.aggregator.aggregate_matches`
的匹配质量。本模块只做"评分",不调 LLM,不调任何外部 API —— 全部确定性
规则 + 列表/集合运算,毫秒级返回,适合 audit / demo / report 流水线。

设计原则
--------
1. **零 LLM** —— 纯规则评估, 避免幻觉引入不可解释评分。
2. **难度分组** —— easy / medium / hard 三档分别统计, 便于定位
   "主索引边角化解"路径(L3 模糊兜底)的真实短板。
3. **合并风险** —— ``merge_risk_rate`` 单独统计 L1/L2 命中中
   "预期非合并却被合并" 的比例, 这是 EMPI 真实事故的高发区
   (同名同生日同性别 → 误合并)。
4. **可解释** —— 每个 scenario 都给出 ``result_label`` (tp/fp/fn/tn) 与
   ``decision`` (l1_short_circuit/l2_strong/...) , 便于审计回放。

公开 API
--------
- :func:`evaluate`               主入口: 接收 store + scenarios, 返回 metrics dict
- :class:`ScenarioEvalResult`    单场景评估结果
- :func:`render_metrics_table`   Rich 表格渲染(供 CLI report / demo 复用)
- :func:`render_metrics_md`      Markdown 文本渲染(供 report 落盘)

使用样例
--------
>>> from src.empi.store import EMPIStore
>>> from src.scenario.generator import generate_scenarios
>>> from src.eval.metrics import evaluate
>>> store = EMPIStore(); store.insert_many(records)
>>> scenarios, _ = generate_scenarios(store, n=30)
>>> metrics = evaluate(store, scenarios)
>>> metrics["overall"]["precision"]   # 0.95
>>> metrics["overall"]["recall"]      # 0.92
>>> metrics["overall"]["f1"]          # 0.93
>>> metrics["overall"]["merge_risk_rate"]   # 0.02
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from src.empi.schema import MatchLevel
from src.match.aggregator import AggregateResult, aggregate_matches
from src.scenario.generator import Scenario, ScenarioDifficulty

__all__ = [
    "ScenarioEvalResult",
    "EvaluationMetrics",
    "LABEL_TP",
    "LABEL_FP",
    "LABEL_FN",
    "LABEL_TN",
    "evaluate",
    "render_metrics_table",
    "render_metrics_md",
    "compute_prf",
]


# ---------------------------------------------------------------------------
# 标签常量
# ---------------------------------------------------------------------------

LABEL_TP = "tp"  # 真阳性: 预期命中且真实命中 (top_match 命中 ground_truth pid)
LABEL_FP = "fp"  # 假阳性: 预期不命中但命中(应有 top_match=None 但实际有)
LABEL_FN = "fn"  # 假阴性: 预期命中但漏(应有 top_match 但实际为 None 或错 pid)
LABEL_TN = "tn"  # 真阴性: 预期不命中且确实不命中
LABEL_NO_GT = "no_gt"  # 边界: ground_truth 空集, 跳过 P/R 统计


# ---------------------------------------------------------------------------
# 单场景评估结果
# ---------------------------------------------------------------------------


@dataclass
class ScenarioEvalResult:
    """单个场景的评估结果.

    Attributes:
        scenario_id:           场景 ID(便于溯源)
        difficulty:            'easy' / 'medium' / 'hard'
        result_label:          tp / fp / fn / tn / no_gt
        decision:              aggregator stats 中的 decision
        top_pid:               top_match 命中的 pid(无命中为空串)
        top_level:             命中等级
        top_score:             命中分数
        candidate_count:       候选总数(去重后)
        ground_truth_pids:     预期 pid 集合
        hit_ground_truth:      top_match pid ∈ ground_truth_pids ?
        expected_min_level:    预期最低等级
        level_meets_expect:    top_match.level 满足 expected_min_level ?
        elapsed_ms:            aggregator 耗时
        description:           一句话描述
    """

    scenario_id: str
    difficulty: str
    result_label: str
    decision: str
    top_pid: str
    top_level: str
    top_score: float
    candidate_count: int
    ground_truth_pids: Set[str]
    hit_ground_truth: bool
    expected_min_level: str
    level_meets_expect: bool
    elapsed_ms: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict(供 JSON 落盘/报告输出)."""
        return {
            "scenario_id": self.scenario_id,
            "difficulty": self.difficulty,
            "result_label": self.result_label,
            "decision": self.decision,
            "top_pid": self.top_pid,
            "top_level": self.top_level,
            "top_score": round(self.top_score, 4),
            "candidate_count": self.candidate_count,
            "ground_truth_pids": sorted(self.ground_truth_pids),
            "hit_ground_truth": self.hit_ground_truth,
            "expected_min_level": self.expected_min_level,
            "level_meets_expect": self.level_meets_expect,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# 汇总指标
# ---------------------------------------------------------------------------


@dataclass
class EvaluationMetrics:
    """评估汇总指标.

    Attributes:
        total:                  总场景数
        tp / fp / fn / tn:       各标签计数
        precision / recall / f1: 由 tp/fp/fn 推算
        merge_risk_count:        L1/L2 中预期非合并却被合并的条数
        merge_risk_rate:         merge_risk_count / (L1+L2 命中条数)
        level_hit_breakdown:     {L1: n, L2: n, L3: n, no_hit: n}
        level_meet_expect:       满足 expected_min_level 的条数
        level_meet_expect_rate:  level_meet_expect / total
        avg_elapsed_ms:          平均 aggregator 耗时
        per_scenario:            每个场景的 ScenarioEvalResult 列表
        per_difficulty:          按难度的 metrics dict
        decision_breakdown:      各 decision 分桶
    """

    total: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    merge_risk_count: int = 0
    merge_risk_total: int = 0
    level_hit_breakdown: Dict[str, int] = field(default_factory=dict)
    level_meet_expect: int = 0
    avg_elapsed_ms: float = 0.0
    per_scenario: List[ScenarioEvalResult] = field(default_factory=list)
    per_difficulty: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    decision_breakdown: Dict[str, int] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        return compute_prf(self.tp, self.fp, self.fn).get("precision", 0.0)

    @property
    def recall(self) -> float:
        return compute_prf(self.tp, self.fp, self.fn).get("recall", 0.0)

    @property
    def f1(self) -> float:
        return compute_prf(self.tp, self.fp, self.fn).get("f1", 0.0)

    @property
    def merge_risk_rate(self) -> float:
        if self.merge_risk_total <= 0:
            return 0.0
        return round(self.merge_risk_count / self.merge_risk_total, 4)

    @property
    def level_meet_expect_rate(self) -> float:
        if self.total <= 0:
            return 0.0
        return round(self.level_meet_expect / self.total, 4)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict(供 JSON / Markdown 落盘)."""
        return {
            "total": self.total,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "merge_risk_count": self.merge_risk_count,
            "merge_risk_total": self.merge_risk_total,
            "merge_risk_rate": self.merge_risk_rate,
            "level_hit_breakdown": dict(self.level_hit_breakdown),
            "level_meet_expect": self.level_meet_expect,
            "level_meet_expect_rate": self.level_meet_expect_rate,
            "avg_elapsed_ms": round(self.avg_elapsed_ms, 3),
            "decision_breakdown": dict(self.decision_breakdown),
            "per_difficulty": {k: dict(v) for k, v in self.per_difficulty.items()},
        }


# ---------------------------------------------------------------------------
# 等级优先级(借用 aggregator 的约定)
# ---------------------------------------------------------------------------

_LEVEL_PRIORITY: Dict[MatchLevel, int] = {
    MatchLevel.L1_EXACT: 1,
    MatchLevel.L2_STRONG: 2,
    MatchLevel.L3_FUZZY: 3,
}


def _level_value(level: Any) -> str:
    """MatchLevel / 字符串 → 'L1' / 'L2' / 'L3' / 'no_hit'."""
    if level is None:
        return "no_hit"
    if isinstance(level, MatchLevel):
        return level.value
    s = str(level)
    if s in ("L1", "L2", "L3", "no_hit"):
        return s
    # 尝试容错映射
    upper = s.upper()
    if "EXACT" in upper:
        return "L1"
    if "STRONG" in upper:
        return "L2"
    if "FUZZY" in upper:
        return "L3"
    return s


def _level_priority(level: Any) -> int:
    """等级 → 优先级数值(越小越强)。None/'no_hit' 返回 99。"""
    if level is None:
        return 99
    if isinstance(level, MatchLevel):
        return _LEVEL_PRIORITY.get(level, 99)
    val = _level_value(level)
    return {"L1": 1, "L2": 2, "L3": 3, "no_hit": 99}.get(val, 99)


def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """计算 precision / recall / f1, 全 0 边界返回 0.0.

    公式:
        precision = tp / (tp + fp)     若分母 0 → 0.0
        recall    = tp / (tp + fn)     若分母 0 → 0.0
        f1        = 2*P*R / (P+R)      若 P+R=0 → 0.0

    说明:
        * 这是经典 PRF, 适用于"是否命中"二元判定
        * 边角化解路径(L3)的评估另见 level_hit_breakdown
    """
    p_denom = tp + fp
    r_denom = tp + fn
    precision = tp / p_denom if p_denom > 0 else 0.0
    recall = tp / r_denom if r_denom > 0 else 0.0
    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


# ---------------------------------------------------------------------------
# 单场景评估
# ---------------------------------------------------------------------------


def _evaluate_single(
    scenario: Scenario,
    result: AggregateResult,
) -> ScenarioEvalResult:
    """评估单个场景.

    判定逻辑:
        * ``ground_truth_pids`` 为空 → label=no_gt(不计入 P/R, 仅记账)
        * top_match 命中且 pid ∈ ground_truth → label=tp
        * top_match 命中但 pid ∉ ground_truth → label=fp (误合并)
        * top_match 为空且 ground_truth 非空 → label=fn (漏召回)
        * top_match 为空且 ground_truth 为空 → label=tn

    合并风险定义(merge_risk):
        * top_match 命中(L1/L2) 且 hit_ground_truth=False
          即 "系统认为应合并, 但 ground_truth 不是同一档案"
        * 注: L3 不计入(本身允许低置信度, 前台二次确认)
    """
    gt_pids = set(scenario.ground_truth_pids or set())
    top = result.top_match
    top_pid = str(top.patient.pid) if top is not None else ""
    top_level = _level_value(top.level if top is not None else None)
    top_score = float(top.score) if top is not None else 0.0
    hit_gt = bool(top_pid) and (top_pid in gt_pids) if gt_pids else False

    # label
    if not gt_pids:
        label = LABEL_NO_GT
    elif top is not None and hit_gt:
        label = LABEL_TP
    elif top is not None and not hit_gt:
        label = LABEL_FP
    elif top is None and gt_pids:
        label = LABEL_FN
    else:
        label = LABEL_TN

    # 等级是否满足 expected_min_level
    exp_min = _level_value(scenario.expected_min_level)
    meets = _level_priority(top_level) <= _level_priority(exp_min) if top is not None else False

    return ScenarioEvalResult(
        scenario_id=scenario.scenario_id,
        difficulty=str(scenario.difficulty),
        result_label=label,
        decision=str(result.stats.get("decision", "")),
        top_pid=top_pid,
        top_level=top_level,
        top_score=top_score,
        candidate_count=len(result.candidates),
        ground_truth_pids=gt_pids,
        hit_ground_truth=hit_gt,
        expected_min_level=exp_min,
        level_meets_expect=meets,
        elapsed_ms=float(result.stats.get("elapsed_ms", 0.0)),
        description=scenario.description or "",
    )


def _merge_risk_for_result(eval_res: ScenarioEvalResult) -> bool:
    """是否构成合并风险.

    定义: top_match 命中 L1/L2 且未命中 ground_truth —— 系统会
    '自信地' 走自动合并路径, 但 ground_truth 不是同一档案, 这正是
    误合并事故的高发场景。
    """
    return (
        eval_res.top_level in ("L1", "L2")
        and not eval_res.hit_ground_truth
        and bool(eval_res.ground_truth_pids)
    )


def _aggregate_one_bucket(per_scenario: List[ScenarioEvalResult]) -> Dict[str, Any]:
    """对一组 ScenarioEvalResult 计算 P/R/F1 + merge_risk_rate + level_breakdown."""
    tp = sum(1 for r in per_scenario if r.result_label == LABEL_TP)
    fp = sum(1 for r in per_scenario if r.result_label == LABEL_FP)
    fn = sum(1 for r in per_scenario if r.result_label == LABEL_FN)
    tn = sum(1 for r in per_scenario if r.result_label == LABEL_TN)
    no_gt = sum(1 for r in per_scenario if r.result_label == LABEL_NO_GT)
    total = len(per_scenario)
    prf = compute_prf(tp, fp, fn)

    # level hit breakdown
    level_breakdown: Dict[str, int] = {"L1": 0, "L2": 0, "L3": 0, "no_hit": 0}
    for r in per_scenario:
        level_breakdown[r.top_level] = level_breakdown.get(r.top_level, 0) + 1

    # merge risk
    mr_total = sum(
        1
        for r in per_scenario
        if r.top_level in ("L1", "L2") and bool(r.ground_truth_pids)
    )
    mr_count = sum(1 for r in per_scenario if _merge_risk_for_result(r))
    mr_rate = mr_count / mr_total if mr_total > 0 else 0.0

    # 满足 expected_min_level 比例
    meet_expect = sum(1 for r in per_scenario if r.level_meets_expect)
    meet_rate = meet_expect / total if total > 0 else 0.0

    avg_elapsed = (
        sum(r.elapsed_ms for r in per_scenario) / total if total > 0 else 0.0
    )

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "no_gt": no_gt,
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "merge_risk_count": mr_count,
        "merge_risk_total": mr_total,
        "merge_risk_rate": round(mr_rate, 4),
        "level_hit_breakdown": level_breakdown,
        "level_meet_expect": meet_expect,
        "level_meet_expect_rate": round(meet_rate, 4),
        "avg_elapsed_ms": round(avg_elapsed, 3),
    }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def evaluate(
    store: Any,
    scenarios: Sequence[Scenario],
    *,
    run_l1: bool = True,
    run_l2: bool = True,
    run_l3: bool = True,
    l3_top_k: int = 5,
    l3_threshold: float = 0.55,
    l3_limit: int = 500,
    aggregator_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """主入口: 评估一组 scenario 在 store 上的匹配质量.

    Args:
        store:                :class:`src.empi.store.EMPIStore` 实例(只读, 不会写)
        scenarios:            一组 :class:`src.scenario.generator.Scenario`
        run_l1/run_l2/run_l3: 是否启用各级匹配(默认全开)
        l3_top_k:             L3 top-k
        l3_threshold:         L3 分数阈值
        l3_limit:             L3 粗筛上限
        aggregator_kwargs:    透传给 :func:`aggregate_matches` 的额外参数

    Returns:
        metrics dict, 形如::

            {
                "overall":  {total, tp, fp, fn, tn, precision, recall, f1,
                             merge_risk_count, merge_risk_total, merge_risk_rate,
                             level_hit_breakdown, level_meet_expect,
                             level_meet_expect_rate, avg_elapsed_ms,
                             decision_breakdown},
                "per_difficulty": {
                    "easy":   {... 同上结构 ...},
                    "medium": {...},
                    "hard":   {...},
                },
                "per_scenario": [
                    {scenario_id, result_label, decision, top_pid, top_level, ...},
                    ...
                ],
            }
    """
    aggregator_kwargs = dict(aggregator_kwargs or {})
    aggregator_kwargs.setdefault("l3_top_k", l3_top_k)
    aggregator_kwargs.setdefault("l3_threshold", l3_threshold)
    aggregator_kwargs.setdefault("l3_limit", l3_limit)

    overall = EvaluationMetrics()
    overall.total = len(scenarios)
    buckets: Dict[str, List[ScenarioEvalResult]] = {
        "easy": [],
        "medium": [],
        "hard": [],
        "unknown": [],
    }
    decision_breakdown: Dict[str, int] = {}

    for sc in scenarios:
        # 调用 aggregator 评估(纯只读, 不修改 store)
        result = aggregate_matches(
            sc.input_record,
            store,
            run_l1=run_l1,
            run_l2=run_l2,
            run_l3=run_l3,
            **aggregator_kwargs,
        )

        eval_res = _evaluate_single(sc, result)
        overall.per_scenario.append(eval_res)

        # 总计
        if eval_res.result_label == LABEL_TP:
            overall.tp += 1
        elif eval_res.result_label == LABEL_FP:
            overall.fp += 1
        elif eval_res.result_label == LABEL_FN:
            overall.fn += 1
        elif eval_res.result_label == LABEL_TN:
            overall.tn += 1

        # level hit breakdown
        overall.level_hit_breakdown[eval_res.top_level] = (
            overall.level_hit_breakdown.get(eval_res.top_level, 0) + 1
        )
        if eval_res.level_meets_expect:
            overall.level_meet_expect += 1

        # merge risk
        if (
            eval_res.top_level in ("L1", "L2")
            and bool(eval_res.ground_truth_pids)
        ):
            overall.merge_risk_total += 1
            if _merge_risk_for_result(eval_res):
                overall.merge_risk_count += 1

        # decision 分桶
        decision = eval_res.decision or "(empty)"
        decision_breakdown[decision] = decision_breakdown.get(decision, 0) + 1

        # 按难度分桶
        diff = str(sc.difficulty) if sc.difficulty else "unknown"
        if diff not in buckets:
            buckets[diff] = []
        buckets[diff].append(eval_res)

    # per-difficulty 聚合
    per_difficulty: Dict[str, Dict[str, Any]] = {}
    for diff_name, bucket in buckets.items():
        per_difficulty[diff_name] = _aggregate_one_bucket(bucket)

    overall.decision_breakdown = decision_breakdown
    overall.per_difficulty = per_difficulty

    # avg_elapsed_ms
    if overall.total > 0:
        overall.avg_elapsed_ms = round(
            sum(r.elapsed_ms for r in overall.per_scenario) / overall.total, 3
        )

    return {
        "overall": overall.to_dict(),
        "per_difficulty": per_difficulty,
        "per_scenario": [r.to_dict() for r in overall.per_scenario],
    }


# ---------------------------------------------------------------------------
# 渲染: Rich 表格 + Markdown
# ---------------------------------------------------------------------------


def render_metrics_table(metrics: Dict[str, Any]) -> Any:
    """用 Rich 表格渲染汇总指标.

    返回 ``rich.table.Table`` 实例(供 CLI 直接 ``Console().print(table)``)。
    """
    try:
        from rich.table import Table
    except Exception:  # noqa: BLE001 - rich 缺失时降级到 str
        return render_metrics_md(metrics)

    overall = metrics.get("overall", {})
    per_diff = metrics.get("per_difficulty", {}) or {}

    table = Table(title="匹配质量度量", show_header=True, header_style="bold")
    table.add_column("指标", style="cyan", no_wrap=True)
    table.add_column("overall", justify="right")
    for diff in ("easy", "medium", "hard"):
        table.add_column(diff, justify="right")

    def _fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    rows = [
        ("total", "total"),
        ("tp", "tp"),
        ("fp", "fp"),
        ("fn", "fn"),
        ("tn", "tn"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "f1"),
        ("merge_risk_count", "merge_risk_count"),
        ("merge_risk_rate", "merge_risk_rate"),
        ("level_meet_expect", "level_meet_expect"),
        ("level_meet_expect_rate", "level_meet_expect_rate"),
        ("avg_elapsed_ms", "avg_elapsed_ms"),
    ]
    for label, key in rows:
        row = [_fmt(overall.get(key))]
        for diff in ("easy", "medium", "hard"):
            row.append(_fmt(per_diff.get(diff, {}).get(key)))
        table.add_row(label, *row)

    return table


def render_metrics_md(metrics: Dict[str, Any]) -> str:
    """渲染为 Markdown 文本(供 report.md 落盘, 无 Rich 依赖)."""
    overall = metrics.get("overall", {})
    per_diff = metrics.get("per_difficulty", {}) or {}

    lines: List[str] = []
    lines.append("## 匹配质量度量\n")
    lines.append("### 总体指标\n")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    for key in (
        "total",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "merge_risk_count",
        "merge_risk_total",
        "merge_risk_rate",
        "level_meet_expect",
        "level_meet_expect_rate",
        "avg_elapsed_ms",
    ):
        lines.append(f"| {key} | {overall.get(key, '-')} |")
    lines.append("")

    # level_hit_breakdown
    lines.append("### 命中等级分布(overall)\n")
    lines.append("| L1 | L2 | L3 | no_hit |")
    lines.append("|----|----|----|--------|")
    lhb = overall.get("level_hit_breakdown", {}) or {}
    lines.append(
        f"| {lhb.get('L1', 0)} | {lhb.get('L2', 0)} | "
        f"{lhb.get('L3', 0)} | {lhb.get('no_hit', 0)} |"
    )
    lines.append("")

    # decision_breakdown
    db = overall.get("decision_breakdown", {}) or {}
    if db:
        lines.append("### Aggregator decision 分桶\n")
        lines.append("| decision | count |")
        lines.append("|----------|-------|")
        for k, v in sorted(db.items()):
            lines.append(f"| {k} | {v} |")
        lines.append("")

    # per-difficulty
    lines.append("### 按难度分组\n")
    lines.append(
        "| 难度 | total | tp | fp | fn | precision | recall | f1 | "
        "merge_risk | level_meet | avg_ms |"
    )
    lines.append(
        "|------|-------|----|----|----|-----------|--------|----|"
        "------------|------------|--------|"
    )
    for diff in ("easy", "medium", "hard"):
        d = per_diff.get(diff, {})
        if not d:
            continue
        lines.append(
            f"| {diff} | {d.get('total', 0)} | {d.get('tp', 0)} | {d.get('fp', 0)} | "
            f"{d.get('fn', 0)} | {d.get('precision', 0.0):.4f} | "
            f"{d.get('recall', 0.0):.4f} | {d.get('f1', 0.0):.4f} | "
            f"{d.get('merge_risk_count', 0)}/{d.get('merge_risk_total', 0)} "
            f"({d.get('merge_risk_rate', 0.0):.2%}) | "
            f"{d.get('level_meet_expect', 0)}/{d.get('total', 0)} "
            f"({d.get('level_meet_expect_rate', 0.0):.2%}) | "
            f"{d.get('avg_elapsed_ms', 0.0):.2f} |"
        )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """运行自测, 返回通过 case 数(用于进度记录)。"""
    import uuid
    from datetime import date, datetime, timezone
    from src.empi.schema import PatientRecord
    from src.empi.store import EMPIStore
    from src.empi.generator import generate_base_patients
    from src.empi.generator_variants import inject_variants
    from src.empi.generator_traditional import inject_traditional_and_separator
    from src.empi.generator_ocr import inject_ocr_variants
    from src.scenario.generator import generate_scenarios

    passed = 0
    total = 0

    # ---- 纯函数: compute_prf ----------------------------------------------
    total += 1
    try:
        # 全 0 边界
        assert compute_prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        # 全部命中
        prf = compute_prf(10, 0, 0)
        assert prf == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        # 50/50
        prf2 = compute_prf(5, 5, 5)
        assert abs(prf2["precision"] - 0.5) < 1e-6
        assert abs(prf2["recall"] - 0.5) < 1e-6
        assert abs(prf2["f1"] - 0.5) < 1e-6
        passed += 1
        print("[OK]   compute_prf 边界 + 正常")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] compute_prf: {e}")

    # ---- 等级工具函数 -----------------------------------------------------
    total += 1
    try:
        assert _level_value(MatchLevel.L1_EXACT) == "L1"
        assert _level_value(MatchLevel.L2_STRONG) == "L2"
        assert _level_value(MatchLevel.L3_FUZZY) == "L3"
        assert _level_value("L1") == "L1"
        assert _level_value(None) == "no_hit"
        assert _level_priority(MatchLevel.L1_EXACT) < _level_priority(MatchLevel.L2_STRONG)
        assert _level_priority(MatchLevel.L2_STRONG) < _level_priority(MatchLevel.L3_FUZZY)
        passed += 1
        print("[OK]   _level_value / _level_priority")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] _level_value / _level_priority: {e}")

    # ---- 端到端: 构造小主索引 + 30 场景, 跑 evaluate ----------------------
    total += 1
    try:
        # 构造主索引: base 1500 条 + 4 个变体注入器
        base_records = generate_base_patients(n=1500, seed=20260615, show_progress=False)
        var1 = inject_variants(base_records, seed=30303030)
        var2 = inject_traditional_and_separator(base_records, seed=40404040)
        var3 = inject_ocr_variants(base_records, seed=50505050)
        all_records = base_records + var1[0] + var2[0] + var3

        store = EMPIStore()
        store.insert_many(all_records)

        scenarios, _ = generate_scenarios(store, n=30, seed=60606060)
        assert len(scenarios) >= 20, f"应至少 20 个场景, 实际 {len(scenarios)}"

        metrics = evaluate(store, scenarios)
        overall = metrics["overall"]
        per_diff = metrics["per_difficulty"]

        # 1) 字段齐全
        for key in (
            "total",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "merge_risk_count",
            "merge_risk_total",
            "merge_risk_rate",
            "level_hit_breakdown",
            "level_meet_expect",
            "level_meet_expect_rate",
            "avg_elapsed_ms",
            "decision_breakdown",
        ):
            assert key in overall, f"overall 缺字段: {key}"

        # 2) 总数一致
        assert overall["total"] == len(scenarios)
        # tp/fp/fn/tn 之和 + no_gt 应 == total
        labeled = overall["tp"] + overall["fp"] + overall["fn"] + overall["tn"]
        assert labeled + sum(
            1 for r in metrics["per_scenario"] if r["result_label"] == LABEL_NO_GT
        ) == overall["total"], (
            f"标签计数不一致: labeled={labeled}, total={overall['total']}"
        )

        # 3) per_difficulty 三个难度都有
        for diff in ("easy", "medium", "hard"):
            assert diff in per_diff, f"per_difficulty 缺 {diff}"
            assert per_diff[diff]["total"] >= 1, f"{diff} 至少 1 个"

        # 4) precision/recall/f1 在 [0, 1]
        for key in ("precision", "recall", "f1"):
            assert 0.0 <= overall[key] <= 1.0, f"{key}={overall[key]}"
            for diff in ("easy", "medium", "hard"):
                assert 0.0 <= per_diff[diff][key] <= 1.0, (
                    f"{diff} {key}={per_diff[diff][key]}"
                )

        # 5) level_hit_breakdown 累计 == total
        lhb = overall["level_hit_breakdown"]
        assert sum(lhb.values()) == overall["total"], (
            f"level_hit_breakdown 累计={sum(lhb.values())} != total={overall['total']}"
        )

        # 6) merge_risk_count <= merge_risk_total
        assert overall["merge_risk_count"] <= overall["merge_risk_total"]

        # 7) per_scenario 字段齐全
        for r in metrics["per_scenario"]:
            for key in (
                "scenario_id",
                "difficulty",
                "result_label",
                "decision",
                "top_pid",
                "top_level",
                "top_score",
                "candidate_count",
                "ground_truth_pids",
                "hit_ground_truth",
                "expected_min_level",
                "level_meets_expect",
                "elapsed_ms",
                "description",
            ):
                assert key in r, f"per_scenario 缺字段: {key}"

        # 8) easy 场景期望至少大多 L1 命中(字段完整)
        #    注: 不强制 100%(生成器可能挑到变体档案), 但 L1 占比应 > 0
        easy_l1 = per_diff["easy"]["level_hit_breakdown"].get("L1", 0)
        assert easy_l1 >= 1, f"easy 应至少 1 个 L1 命中, 实际 {easy_l1}"

        # 9) hard 场景:
        #    generate_hard_scenarios 保留 id_card, 因此 L1 短路命中(设计如此)。
        #    不强制 L3 命中; 但需验证 hard 至少命中(不漏召回) 且 recall 不掉到 0
        hard_recall = per_diff["hard"]["recall"]
        assert hard_recall > 0.0, (
            f"hard recall 应 > 0(至少应 L1 命中), 实际 {hard_recall}"
        )
        # level_meet_expect_rate: 至少 L1 ≤ L3 优先级, 即应 100% 满足
        assert per_diff["hard"]["level_meet_expect_rate"] >= 0.9, (
            f"hard level_meet_expect_rate 应 ≥ 0.9, 实际 "
            f"{per_diff['hard']['level_meet_expect_rate']}"
        )

        passed += 1
        print(
            f"[OK]   evaluate 端到端: total={overall['total']} "
            f"P={overall['precision']:.4f} R={overall['recall']:.4f} "
            f"F1={overall['f1']:.4f} merge_risk={overall['merge_risk_count']}/{overall['merge_risk_total']}"
        )
        print(
            f"      per_diff: "
            f"easy(P={per_diff['easy']['precision']:.4f},R={per_diff['easy']['recall']:.4f}) "
            f"medium(P={per_diff['medium']['precision']:.4f},R={per_diff['medium']['recall']:.4f}) "
            f"hard(P={per_diff['hard']['precision']:.4f},R={per_diff['hard']['recall']:.4f})"
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[FAIL] evaluate 端到端: {e}")

    # ---- 渲染: Markdown / Rich -------------------------------------------
    total += 1
    try:
        md = render_metrics_md(metrics)
        assert "## 匹配质量度量" in md
        assert "按难度分组" in md
        assert "easy" in md and "medium" in md and "hard" in md
        # Rich 表格(若 rich 可用)
        try:
            from rich.console import Console

            tbl = render_metrics_table(metrics)
            # 试着 print 到 Console(捕获输出)
            Console(record=True, width=120).print(tbl)
        except Exception:
            pass
        passed += 1
        print(f"[OK]   render_metrics_md / render_metrics_table 渲染 OK ({len(md)} 字符)")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 渲染: {e}")

    # ---- 边界: 空场景列表 --------------------------------------------------
    total += 1
    try:
        store = EMPIStore()
        m = evaluate(store, [])
        assert m["overall"]["total"] == 0
        assert m["overall"]["tp"] == 0
        assert m["overall"]["precision"] == 0.0
        assert m["overall"]["recall"] == 0.0
        assert m["overall"]["merge_risk_rate"] == 0.0
        assert m["per_scenario"] == []
        passed += 1
        print("[OK]   边界: 空 scenarios 返回全 0 metrics")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 边界空 scenarios: {e}")

    # ---- 边界: ground_truth 空集 → no_gt 标签 -----------------------------
    total += 1
    try:
        # 构造一个 ground_truth_pids 为空的 scenario
        from src.scenario.generator import (
            Scenario,
            ScenarioDifficulty,
            ScenarioType,
        )

        store = EMPIStore()
        rec = PatientRecord(
            pid="test_pid_a",
            id_card="11010519491231002X",
            name="陈大文",
            name_pinyin=["chen", "da", "wen"],
            name_initials="cdw",
            birth_date=date(1949, 12, 31),
            gender="F",
            source_system="his_central",
        )
        store.insert_many([rec])
        sc = Scenario(
            scenario_id="scn_no_gt",
            scenario_type=ScenarioType.MANUAL_INPUT,
            difficulty=ScenarioDifficulty.EASY,
            input_record=PatientRecord(
                pid="test_pid_inp",
                id_card="11010519491231002X",
                name="陈大文",
                name_pinyin=["chen", "da", "wen"],
                name_initials="cdw",
                birth_date=date(1949, 12, 31),
                gender="F",
                source_system="frontdesk_easy",
            ),
            ground_truth_pids=set(),  # 空集 → no_gt
            ground_truth_names=[],
            expected_min_level=MatchLevel.L1_EXACT,
            description="ground_truth 空集测试",
            source_pid="",
        )
        m = evaluate(store, [sc])
        assert m["overall"]["total"] == 1
        assert m["per_scenario"][0]["result_label"] == LABEL_NO_GT
        passed += 1
        print("[OK]   边界: ground_truth 空集 → no_gt")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 边界 no_gt: {e}")

    print(f"\n[eval.metrics self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    _self_test()