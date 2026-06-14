"""评估指标子包.

负责精度/召回/F1/误合并率等匹配质量度量,按难度分组统计。

公开 API
--------
- :func:`evaluate`                主入口: 评估 store + scenarios
- :func:`compute_prf`             纯函数: P/R/F1 计算
- :class:`ScenarioEvalResult`     单场景评估结果
- :class:`EvaluationMetrics`      汇总指标 dataclass
- :func:`render_metrics_table`    Rich 表格渲染
- :func:`render_metrics_md`       Markdown 文本渲染
- 标签常量: ``LABEL_TP`` / ``LABEL_FP`` / ``LABEL_FN`` / ``LABEL_TN`` / ``LABEL_NO_GT``
"""

from __future__ import annotations

# 已实现的子模块: 实际 import
from . import metrics
from .metrics import (
    EvaluationMetrics,
    LABEL_FN,
    LABEL_FP,
    LABEL_NO_GT,
    LABEL_TN,
    LABEL_TP,
    ScenarioEvalResult,
    compute_prf,
    evaluate,
    render_metrics_md,
    render_metrics_table,
)


__all__ = [
    # 子模块
    "metrics",
    # 标签常量
    "LABEL_TP",
    "LABEL_FP",
    "LABEL_FN",
    "LABEL_TN",
    "LABEL_NO_GT",
    # dataclass
    "ScenarioEvalResult",
    "EvaluationMetrics",
    # 函数
    "evaluate",
    "compute_prf",
    "render_metrics_table",
    "render_metrics_md",
]

__version_sub__ = "0.1.0"