"""报告与台账子包.

负责生成 Markdown 整改清单、脱敏台账 CSV、健康度审计报告。
"""

from __future__ import annotations

from src.report.ledger import (
    AGE_BANDS,
    AGE_BAND_BOUNDARIES,
    AGE_BAND_CHILD,
    AGE_BAND_DESCRIPTIONS,
    AGE_BAND_MIDDLE,
    AGE_BAND_SENIOR,
    AGE_BAND_UNKNOWN,
    AGE_BAND_YOUNG,
    LedgerEntry,
    age_band,
    initials_to_band,
    ledger_summary,
    mask_id_card,
    mask_pid,
    mask_record,
    mask_records,
    read_ledger,
    validate_no_pii,
    write_ledger,
)
from src.report.markdown_report import (
    DEFAULT_REPORT_PREFIX,
    DEFAULT_REPORTS_DIR,
    DEFAULT_TOP_N,
    REPORT_TITLE,
    _section_compliance,
    _section_header,
    _section_overview,
    _section_potential_duplicates,
    _section_remediation,
    _section_scenarios_accuracy,
    _section_scenarios_cases,
    _section_variants_top,
    render_markdown,
    write_markdown,
)

__all__ = [
    # 子模块占位
    "ledger",
    "markdown_report",
    # 脱敏台账 API
    "AGE_BANDS",
    "AGE_BAND_BOUNDARIES",
    "AGE_BAND_CHILD",
    "AGE_BAND_DESCRIPTIONS",
    "AGE_BAND_MIDDLE",
    "AGE_BAND_SENIOR",
    "AGE_BAND_UNKNOWN",
    "AGE_BAND_YOUNG",
    "LedgerEntry",
    "age_band",
    "initials_to_band",
    "ledger_summary",
    "mask_id_card",
    "mask_pid",
    "mask_record",
    "mask_records",
    "read_ledger",
    "validate_no_pii",
    "write_ledger",
    # Markdown 整改清单 API (T26 实装)
    "render_markdown",
    "write_markdown",
    "REPORT_TITLE",
    "DEFAULT_REPORTS_DIR",
    "DEFAULT_REPORT_PREFIX",
    "DEFAULT_TOP_N",
    # Markdown 整改清单各段渲染函数 (供测试 / 上层包复用)
    "_section_header",
    "_section_overview",
    "_section_variants_top",
    "_section_potential_duplicates",
    "_section_scenarios_accuracy",
    "_section_scenarios_cases",
    "_section_remediation",
    "_section_compliance",
]

__version_sub__ = "0.1.0"