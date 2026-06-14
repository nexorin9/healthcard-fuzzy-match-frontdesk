"""命令行入口子包.

基于 Click + Rich 的 CLI 框架,提供 enroll/lookup/merge/audit/demo/report 子命令。

设计原则
--------
1. **统一配置入口**: 各子命令统一通过 :func:`src.config.get_settings`
   读取集中配置(.env + 默认值),避免散落硬编码。
2. **零 LLM 主路径**: CLI 全部为确定性命令 + Rich 美化输出。
3. **前端毫秒级**: aggregate_matches 已对 store 抛错做兜底,CLI
   不会因单条记录阻塞整个批次。
"""

from __future__ import annotations

# 暴露 get_settings 单例便捷接口(供 CLI 子命令统一读取配置)
# 显式 import 在 __all__ 之前,确保 `from src.cli import get_settings` 可用
from src.config import Settings, get_settings, load_settings  # noqa: E402

# 暴露 CLI Group + _setup_logging(供测试/外部脚本复用)
from src.cli.main import cli, _setup_logging, _console, _err_console  # noqa: E402

# 已实装的子命令模块: 实际 import(T20 完成 enroll, T21 完成 lookup,
# T22 完成 merge, T23 完成 audit)
from src.cli.enroll import (  # noqa: E402
    enroll,
    _build_empi_store,
    _load_input_record,
    _print_match_result,
)
from src.cli.lookup import (  # noqa: E402
    lookup,
    _filter_by_min_level,
    _render_lookup_table,
    _render_lookup_panel,
)
from src.cli.merge import (  # noqa: E402
    merge,
    _build_audit_entry,
    _render_compare_panel,
    _write_audit_entry,
)
from src.cli.audit import (  # noqa: E402
    audit,
    _compute_health_metrics,
    _find_potential_duplicates,
    _build_markdown_report,
)
from src.cli.demo import (  # noqa: E402
    demo,
    _build_demo_scenarios,
    _run_demo_scenarios,
    _render_scenario_panel,
    _render_summary_panel,
    _summarize_demo_results,
    DemoResult,
    DemoSummary,
    DEMO_SCENARIOS,
)
from src.cli.report import (  # noqa: E402
    report,
    _build_report_payload,
    _render_summary_panel as _render_report_summary_panel,
    _resolve_out_paths,
    _run_audit_phase,
    _run_demo_phase,
    _run_ledger_phase,
)

__all__ = [
    # 子命令模块(由 T20-T27 实装)
    "main",
    "enroll",
    "lookup",
    "merge",
    "audit",
    "demo",
    "report",
    # 配置便捷接口
    "Settings",
    "get_settings",
    "load_settings",
    # CLI 主入口与工具(供 bin/fmfd + 测试复用)
    "cli",
    "_setup_logging",
    "_console",
    "_err_console",
    # enroll 子命令内部复用工具(供 lookup/demo/audit 子命令复用)
    "_build_empi_store",
    "_load_input_record",
    "_print_match_result",
    # lookup 子命令内部工具(供 demo 子命令复用)
    "_filter_by_min_level",
    "_render_lookup_table",
    "_render_lookup_panel",
    # merge 子命令内部工具(供 audit 报告复用)
    "_build_audit_entry",
    "_render_compare_panel",
    "_write_audit_entry",
    # audit 子命令内部工具(供 demo / report 子命令复用)
    "_compute_health_metrics",
    "_find_potential_duplicates",
    "_build_markdown_report",
    # demo 子命令内部工具(供 report 子命令复用)
    "_build_demo_scenarios",
    "_run_demo_scenarios",
    "_render_scenario_panel",
    "_render_summary_panel",
    "_summarize_demo_results",
    "DemoResult",
    "DemoSummary",
    "DEMO_SCENARIOS",
    # report 子命令内部工具(供 e2e 集成 / 二次开发复用)
    "_build_report_payload",
    "_render_report_summary_panel",
    "_resolve_out_paths",
    "_run_audit_phase",
    "_run_demo_phase",
    "_run_ledger_phase",
]

__version_sub__ = "0.1.0"
