"""healthcard-fuzzy-match-frontdesk — 健康卡跨院通用『主索引边角化解助手』.

前台/自助机端的姓名/身份证/拼音 模糊匹配工具,把生僻字/同音字/简繁体/
间隔符/OCR 误差等『小错位』,安静地化解为『系统里可能匹配 X 个相近档案』的提示。

零 LLM 主路径,纯规则 + 离线匹配。
"""

from __future__ import annotations

__version__ = "0.1.0"
__project__ = "healthcard-fuzzy-match-frontdesk"

# 暴露 get_settings 单例便捷接口(供 CLI / 各模块读取集中配置)
# 显式 import 在 __all__ 之前,确保 `from src import get_settings` 可用
from .config import Settings, get_settings, load_settings, settings_to_dict  # noqa: E402

__all__ = [
    "__version__",
    "__project__",
    "Settings",
    "get_settings",
    "load_settings",
    "settings_to_dict",
]
