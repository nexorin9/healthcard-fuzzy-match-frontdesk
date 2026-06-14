"""姓名/字符串归一化子包.

负责全角/半角、中点/间隔符、简繁转换等前台常见输入误差的归一化。
"""

from __future__ import annotations

from src.normalize.name import (
    normalize_name,
    normalize_name_set,
    normalize_name_with_variants,
)

__all__ = [
    "name",
    "normalize_name",
    "normalize_name_set",
    "normalize_name_with_variants",
]

__version_sub__ = "0.1.0"