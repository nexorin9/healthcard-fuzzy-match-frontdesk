"""匹配引擎子包.

包含 L1(身份证号精确)、L2(拼音+日期+性别强匹配)、
L3(拼音+多重属性加权模糊)三级匹配与合并排序,
以及编辑距离/相似度工具 :mod:`src.match.distance`。
"""

from __future__ import annotations

# 已实现的子模块:实际 import
from . import distance, level1, level2, level3, aggregator
from .distance import (
    char_jaccard,
    jaro_similarity,
    jaro_winkler_similarity,
    levenshtein_distance,
    levenshtein_similarity,
    normalized_name_similarity,
)
from .level1 import (
    match_level1,
    normalize_id_card,
    validate_id_card_format,
)
from .level2 import (
    compute_pinyin_for_match,
    match_level2,
)
from .level3 import (
    match_level3,
)
from .aggregator import (
    AggregateResult,
    aggregate_matches,
)


__all__ = [
    # 子模块
    "aggregator",
    "distance",
    "level1",
    "level2",
    "level3",
    # distance 对外函数
    "char_jaccard",
    "jaro_similarity",
    "jaro_winkler_similarity",
    "levenshtein_distance",
    "levenshtein_similarity",
    "normalized_name_similarity",
    # level1 对外函数
    "match_level1",
    "normalize_id_card",
    "validate_id_card_format",
    # level2 对外函数
    "compute_pinyin_for_match",
    "match_level2",
    # level3 对外函数
    "match_level3",
    # aggregator 对外函数
    "aggregate_matches",
    "AggregateResult",
]

__version_sub__ = "0.1.0"
