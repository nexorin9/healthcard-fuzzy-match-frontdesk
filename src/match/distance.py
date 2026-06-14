"""姓名/字符串相似度与编辑距离工具.

本模块提供:
    * levenshtein_distance(a, b)              — 原始莱文斯坦编辑距离
    * levenshtein_similarity(a, b)           — 归一化到 [0, 1] 的莱文斯坦相似度
    * jaro_winkler_similarity(a, b)          — Jaro-Winkler 相似度 [0, 1]
    * jaro_similarity(a, b)                  — Jaro 相似度 [0, 1]
    * char_jaccard(a, b)                     — 字符集合 Jaccard 系数
    * normalized_name_similarity(a, b, ...)  — 综合姓名相似度(L3 模糊匹配核心)

设计原则:
    * 纯函数 + 无副作用(除自测入口)
    * 全部支持 CJK / ASCII / 混合字符串
    * 综合相似度对**长度差超过 2 字符**的情形主动降权,
      防止「李娜」与「李娜娃哈哈学院路分院长」在低质量匹配时拉高误合并率
    * 不依赖 LLM;纯规则 + 离线算法
"""

from __future__ import annotations

from typing import Iterable, Union

import jellyfish
import Levenshtein

__all__ = [
    "levenshtein_distance",
    "levenshtein_similarity",
    "jaro_similarity",
    "jaro_winkler_similarity",
    "char_jaccard",
    "normalized_name_similarity",
]


# ---------------------------------------------------------------------------
# Levenshtein
# ---------------------------------------------------------------------------


def levenshtein_distance(a: str, b: str) -> int:
    """返回莱文斯坦编辑距离(字符级,非子序列).

    包装 :mod:`Levenshtein`,在两个空串时返回 0,
    在其一为空时返回另一字符串长度。
    """
    if a is None or b is None:
        raise TypeError("levenshtein_distance: a/b must be str, not None")
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("levenshtein_distance: a/b must be str")
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    return int(Levenshtein.distance(a, b))


def levenshtein_similarity(a: str, b: str) -> float:
    """返回归一化到 ``[0, 1]`` 的莱文斯坦相似度.

    定义: ``1 - distance / max(len(a), len(b))``.
    两串完全相同时返回 1.0,任一为空且另一非空时返回 0.0,
    两串皆空时返回 1.0(对『未录入』与『未录入』视为一致)。
    """
    if a is None or b is None:
        raise TypeError("levenshtein_similarity: a/b must be str, not None")
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("levenshtein_similarity: a/b must be str")
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = levenshtein_distance(a, b)
    max_len = max(len(a), len(b))
    return 1.0 - dist / max_len


# ---------------------------------------------------------------------------
# Jaro / Jaro-Winkler
# ---------------------------------------------------------------------------


def jaro_similarity(a: str, b: str) -> float:
    """返回 Jaro 相似度 ``[0, 1]``.

    包装 :func:`jellyfish.jaro_similarity`。
    两串完全相同时返回 1.0。
    """
    if a is None or b is None:
        raise TypeError("jaro_similarity: a/b must be str, not None")
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("jaro_similarity: a/b must be str")
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(jellyfish.jaro_similarity(a, b))


def jaro_winkler_similarity(a: str, b: str) -> float:
    """返回 Jaro-Winkler 相似度 ``[0, 1]``.

    比 Jaro 对**共同前缀**更长时更友好,
    对 2–4 字中文姓名非常合适(姓相同 → 前缀字符数大 → 分数抬升)。
    """
    if a is None or b is None:
        raise TypeError("jaro_winkler_similarity: a/b must be str, not None")
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("jaro_winkler_similarity: a/b must be str")
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(jellyfish.jaro_winkler_similarity(a, b))


# ---------------------------------------------------------------------------
# Character-set Jaccard
# ---------------------------------------------------------------------------


def _to_char_set(s: str) -> set:
    if not s:
        return set()
    return set(s)


def char_jaccard(a: str, b: str, *, ignore_order: bool = True) -> float:
    """返回字符集合 Jaccard 系数 ``|A ∩ B| / |A ∪ B|`` ∈ [0, 1].

    用途:用于「姓名字符重复度」粗略判断,
    特别适合生僻字/同音字替换的诊断(同音字表替换后 Jaccard 可能下降)。

    Args:
        a, b: 任意字符串。
        ignore_order: 总是按集合处理(参数为可拓展预留位)。
    """
    if a is None or b is None:
        raise TypeError("char_jaccard: a/b must be str, not None")
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("char_jaccard: a/b must be str")
    _ = ignore_order  # 暂未用,接口预留
    sa, sb = _to_char_set(a), _to_char_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = sa & sb
    union = sa | sb
    return len(inter) / len(union)


# ---------------------------------------------------------------------------
# 综合姓名相似度
# ---------------------------------------------------------------------------


def normalized_name_similarity(
    name_a: str,
    name_b: str,
    *,
    w_lev: float = 0.5,
    w_jw: float = 0.3,
    w_jaccard: float = 0.2,
    length_penalty_threshold: int = 2,
    length_penalty_factor: float = 0.85,
) -> float:
    """返回综合姓名相似度 ``[0, 1]``.

    公式(默认权重, 0.5+0.3+0.2 = 1.0):
        score = w_lev * lev_sim + w_jw * jw_sim + w_jaccard * jaccard

    长度惩罚:
        当 ``|len(a) - len(b)| > length_penalty_threshold``,
        score *= ``length_penalty_factor``(默认 0.85)。
        目的:防止短姓与含同音前缀的长名串误对齐。

    边界:
        * 两串完全相同 → 1.0
        * 任一为空且另一非空 → 0.0
        * 两串皆空 → 1.0
    """
    if name_a is None or name_b is None:
        raise TypeError("normalized_name_similarity: a/b must be str, not None")
    if not isinstance(name_a, str) or not isinstance(name_b, str):
        raise TypeError("normalized_name_similarity: a/b must be str")
    if name_a == name_b:
        return 1.0
    if not name_a or not name_b:
        return 0.0

    # 权重和允许轻微浮动(略小于 1 也按比例归一化),但不允许负数
    weights = [w_lev, w_jw, w_jaccard]
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("at least one weight must be positive")

    lev_sim = levenshtein_similarity(name_a, name_b)
    jw_sim = jaro_winkler_similarity(name_a, name_b)
    jc_sim = char_jaccard(name_a, name_b)

    score = (w_lev * lev_sim + w_jw * jw_sim + w_jaccard * jc_sim) / weight_sum

    if abs(len(name_a) - len(name_b)) > length_penalty_threshold:
        score *= length_penalty_factor

    # 数值夹紧,避免浮点漂移出 [0, 1]
    if score < 0.0:
        score = 0.0
    elif score > 1.0:
        score = 1.0
    return score


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组基础自测,全部通过返回 True。

    测试策略:
        * 完全相同 → 必须返回 1.0
        * 简繁差异、单字同音替换、间隔符差异、OCR 误差
          → 返回值应明显高于 0(应被 L3 召回)
        * 长度严重不一致(短姓串 vs 嵌同前缀长串)
          → 返回值应明显低于 0.5(应被 L3 阈值过滤)
        * 边界(空串) → 1.0 / 0.0
    """
    # (a, b, score_floor, score_ceiling, 说明)
    cases: list[tuple[str, str, float, float, str]] = [
        ("王晓明", "王晓明", 1.0, 1.0, "完全相同"),
        ("王晓明", "王小明", 0.55, 0.90, "中间字同音替换,1 字符编辑距离"),
        ("尉迟军", "尉迟君", 0.55, 0.90, "末字同音/近形替换,1 字符编辑距离"),
        ("买买提艾力", "买买提·艾力", 0.70, 1.0, "间隔符差异,1 字符编辑距离"),
        ("陈大文", "陳大文", 0.50, 1.0, "简繁差异(归一化前)"),
        ("梁国梁", "樑国梁", 0.55, 0.90, "OCR 误差(梁→樑)"),
        ("李娜", "李娜娃哈哈学院分院长", 0.0, 0.45, "长度差 > 2 触发降权,应被阈值过滤"),
        ("", "", 1.0, 1.0, "两串皆空"),
        ("张三", "", 0.0, 0.0, "一空一非空"),
    ]

    ok = True
    for a, b, floor, ceil, note in cases:
        score = normalized_name_similarity(a, b)
        in_range = floor <= score <= ceil
        flag = "PASS" if in_range else "FAIL"
        if not in_range:
            ok = False
        print(
            f"  [{flag}] '{a}' vs '{b}' → score={score:.4f} "
            f"(expected {floor}~{ceil})  {note}"
        )

    # 单点函数
    print("  --- 单点函数 ---")
    print(f"  lev('kitten','sitting')={levenshtein_distance('kitten', 'sitting')} (expect 3)")
    print(f"  lev_sim('kitten','sitting')={levenshtein_similarity('kitten', 'sitting'):.4f}")
    print(f"  jw('MARTHA','MARHTA')={jaro_winkler_similarity('MARTHA', 'MARHTA'):.4f} (expect ~0.9611)")
    print(f"  jc('abc','cba')={char_jaccard('abc', 'cba'):.4f} (expect 1.0 — same char set)")
    print(f"  jc('王小明','王晓')={char_jaccard('王小明', '王晓'):.4f}")
    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys

    print("=== src.match.distance self-test ===")
    success = _self_test()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
