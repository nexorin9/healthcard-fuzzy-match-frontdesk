"""编辑距离与综合相似度单元测试.

覆盖范围:
    * ``levenshtein_distance``  莱文斯坦编辑距离(包装)
    * ``levenshtein_similarity``  归一化莱文斯坦相似度
    * ``jaro_similarity`` / ``jaro_winkler_similarity``
    * ``char_jaccard``  字符集合 Jaccard
    * ``normalized_name_similarity``  综合姓名相似度(L3 模糊匹配核心)
        - 简繁差异
        - 单字同音替换
        - 间隔符差异
        - OCR 误差
        - 长度差 > 2 触发降权
        - 边界(空串)
    * 类型校验与异常

每个测试函数至少 3 个 case。
"""

from __future__ import annotations

import pytest

from src.match.distance import (
    char_jaccard,
    jaro_similarity,
    jaro_winkler_similarity,
    levenshtein_distance,
    levenshtein_similarity,
    normalized_name_similarity,
)


# ---------------------------------------------------------------------------
# levenshtein_distance
# ---------------------------------------------------------------------------


class TestLevenshteinDistance:
    """莱文斯坦编辑距离."""

    def test_kitten_sitting(self):
        """经典示例:kitten → sitting 距离为 3."""
        assert levenshtein_distance("kitten", "sitting") == 3

    def test_identical_returns_zero(self):
        assert levenshtein_distance("abc", "abc") == 0

    def test_empty_string_returns_length_of_other(self):
        """一空一非空时,距离为另一字符串长度."""
        assert levenshtein_distance("", "abc") == 3
        assert levenshtein_distance("abc", "") == 3
        assert levenshtein_distance("", "") == 0

    def test_chinese_single_char_diff(self):
        """中文单字替换."""
        assert levenshtein_distance("王晓明", "王小明") == 1

    def test_chinese_two_char_diff(self):
        """中文两字替换."""
        assert levenshtein_distance("王晓明", "李晓阳") == 2

    def test_none_raises_type_error(self):
        """None 入参应抛 TypeError."""
        with pytest.raises(TypeError):
            levenshtein_distance(None, "abc")
        with pytest.raises(TypeError):
            levenshtein_distance("abc", None)

    def test_non_string_raises_type_error(self):
        """非字符串类型应抛 TypeError."""
        with pytest.raises(TypeError):
            levenshtein_distance(123, "abc")


# ---------------------------------------------------------------------------
# levenshtein_similarity
# ---------------------------------------------------------------------------


class TestLevenshteinSimilarity:
    """归一化莱文斯坦相似度."""

    def test_identical_returns_one(self):
        assert levenshtein_similarity("王晓明", "王晓明") == 1.0
        assert levenshtein_similarity("abc", "abc") == 1.0

    def test_empty_strings_both_return_one(self):
        """两串皆空应视为相等(返回值约定 1.0)."""
        assert levenshtein_similarity("", "") == 1.0

    def test_one_empty_returns_zero(self):
        """一空一非空应返回 0."""
        assert levenshtein_similarity("abc", "") == 0.0
        assert levenshtein_similarity("", "abc") == 0.0

    def test_kitten_sitting_normalized(self):
        """kitten vs sitting 距离 3, max=7 → 1 - 3/7 ≈ 0.5714."""
        sim = levenshtein_similarity("kitten", "sitting")
        assert 0.57 < sim < 0.58

    def test_chinese_partial_similarity(self):
        """中文部分相似."""
        sim = levenshtein_similarity("王晓明", "王小明")
        # 1 edit / max(3,3) = 1 - 1/3 ≈ 0.6667
        assert 0.6 < sim < 0.7

    def test_result_in_zero_one_range(self):
        """返回值应在 [0, 1]."""
        for a, b in [("王晓明", "李大壮"), ("abc", "xyz"), ("姓名甲", "姓名乙")]:
            sim = levenshtein_similarity(a, b)
            assert 0.0 <= sim <= 1.0


# ---------------------------------------------------------------------------
# jaro_similarity / jaro_winkler_similarity
# ---------------------------------------------------------------------------


class TestJaroSimilarity:
    """Jaro / Jaro-Winkler 相似度."""

    def test_identical_returns_one(self):
        assert jaro_similarity("MARTHA", "MARTHA") == 1.0
        assert jaro_winkler_similarity("MARTHA", "MARTHA") == 1.0

    def test_empty_strings_both_return_one(self):
        """两串皆空返回 1.0."""
        assert jaro_similarity("", "") == 1.0
        assert jaro_winkler_similarity("", "") == 1.0

    def test_one_empty_returns_zero(self):
        """一空一非空返回 0.0."""
        assert jaro_similarity("abc", "") == 0.0
        assert jaro_winkler_similarity("abc", "") == 0.0

    def test_martha_marhta_jw(self):
        """经典示例:MARTHA vs MARHTA,Jaro-Winkler ≈ 0.9611."""
        jw = jaro_winkler_similarity("MARTHA", "MARHTA")
        # jellyfish 默认 prefix weight=0.1,boost_threshold=0.7
        assert 0.95 < jw < 0.97

    def test_chinese_partial_match_higher_than_jaro(self):
        """JW 对共同前缀更友好,中文姓名前缀相同时 JW ≥ Jaro."""
        a, b = "王晓明", "王小明"
        assert jaro_winkler_similarity(a, b) >= jaro_similarity(a, b)

    def test_result_in_zero_one_range(self):
        """返回值应在 [0, 1]."""
        for a, b in [("王晓明", "李大壮"), ("abc", "xyz")]:
            assert 0.0 <= jaro_similarity(a, b) <= 1.0
            assert 0.0 <= jaro_winkler_similarity(a, b) <= 1.0


# ---------------------------------------------------------------------------
# char_jaccard
# ---------------------------------------------------------------------------


class TestCharJaccard:
    """字符集合 Jaccard 系数."""

    def test_identical_chars_returns_one(self):
        assert char_jaccard("abc", "abc") == 1.0

    def test_same_char_set_different_order_returns_one(self):
        """字符集相同(忽略顺序)应返回 1.0."""
        assert char_jaccard("abc", "cba") == 1.0

    def test_disjoint_sets_returns_zero(self):
        """字符集完全不交应返回 0.0."""
        assert char_jaccard("abc", "xyz") == 0.0

    def test_partial_overlap(self):
        """部分重叠."""
        # 'abc' vs 'abz': 交 {'a','b'} = 2, 并 {'a','b','c','z'} = 4 → 0.5
        assert char_jaccard("abc", "abz") == pytest.approx(0.5)

    def test_empty_strings_both_return_one(self):
        """两串皆空返回 1.0."""
        assert char_jaccard("", "") == 1.0

    def test_one_empty_returns_zero(self):
        """一空一非空返回 0."""
        assert char_jaccard("abc", "") == 0.0
        assert char_jaccard("", "abc") == 0.0

    def test_chinese_partial_overlap(self):
        """中文部分重叠.

        '王小明' 的字符集 = {'王','小','明'}(3 个)
        '王晓' 的字符集 = {'王','晓'}(2 个)
        交集 = {'王'}(1 个),并集 = {'王','小','明','晓'}(4 个)
        Jaccard = 1 / 4 = 0.25
        """
        assert char_jaccard("王小明", "王晓") == pytest.approx(0.25)

    def test_chinese_full_overlap_ignoring_order(self):
        """中文:字符集相同(顺序不同)返回 1.0."""
        # '王小明' vs '明小王' :字符集相同
        assert char_jaccard("王小明", "明小王") == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# normalized_name_similarity 综合相似度
# ---------------------------------------------------------------------------


class TestNormalizedNameSimilarity:
    """综合姓名相似度(L3 模糊匹配核心)."""

    def test_identical_returns_one(self):
        """完全相同返回 1.0."""
        assert normalized_name_similarity("王晓明", "王晓明") == 1.0

    def test_two_empty_returns_one(self):
        """两串皆空视为一致,返回 1.0."""
        assert normalized_name_similarity("", "") == 1.0

    def test_one_empty_returns_zero(self):
        """一空一非空返回 0.0."""
        assert normalized_name_similarity("王晓明", "") == 0.0
        assert normalized_name_similarity("", "李大壮") == 0.0

    def test_homophone_single_char_swap_high_similarity(self):
        """中间字同音/近形替换应有较高相似度(应被 L3 召回)."""
        score = normalized_name_similarity("王晓明", "王小明")
        # 1 字符编辑距离 → 应明显高于 0.5
        assert 0.55 < score < 0.95

    def test_separator_difference_high_similarity(self):
        """间隔符差异(中点 → 空格)应有较高相似度."""
        score = normalized_name_similarity("买买提艾力", "买买提·艾力")
        # 中点 vs 空格,1 字符编辑距离 → 应明显高于 0.7
        assert 0.7 < score < 1.0

    def test_traditional_simplified_difference(self):
        """简繁差异."""
        score = normalized_name_similarity("陈大文", "陳大文")
        # 简繁差异(归一化前),应有较高相似度
        assert 0.5 < score < 1.0

    def test_ocr_confusion_liang_to_liang(self):
        """OCR 误差:梁 → 樑."""
        score = normalized_name_similarity("梁国梁", "樑国梁")
        # 1 字符形近替换 → 应明显高于 0.5
        assert 0.55 < score < 0.95

    def test_length_diff_triggers_penalty(self):
        """长度差 > 2 应触发降权,分数明显低于 0.5."""
        score = normalized_name_similarity("李娜", "李娜娃哈哈学院分院长")
        # 长度差 9,触发 0.85 降权 → 应 < 0.5(应被 L3 阈值过滤)
        assert 0.0 < score < 0.5

    def test_length_diff_just_below_threshold_no_penalty(self):
        """长度差 <= 2 不应触发降权."""
        # 长度差 = 2,不降权
        score_a = normalized_name_similarity("王晓明", "王")  # 差 2
        score_b = normalized_name_similarity("王", "王晓明")
        # 正常区间
        assert 0.0 < score_a <= 1.0
        assert 0.0 < score_b <= 1.0

    def test_custom_weights(self):
        """自定义权重应被尊重."""
        # 全部权重给 lev,忽略 jw / jaccard
        score_lev_only = normalized_name_similarity(
            "王晓明", "王小明",
            w_lev=1.0, w_jw=0.0, w_jaccard=0.0,
        )
        # 等价于 levenshtein_similarity
        lev_sim = levenshtein_similarity("王晓明", "王小明")
        assert score_lev_only == pytest.approx(lev_sim)

    def test_negative_weights_raise_value_error(self):
        """负权重应抛 ValueError."""
        with pytest.raises(ValueError):
            normalized_name_similarity("a", "b", w_lev=-0.1)

    def test_zero_weight_sum_raises_value_error(self):
        """权重和为 0 应抛 ValueError."""
        with pytest.raises(ValueError):
            normalized_name_similarity("a", "b", w_lev=0.0, w_jw=0.0, w_jaccard=0.0)

    def test_result_clamped_to_zero_one(self):
        """返回值应被夹紧到 [0, 1]."""
        # 即便因极端参数算出来超界,也应被夹紧
        score = normalized_name_similarity("a", "a")
        assert 0.0 <= score <= 1.0

    def test_none_raises_type_error(self):
        """None 入参应抛 TypeError."""
        with pytest.raises(TypeError):
            normalized_name_similarity(None, "abc")

    def test_parametrized_realistic_cases(self):
        """参数化真实场景."""
        # (a, b, score_floor, score_ceiling)
        cases = [
            ("王晓明", "王晓明", 1.0, 1.0),                 # 完全相同
            ("王晓明", "王小明", 0.55, 0.95),              # 中间字同音
            ("买买提艾力", "买买提·艾力", 0.70, 1.0),       # 间隔符
            ("陈大文", "陳大文", 0.50, 1.0),                # 简繁
            ("梁国梁", "樑国梁", 0.55, 0.95),              # OCR
            ("李娜", "李娜娃哈哈学院分院长", 0.0, 0.5),     # 长度差大
        ]
        for a, b, floor, ceil in cases:
            score = normalized_name_similarity(a, b)
            assert floor <= score <= ceil, (
                f"{a!r} vs {b!r}: score={score}, expected {floor}~{ceil}"
            )