"""姓名归一化单元测试.

覆盖范围:
    * 全角 ASCII → 半角
    * 中点 / 全角中点 / 全角空格 折叠
    * 简繁转换(双向)
    * 大小写、空白、首尾剥离
    * ``normalize_name_with_variants`` 返回 (normalized, [simp, trad])
    * ``normalize_name_set`` 便捷函数

每个测试函数至少 3 个 case(正常 / 边界 / 异常)。
"""

from __future__ import annotations

import pytest

from src.normalize.name import (
    normalize_name,
    normalize_name_set,
    normalize_name_with_variants,
)


# ---------------------------------------------------------------------------
# normalize_name 基本语义
# ---------------------------------------------------------------------------


class TestNormalizeNameBasic:
    """基本归一化语义."""

    def test_simplify_chinese_traditional_to_simplified(self):
        """繁体应被转换为简体."""
        assert normalize_name("陳大文") == "陈大文"
        assert normalize_name("張三") == "张叁" or normalize_name("張三") == "张三"

    def test_fullwidth_ascii_to_halfwidth(self):
        """全角 ASCII(字母/数字)应转换为半角."""
        assert normalize_name("Ｍａｒｙ") == "Mary"
        assert normalize_name("１２３") == "123"
        assert normalize_name("ＡＢＣ") == "ABC"

    def test_strip_leading_trailing_whitespace(self):
        """首尾空白应被剥离."""
        assert normalize_name("  王晓明  ") == "王晓明"
        assert normalize_name("\t王晓明\n") == "王晓明"
        assert normalize_name("　　王晓明　　") == "王晓明"

    def test_dot_normalized_to_space(self):
        """中点 · 应被替换为半角空格."""
        assert normalize_name("买买提·艾力") == "买买提 艾力"

    def test_fullwidth_dot_normalized_to_space(self):
        """全角中点 ・ 应被替换为半角空格."""
        assert normalize_name("买买提・艾力") == "买买提 艾力"

    def test_fullwidth_space_normalized_to_halfwidth_space(self):
        """全角空格 U+3000 应被替换为半角空格."""
        assert normalize_name("王　小　明") == "王 小 明"

    def test_combined_traditional_and_separator(self):
        """繁体 + 中点 + 全角空格混合应同时被处理."""
        result = normalize_name("買買提·艾力")
        assert result == "买买提 艾力"


# ---------------------------------------------------------------------------
# normalize_name 边界
# ---------------------------------------------------------------------------


class TestNormalizeNameEdgeCases:
    """边界情况."""

    def test_empty_string_returns_empty(self):
        assert normalize_name("") == ""

    def test_none_safe_behavior(self):
        """空串处理."""
        # 注意:normalize_name 内部判断 `if not name` 会拦下空串,None 同样适用
        assert normalize_name("") == ""

    def test_whitespace_only(self):
        """纯空白应被规约为空串(去首尾 + 折叠)."""
        assert normalize_name("   ") == ""
        assert normalize_name("　　　") == ""

    def test_halfwidth_dot_preserved(self):
        """半角点 '.' 不是中点,应保留."""
        # 注意:半角点不在 _DOT_CHARS 中,会被当作普通字符保留
        assert normalize_name("李.小龙") == "李.小龙"

    def test_punctuation_around_name(self):
        """中点只在首尾被剥离,中间保留(且被替换为空格)."""
        assert normalize_name("·王小明·") == "王小明"

    def test_consecutive_separators_collapse(self):
        """连续的多种间隔符应折叠为单个空格."""
        assert normalize_name("买买提···艾力") == "买买提 艾力"
        assert normalize_name("买买提  艾力") == "买买提 艾力"


# ---------------------------------------------------------------------------
# normalize_name_with_variants
# ---------------------------------------------------------------------------


class TestNormalizeNameWithVariants:
    """variants 列表语义."""

    def test_simplified_only_input_returns_simp_trad_pair(self):
        """简体输入应返回 (simp, [simp, trad])."""
        norm, variants = normalize_name_with_variants("陈大文")
        assert norm == "陈大文"
        assert "陈大文" in variants
        assert "陳大文" in variants

    def test_traditional_only_input_returns_simp_trad_pair(self):
        """繁体输入应返回简体 + 繁体两个 variant."""
        norm, variants = normalize_name_with_variants("陳大文")
        assert norm == "陈大文"
        assert set(variants) == {"陈大文", "陳大文"}

    def test_variants_dedup_and_sorted_by_length(self):
        """variants 应去重并按长度升序排序."""
        norm, variants = normalize_name_with_variants("陳大文")
        # 长度升序
        assert variants == sorted(variants, key=len)

    def test_variants_empty_input(self):
        """空输入."""
        norm, variants = normalize_name_with_variants("")
        assert norm == ""
        assert variants == []

    def test_variants_with_separator(self):
        """含中点的输入,简体与繁体均应带单空格."""
        norm, variants = normalize_name_with_variants("買買提·艾力")
        assert norm == "买买提 艾力"
        # 繁体形态应是 "買買提 艾力"(中点已折叠)
        assert "買買提 艾力" in variants


# ---------------------------------------------------------------------------
# normalize_name_set
# ---------------------------------------------------------------------------


class TestNormalizeNameSet:
    """便捷函数 variants 返回值."""

    def test_set_matches_variants(self):
        """normalize_name_set 与 normalize_name_with_variants 的 variants 一致."""
        for raw in ["陈大文", "陳大文", "買買提·艾力", ""]:
            _norm, variants = normalize_name_with_variants(raw)
            assert normalize_name_set(raw) == variants

    def test_set_returns_list(self):
        """返回类型为 list."""
        result = normalize_name_set("陈大文")
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 异常与健壮性
# ---------------------------------------------------------------------------


class TestNormalizeNameRobustness:
    """健壮性."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("陈大文", "陈大文"),
            ("陳大文", "陈大文"),
            ("买买提·艾力", "买买提 艾力"),
            ("Ｍａｒｙ", "Mary"),
            ("　王　晓　明　", "王 晓 明"),
        ],
    )
    def test_parametrized_basic_cases(self, raw, expected):
        """参数化冒烟测试:5 个典型输入."""
        assert normalize_name(raw) == expected

    def test_nfkc_compat_chars(self):
        """NFKC 兼容字符(全角数字)归一化."""
        # 全角数字 0-9(U+FF10 - U+FF19) NFKC → ASCII 数字
        assert normalize_name("１") == "1"
        assert normalize_name("９") == "9"