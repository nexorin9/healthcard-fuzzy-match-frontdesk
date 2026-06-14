"""姓名归一化:全角/半角、间隔符、中点、简繁转换.

核心入口:
- :func:`normalize_name`  返回最简形式的归一化字符串
- :func:`normalize_name_with_variants`  返回 ``(normalized, [simp, trad])``,
  其中 ``normalized`` 为简体形态(用于匹配键),variants 提供简/繁两侧候选(用于跨院比对).

设计原则:
- 不修改 unicode 字符语义(不强行把姓氏做同音字替换);
- 仅做『等价字面』层面的归一化,以便后续拼音/编辑距离在同一基线上工作;
- 单例缓存 opencc 转换器(避免每次重建的开销).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, List, Tuple

import opencc


# ---------------------------------------------------------------------------
# 常量与字符表
# ---------------------------------------------------------------------------

# 中点 '·'(U+00B7)与全角中点 '・'(U+30FB)是少数民族姓名最常见的分隔符.
# 前台录入/读卡器/OCR 经常会把它们替换成空格、消失或重复出现.
_DOT_CHARS = ("\u00b7", "\u30fb")  # '·' '・'

# 全角空格 U+3000 与半角空格在视觉上等价,但搜索/索引会当成不同字符.
# 这里把它们一并折叠为单个半角空格.
_FULL_WIDTH_SPACE = "\u3000"  # '　'

# 把『半角空格 / 全角空格 / 中点 / 全角中点』统一视作名字内部可接受的间隔符,
# 后续归一化为单个半角空格,以便 '买买提·艾力' == '买买提 艾力' == '买买提  艾力'.
_SEPARATOR_PATTERN = re.compile(
    r"[\s\u00b7\u30fb\u3000]+",
)

# 名字内允许出现的字符(粗略白名单),仅用于断言与演示自测.
# 这里不强制,仅作 docstring 说明.

# OpenCC 转换模式名(简体→繁体 / 繁体→简体).
_OPENCC_S2T = "s2t"
_OPENCC_T2S = "t2s"


# ---------------------------------------------------------------------------
# OpenCC 单例(避免每次重建的开销)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _get_opencc_converter(mode: str) -> "opencc.OpenCC":
    """获取(并缓存)OpenCC 转换器实例.

    ``lru_cache`` 在进程内只会真正构造两次:一次 s2t、一次 t2s,后续调用 O(1)。
    """
    if mode not in (_OPENCC_S2T, _OPENCC_T2S):
        raise ValueError(f"unsupported opencc mode: {mode!r}")
    return opencc.OpenCC(mode)


def _opencc_s2t(text: str) -> str:
    """简体 → 繁体(单例包装)."""
    return _get_opencc_converter(_OPENCC_S2T).convert(text)


def _opencc_t2s(text: str) -> str:
    """繁体 → 简体(单例包装)."""
    return _get_opencc_converter(_OPENCC_T2S).convert(text)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _strip_interpunction(text: str) -> str:
    """去除首尾的『空白 + 间隔符 + 中点』.

    名字中间的间隔符会被保留(供后续判定『是否含分隔符的复姓/少数民族名』),
    但首尾的会被去掉,因为它们通常来自用户手抖、复制粘贴或读卡器误差.
    """
    if not text:
        return text

    # 构造一个『前导可剥字符集合』:空白 + 全角空格 + 中点 + 全角中点
    left_strip_chars = _FULL_WIDTH_SPACE + "".join(_DOT_CHARS) + " "
    right_strip_chars = left_strip_chars

    return text.strip(left_strip_chars).strip(right_strip_chars)


def _full_to_half(text: str) -> str:
    """把全角 ASCII(U+FF01–U+FF5E)映射回半角.

    注意:本函数仅处理『全角英文/数字/常见标点的归一化』,不处理汉字.
    中文汉字本身就只有一种宽度,无需转换.
    """
    result_chars: List[str] = []
    for ch in text:
        code_point = ord(ch)
        # 全角 ASCII 区段:FF01 (！) ~ FF5E (~)
        if 0xFF01 <= code_point <= 0xFF5E:
            result_chars.append(chr(code_point - 0xFEE0))
        else:
            result_chars.append(ch)
    return "".join(result_chars)


def _fold_separators(text: str) -> str:
    """把连续的『空格 / 全角空格 / 中点 / 全角中点』折叠为单个半角空格."""

    return _SEPARATOR_PATTERN.sub(" ", text)


def _collapse_internal_spaces(text: str) -> str:
    """在已折叠后,再把多空格折叠为单空格(防御性二次处理)."""
    return re.sub(r" {2,}", " ", text).strip()


def _normalize_unicode_form(text: str) -> str:
    """应用 NFKC 规范化,处理兼容字符(如全角字母数字 → 半角)."""
    return unicodedata.normalize("NFKC", text)


# ---------------------------------------------------------------------------
# 对外主入口
# ---------------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """把姓名归一化为『简体形式 + 半角间隔 + 折叠空格』的标准字符串.

    处理顺序(链式):
        1. NFKC unicode 形式
        2. 全角 → 半角(ASCII 区段)
        3. 去除首尾空白与间隔符
        4. 折叠中点/全角空格/半角空格为单一半角空格
        5. 繁体 → 简体(确保输出是简体形式)

    示例::

        >>> normalize_name("买买提·艾力")
        '买买提 艾力'
        >>> normalize_name("買買提·艾力")
        '买买提 艾力'
        >>> normalize_name("  王小明  ")
        '王小明'
        >>> normalize_name("Ｍａｒｙ")
        'Mary'

    注意:返回的字符串**不含**原始中点.若需要保留『含间隔符的少数民族姓名』
    作为独立形态,请改用 :func:`normalize_name_with_variants` 并自己处理列表.
    """
    if not name:
        return ""

    text = _normalize_unicode_form(name)
    text = _full_to_half(text)
    text = _strip_interpunction(text)
    text = _fold_separators(text)
    text = _collapse_internal_spaces(text)
    text = _opencc_t2s(text)
    return text


def normalize_name_with_variants(name: str) -> Tuple[str, List[str]]:
    """返回 ``(normalized, variants)``.

    ``normalized`` 是 :func:`normalize_name` 的结果(简体形态,用作匹配键);
    ``variants`` 包含『简 + 繁』两侧形态(去重、去空白),便于跨院比对:
        - 当前主索引可能存的是简体名(广东/北京多数医院);
        - 也可能存的是繁体名(港式医院、华侨医院、部分老 HIS);
        - 还可能存的是带中点的少数民族名.

    参数:
        name:  原始输入字符串(可能是简繁混合、带间隔符等)

    返回:
        ``(normalized, variants)`` 其中 variants 是有序列表(短→长,去重).
    """
    if not name:
        return "", []

    # 先做基础归一化,得到简体形态
    simp = normalize_name(name)

    # 在归一化前(含中点/间隔符)做一次繁简反向,得到繁体形态
    text_raw = _normalize_unicode_form(name)
    text_raw = _full_to_half(text_raw)
    text_raw = _strip_interpunction(text_raw)
    text_raw = _fold_separators(text_raw)
    text_raw = _collapse_internal_spaces(text_raw)
    trad = _opencc_s2t(text_raw)

    # 合并去重、过滤空白
    seen: List[str] = []
    for cand in (simp, trad):
        if cand and cand not in seen:
            seen.append(cand)
    seen.sort(key=len)
    return simp, seen


def normalize_name_set(name: str) -> List[str]:
    """便捷函数:直接返回 variants 列表(去除 normalized 第一项冗余)."""
    _normalized, variants = normalize_name_with_variants(name)
    return variants


# ---------------------------------------------------------------------------
# 自测入口(``python -m src.normalize.name``)
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """内联自测:验证常见边角输入的归一化结果.

    不依赖 pytest,作为模块导入时的演示与 smoke test。
    """
    cases: List[Tuple[str, str]] = [
        # (输入, 期望归一化输出)
        ("买买提·艾力", "买买提 艾力"),
        ("買買提·艾力", "买买提 艾力"),
        ("  王小明  ", "王小明"),
        ("王　小　明", "王 小 明"),
        ("Ｍａｒｙ", "Mary"),
        ("陈大文", "陈大文"),
        ("陳大文", "陈大文"),
        ("李.小龙", "李.小龙"),  # 半角点不属于中点,保留(由调用方决定是否再处理)
        ("", ""),
    ]
    print("== normalize_name 自测 ==")
    failures = 0
    for raw, expected in cases:
        actual = normalize_name(raw)
        ok = actual == expected
        flag = "OK " if ok else "FAIL"
        print(f"  [{flag}] {raw!r:30s} -> {actual!r:25s} (期望 {expected!r})")
        if not ok:
            failures += 1

    print()
    print("== normalize_name_with_variants 自测 ==")
    variant_cases = ["买买提·艾力", "陳大文", "王　小　明"]
    for raw in variant_cases:
        norm, variants = normalize_name_with_variants(raw)
        print(f"  输入: {raw!r}")
        print(f"    normalized: {norm!r}")
        print(f"    variants:   {variants}")
    print()
    if failures:
        raise SystemExit(f"自测失败 {failures} 项")


if __name__ == "__main__":  # pragma: no cover
    _self_test()
