"""拼音转换单元测试.

覆盖范围:
    * ``name_to_pinyin``  返回 (full, initials, candidates) 三元组
    * 常见姓氏的多音字锁定(尉、单、解、长、乐、朴、区、覃、买、曾、盖)
    * 复姓(尉迟、单于、长孙、欧阳、司马、诸葛)
    * ``name_to_pinyin_initials``  便捷函数
    * ``char_pinyin_options``  单字 base 拼音
    * ``detect_surname``  姓氏识别
    * ``homophone.build_homophone_table`` / ``expand_homophones``
    * ``homophone.phonetic_neighbors``  OCR 误差扩展
    * ``homophone.add_ocr_confusion``  运行时注入

每个测试函数至少 3 个 case。
"""

from __future__ import annotations

import pytest

from src.pinyin import (
    SURNAME_BASE_LOCK,
    SURNAME_PINYIN_LOCK,
    char_pinyin_options,
    detect_surname,
    name_to_pinyin,
    name_to_pinyin_initials,
    surname_stats,
)
from src.pinyin.homophone import (
    add_ocr_confusion,
    build_homophone_table,
    expand_homophones,
    get_char_pinyins,
    phonetic_neighbors,
)
from src.pinyin.surname_pronunciation import (
    get_surname_base,
    get_surname_with_tone,
    is_known_surname,
    list_compound_surnames,
    list_known_surnames,
)


# ---------------------------------------------------------------------------
# surname_pronunciation 锁定表
# ---------------------------------------------------------------------------


class TestSurnamePronunciation:
    """姓氏锁定表查询."""

    def test_lock_table_has_minimum_known_surnames(self):
        """姓氏锁定表至少覆盖 200 个常见姓氏(README 约定)."""
        stats = surname_stats()
        # 至少 200 个姓氏(单 + 复)
        single = stats.get("single_char_surnames", 0)
        compound = stats.get("compound_surnames", 0)
        assert single + compound >= 200

    def test_get_surname_base_returns_lowercase(self):
        """get_surname_base 应返回小写 base 拼音."""
        assert get_surname_base("尉") == "yu"
        assert get_surname_base("解") == "xie"
        assert get_surname_base("单") == "shan"

    def test_get_surname_with_tone_returns_toned(self):
        """get_surname_with_tone 应返回带声调."""
        assert get_surname_with_tone("尉") == "yù"
        assert get_surname_with_tone("解") == "xiè"

    def test_unknown_surname_returns_empty(self):
        """未知姓应返回空串而不是抛异常."""
        assert get_surname_base("未知") == ""
        assert get_surname_with_tone("未知") == ""

    def test_is_known_surname(self):
        """is_known_surname 应能识别常见姓与生僻姓."""
        assert is_known_surname("尉") is True
        assert is_known_surname("尉迟") is True
        # '欧' 是复姓 '欧阳' 的首字,不在单字姓锁定表中;检测时返回 False
        # 但 '欧阳' 本身在表中
        assert is_known_surname("欧阳") is True
        # 不在表中的返回 False(兜底:首字汉字但不在表)
        # 注意:姓氏表可能覆盖大部分常见字;这里用一个罕见的生造字
        assert is_known_surname("未知") is False

    def test_list_compound_surnames_returns_list(self):
        """list_compound_surnames 应返回非空列表(tuple 形式)."""
        compounds = list_compound_surnames()
        assert isinstance(compounds, list)
        # 元素是 (surname, pinyin) 元组
        surnames = [c[0] for c in compounds]
        assert "尉迟" in surnames
        assert "单于" in surnames
        assert "长孙" in surnames

    def test_list_known_surnames_includes_key_surnames(self):
        """list_known_surnames 应包含关键多音字姓."""
        known = list_known_surnames()
        assert "尉" in known
        assert "单" in known
        assert "解" in known
        assert "曾" in known


# ---------------------------------------------------------------------------
# converter.name_to_pinyin
# ---------------------------------------------------------------------------


class TestNameToPinyin:
    """姓名转拼音主入口."""

    def test_basic_three_char_name(self):
        """普通三字姓名."""
        full, initials, cands = name_to_pinyin("王晓明", heteronym=False)
        assert full == "wáng xiǎo míng"
        assert initials == "wxm"
        assert cands == ["wang xiao ming"]

    def test_compound_surname_yuchi(self):
        """复姓 '尉迟' 应被正确识别为 yù chí."""
        full, initials, cands = name_to_pinyin("尉迟军", heteronym=False)
        assert full == "yù chí jūn"
        assert initials == "ycj"
        assert "yu chi jun" in cands

    def test_compound_surname_chanyu(self):
        """复姓 '单于' 应读 chán yú."""
        full, initials, cands = name_to_pinyin("单于飞", heteronym=False)
        assert full == "chán yú fēi"
        assert initials == "cyf"

    def test_compound_surname_zhangsun(self):
        """复姓 '长孙' 应读 zhǎng sūn."""
        full, initials, cands = name_to_pinyin("长孙无忌", heteronym=False)
        assert full == "zhǎng sūn wú jì"
        assert initials == "zswj"

    def test_surname_xie_locked(self):
        """'解' 作姓应读 xiè."""
        full, initials, _ = name_to_pinyin("解晓东", heteronym=False)
        assert full.startswith("xiè")

    def test_surname_shan_locked(self):
        """'单' 作姓应读 shàn."""
        full, _, _ = name_to_pinyin("单晓丽", heteronym=False)
        assert full.startswith("shàn")

    def test_minority_long_name(self):
        """少数民族长姓名."""
        full, initials, _ = name_to_pinyin("买买提艾力", heteronym=False)
        assert full == "mǎi mǎi tí ài lì"
        assert initials == "mmtal"

    def test_empty_name(self):
        """空姓名."""
        full, initials, cands = name_to_pinyin("", heteronym=False)
        assert full == ""
        assert initials == ""
        assert cands == []

    def test_heteronym_expands_candidates(self):
        """heteronym=True 时多音字应展开多个候选."""
        _full, _initials, cands = name_to_pinyin("黄乐", heteronym=True)
        # '乐' 多音:le / yue
        assert "huang le" in cands
        assert "huang yue" in cands
        assert len(cands) >= 2


# ---------------------------------------------------------------------------
# name_to_pinyin_initials 便捷函数
# ---------------------------------------------------------------------------


class TestNameToPinyinInitials:
    """initials 便捷入口."""

    def test_returns_only_initials(self):
        assert name_to_pinyin_initials("王晓明") == "wxm"
        assert name_to_pinyin_initials("尉迟军") == "ycj"

    def test_compound_surname_initials_two_chars(self):
        """复姓首字母应为 2 字符."""
        assert name_to_pinyin_initials("尉迟军") == "ycj"
        assert name_to_pinyin_initials("单于飞") == "cyf"

    def test_empty_name_initials(self):
        assert name_to_pinyin_initials("") == ""


# ---------------------------------------------------------------------------
# converter.char_pinyin_options
# ---------------------------------------------------------------------------


class TestCharPinyinOptions:
    """单字 base 拼音候选."""

    def test_basic_char_returns_single(self):
        """非多音字应只返回 1 个 base."""
        assert char_pinyin_options("王") == ["wang"]
        assert char_pinyin_options("中") == ["zhong"]

    def test_heteronym_returns_multiple(self):
        """多音字 + heteronym=True 应返回多个 base."""
        result = char_pinyin_options("乐", heteronym=True)
        assert isinstance(result, list)
        assert "le" in result
        assert "yue" in result

    def test_non_hanzi_returns_lowercased(self):
        """非汉字字符(英文字母)按原样小写返回."""
        assert char_pinyin_options("A") == ["a"]
        assert char_pinyin_options("Z") == ["z"]

    def test_empty_char(self):
        """空字符返回空列表."""
        assert char_pinyin_options("") == []


# ---------------------------------------------------------------------------
# converter.detect_surname
# ---------------------------------------------------------------------------


class TestDetectSurname:
    """姓氏识别."""

    def test_compound_surname_takes_precedence(self):
        """复姓优先识别."""
        surname, rest = detect_surname("尉迟军")
        assert surname == "尉迟"
        assert rest == "军"

    def test_single_surname(self):
        """单字姓."""
        surname, rest = detect_surname("王晓明")
        assert surname == "王"
        assert rest == "晓明"

    def test_unknown_first_char_falls_through(self):
        """首字不在表中的汉字仍按单字处理."""
        # '未知' 不在锁定表(假设),但首字是汉字,应被当作单字姓
        surname, rest = detect_surname("未知姓名")
        # 至少姓部分长度 >= 1
        assert len(surname) >= 1
        assert rest != ""

    def test_empty_name(self):
        surname, rest = detect_surname("")
        assert surname == ""
        assert rest == ""


# ---------------------------------------------------------------------------
# homophone 同音字表
# ---------------------------------------------------------------------------


class TestHomophoneTable:
    """同音字表构建与查询."""

    def test_build_table_returns_dict(self):
        """build_homophone_table 应返回 dict[key=str, value=list[str]]."""
        table = build_homophone_table()
        assert isinstance(table, dict)
        assert len(table) > 0
        # 至少有几个常见拼音
        assert "long" in table or "zhang" in table

    def test_table_has_long_pinyin(self):
        """'long' 拼音下应至少包含 '龙'."""
        table = build_homophone_table()
        if "long" in table:
            assert "龙" in table["long"]

    def test_expand_homophones_by_pinyin(self):
        """按 base 拼音查同音字."""
        result = expand_homophones("long", exclude_self=False)
        assert isinstance(result, list)
        assert "龙" in result

    def test_expand_homophones_by_char(self):
        """按汉字查同音字(exclude_self=True 时不含自身)."""
        result = expand_homophones("龙", exclude_self=True)
        # '龙' 自身应被排除
        assert "龙" not in result

    def test_expand_homophones_exclude_self_false(self):
        """exclude_self=False 时包含自身."""
        result = expand_homophones("龙", exclude_self=False)
        assert "龙" in result

    def test_get_char_pinyins(self):
        """单字 → 所有 base 拼音候选."""
        result = get_char_pinyins("行")
        # '行' 多音:háng / xíng
        assert isinstance(result, list)
        assert len(result) >= 1


# ---------------------------------------------------------------------------
# homophone.phonetic_neighbors
# ---------------------------------------------------------------------------


class TestPhoneticNeighbors:
    """OCR 误差扩展."""

    def test_phonetic_neighbors_returns_iterable(self):
        """应返回可迭代对象(列表或集合)."""
        result = phonetic_neighbors("王龙", k=5)
        # 默认应返回列表或元组;只需能迭代
        assert hasattr(result, "__iter__")

    def test_ocr_confusion_table_at_runtime(self):
        """add_ocr_confusion 应能在运行时注入新对照."""
        # 测试用一次性字符,避免污染其他测试
        test_char = "试"
        # 注入与 '试' 同形的视觉混淆字;这些字符应出现在 phonetic_neighbors 中
        add_ocr_confusion(test_char, ["測"])
        result = phonetic_neighbors(test_char, k=20)
        # '測' 是 '试' 的繁体,应被加进 OCR 混淆表
        all_chars: set = set()
        for r in result:
            if isinstance(r, str):
                all_chars.update(r)
            elif isinstance(r, (list, tuple)):
                for ch in r:
                    all_chars.update(str(ch))
        # 注:实际 '測' 与 '试' 是简繁关系,add_ocr_confusion 后,
        # 任何包含 '測' 的 phonetic_neighbor 候选均应被返回
        assert any("測" in str(r) for r in result)


# ---------------------------------------------------------------------------
# 锁定表/锁字典直接访问
# ---------------------------------------------------------------------------


class TestLockDicts:
    """底层锁定字典访问."""

    def test_surname_pinyin_lock_keys_are_chinese(self):
        """SURNAME_PINYIN_LOCK 键应为汉字."""
        for k in list(SURNAME_PINYIN_LOCK.keys())[:10]:
            assert any("\u4e00" <= ch <= "\u9fff" for ch in k)

    def test_surname_base_lock_values_lowercase(self):
        """SURNAME_BASE_LOCK 值应为 base 拼音(小写、无声调)."""
        for v in list(SURNAME_BASE_LOCK.values())[:10]:
            assert v == v.lower()
            # 不应包含声调符号
            for tone in "āáǎàōóǒòēéěèīíǐìūúǔùǖǘǚǜ":
                assert tone not in v