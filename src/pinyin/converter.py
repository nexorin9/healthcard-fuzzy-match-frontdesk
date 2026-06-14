"""拼音转换:汉字→拼音 / 声母,带姓氏多音字锁定.

核心入口
--------

- :func:`name_to_pinyin`  返回 ``(full_pinyin, initials, candidates)``:
    - ``full_pinyin``  : 全拼(带声调,空格分隔) — 用于显示/对账
    - ``initials``     : 拼音首字母串(连续无空格) — 用于 L2/L3 索引键
    - ``candidates``   : 候选集(包含多音字分支,扁平化后去重),供匹配层打分
- :func:`name_to_pinyin_initials`  便捷函数,只返回 initials

姓氏处理
--------

1. 先尝试匹配复姓(2 字,如 ``尉迟`` / ``单于`` / ``长孙``);
2. 再尝试匹配单字姓(``王`` / ``李`` / ``解`` / ``尉`` …);
3. 若匹配,使用 :mod:`surname_pronunciation` 的锁定读音(覆盖
   ``pypinyin`` 默认值);
4. 名字部分使用 :func:`pypinyin.lazy_pinyin` 默认行为(单读音);
   当 ``heteronym=True`` 时,返回所有多音候选,供 L3 模糊匹配扩展.

设计取舍
--------

- 默认 **不** 启用 ``heteronym``,因为前台场景下『主流读音』召回率
  更高,L2 强匹配也用主流读音;候选集可由调用方在需要时打开
  ``heteronym=True`` 重新获取.
- 锁定表只覆盖『作姓氏的读音』;不修改名字部分.
- 返回的 ``candidates`` 是『所有可能的拼音序列组合的扁平展开』:
  如 ``尉迟**军**``(军可能读 jūn 或 yùn),candidates 形如
  ``['yù chí jūn', 'yù chí yùn']``.
"""

from __future__ import annotations

from itertools import product
from typing import List, Tuple

from pypinyin import lazy_pinyin, Style

from .surname_pronunciation import (
    COMPOUND_SURNAME_BASE,
    SURNAME_BASE_LOCK,
    SURNAME_PINYIN_LOCK,
    _strip_tone,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _to_initials(pinyin_tokens: List[str]) -> str:
    """从拼音 token 列表提取首字母;遇到空 token 跳过.

    token 可能含空格(复姓 base 拼音如 ``"yu chi"``),内部先 split.

    >>> _to_initials(["yù chí", "jūn"])
    'ycj'
    """
    out: List[str] = []
    for tok in pinyin_tokens:
        if not tok:
            continue
        for sub in tok.split():
            if sub:
                out.append(sub[0])
    return "".join(out)


def _is_hanzi(ch: str) -> bool:
    """粗略判断是否汉字(在 CJK 统一汉字基本区与扩展 A 内)."""
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF          # CJK 基本
        or 0x3400 <= code <= 0x4DBF       # CJK 扩展 A
        or 0x20000 <= code <= 0x2A6DF     # CJK 扩展 B(罕用)
        or 0xF900 <= code <= 0xFAFF       # CJK 兼容
    )


# ---------------------------------------------------------------------------
# 姓氏识别
# ---------------------------------------------------------------------------


def detect_surname(name: str) -> Tuple[str, str]:
    """从姓名(已归一化,不含中点)前部识别姓氏段.

    返回 ``(surname_str, rest_str)``:
        - ``surname_str``  识别出的姓氏(可能为空,表示无法识别)
        - ``rest_str``     名字的剩余部分

    识别顺序:
        1. 复姓(2 字,优先长复姓)
        2. 单字姓(1 字)
        3. 兜底:若首字是汉字但不在锁定表,仍按单字处理(交给 pypinyin)
    """
    if not name:
        return "", ""

    # 优先复姓
    for length in (2, 3):  # 大部分为 2 字;预留 3 字『禤/鲜于』等扩展
        if len(name) >= length:
            head = name[:length]
            if head in COMPOUND_SURNAME_BASE or head in SURNAME_PINYIN_LOCK:
                return head, name[length:]

    # 单字姓
    if name[0] in SURNAME_PINYIN_LOCK:
        return name[0], name[1:]

    # 兜底:首字是汉字但不是已知姓,仍按"首字做姓"处理(避免把名字全压成 base)
    if _is_hanzi(name[0]):
        return name[0], name[1:]

    return "", name[1:]


# ---------------------------------------------------------------------------
# 单字/单字 base 拼音
# ---------------------------------------------------------------------------


def char_pinyin_options(ch: str, heteronym: bool = False) -> List[str]:
    """返回单字的可能 base 拼音(无声调).

    ``heteronym=False``  返回 ``['yan']``(一个);
    ``heteronym=True``  返回 ``['yan', 'yin']``(多音字会展开).
    """
    if not ch:
        return []
    if not _is_hanzi(ch):
        # 非汉字:按原样返回(英文/数字/标点)
        return [ch.lower()]

    if heteronym:
        # pypinyin.pinyin 返回 [[...]] 嵌套,多音字展开
        from pypinyin import pinyin as _pinyin

        candidates = _pinyin(ch, heteronym=True, style=Style.NORMAL)
        if not candidates or not candidates[0]:
            return []
        # 去除声调
        return [_strip_tone(t) for t in candidates[0]]
    else:
        from pypinyin import pinyin as _pinyin

        candidates = _pinyin(ch, heteronym=False, style=Style.NORMAL)
        if not candidates or not candidates[0]:
            return []
        return [_strip_tone(candidates[0][0])]


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def name_to_pinyin(
    name: str,
    heteronym: bool = False,
) -> Tuple[str, str, List[str]]:
    """把姓名转拼音,返回 ``(full_pinyin_with_tone, initials, candidate_set)``.

    参数:
        name        已归一化(简体)的姓名,如 ``"尉迟军"`` / ``"买买提艾力"``
        heteronym   名字部分是否展开多音字候选(默认 False)

    返回:
        ``(full_pinyin, initials, candidates)``:
            - ``full_pinyin``  带声调、全拼、空格分隔,如 ``"yù chí jūn"``
            - ``initials``     拼音首字母字符串,如 ``"ycj"``
            - ``candidates``   候选 base 拼音集合(去重、扁平展开多音字组合)
    """
    if not name:
        return "", "", []

    # 拆解姓氏
    surname, given = detect_surname(name)

    # 姓氏 base 拼音(锁定 / 兜底)
    if surname in SURNAME_BASE_LOCK:
        surname_base = SURNAME_BASE_LOCK[surname]
        surname_with_tone = SURNAME_PINYIN_LOCK[surname]
    else:
        # 兜底:首字不在锁定表,使用 pypinyin 默认
        opts = char_pinyin_options(surname, heteronym=heteronym)
        surname_base = opts[0] if opts else ""
        surname_with_tone = ""  # 兜底场景无锁定

    # 名字部分:用 lazy_pinyin 一次拿到带声调 token 列表
    if given:
        given_with_tone = lazy_pinyin(given, style=Style.TONE, errors=lambda x: [list(x)[0] if x else ""])
        # 简化:对非汉字字符(罕见),用 errors=lambda x: [x] 保留原字符
        given_bases = [_strip_tone(t) for t in given_with_tone]
    else:
        given_with_tone = []
        given_bases = []

    # 拼装
    full_tokens = ([surname_with_tone] if surname_with_tone else [surname_base]) + list(given_with_tone)
    full_pinyin = " ".join(t for t in full_tokens if t)
    initials = _to_initials([surname_base] + given_bases) if surname_base else _to_initials(given_bases)

    # 调试输出
    # print(f"DEBUG: surname={surname!r}, surname_base={surname_base!r}, surname_with_tone={surname_with_tone!r}, given={given!r}, given_bases={given_bases!r}, initials={initials!r}")

    # 候选集:姓氏 1 个 + 名字每字 1 或多个,笛卡尔积
    candidates: List[str] = []
    if heteronym and given:
        # 名字部分:对每个字求 base 拼音列表
        char_opts: List[List[str]] = [char_pinyin_options(ch, heteronym=True) for ch in given]
        # 过滤空列表(罕见)
        char_opts = [opts or [""] for opts in char_opts]
        for combo in product(*char_opts):
            cand = surname_base + " " + " ".join(combo) if surname_base else " ".join(combo)
            cand = " ".join(cand.split())  # 折叠
            if cand and cand not in candidates:
                candidates.append(cand)
    else:
        cand = surname_base + " " + " ".join(given_bases) if surname_base else " ".join(given_bases)
        cand = " ".join(cand.split())
        if cand:
            candidates.append(cand)

    return full_pinyin, initials, candidates


def name_to_pinyin_initials(name: str) -> str:
    """便捷函数:只返回拼音首字母字符串."""
    _full, initials, _cands = name_to_pinyin(name, heteronym=False)
    return initials


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """内联自测:覆盖多音字姓氏 + 普通名 + 异族名 + 空名."""
    cases: List[Tuple[str, str, str]] = [
        # (输入姓名, 期望带声调, 期望 initials)
        ("尉迟军", "yù chí jūn", "ycj"),
        ("单于飞", "chán yú fēi", "cyf"),
        ("长孙无忌", "zhǎng sūn wú jì", "zswj"),
        ("王晓明", "wáng xiǎo míng", "wxm"),
        ("陈大文", "chén dà wén", "cdw"),
        ("买买提艾力", "mǎi mǎi tí ài lì", "mmtal"),
        ("解晓东", "xiè xiǎo dōng", "xxd"),
        ("单晓丽", "shàn xiǎo lì", "sxl"),
        ("尉国良", "yù guó liáng", "ygl"),
        ("曾国藩", "zēng guó fān", "zgf"),
        ("", "", ""),
    ]

    print("== name_to_pinyin 自测 ==")
    failures = 0
    for raw, expected_full, expected_initials in cases:
        full, initials, cands = name_to_pinyin(raw, heteronym=False)
        ok_full = full == expected_full
        ok_init = initials == expected_initials
        ok = ok_full and ok_init
        flag = "OK " if ok else "FAIL"
        print(
            f"  [{flag}] {raw!r:14s} -> full={full!r:20s} initials={initials!r:8s} "
            f"cands={cands}"
        )
        if not ok:
            print(
                f"          expected full={expected_full!r} "
                f"initials={expected_initials!r}"
            )
            failures += 1

    print()
    print("== heteronym=True 多音字展开示例 ==")
    for raw in ["尉迟军", "王丽", "黄乐"]:
        full, initials, cands = name_to_pinyin(raw, heteronym=True)
        print(f"  {raw!r:10s} full={full!r:20s} cands({len(cands)})={cands[:6]}{'...' if len(cands) > 6 else ''}")

    print()
    print("== 姓氏锁定表规模 ==")
    from .surname_pronunciation import stats
    print(f"  {stats()}")

    if failures:
        raise SystemExit(f"自测失败 {failures} 项")


if __name__ == "__main__":  # pragma: no cover
    _self_test()
