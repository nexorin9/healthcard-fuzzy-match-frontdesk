"""同音字表与近音候选处理.

基于 ``pypinyin`` 词表(41,651 个汉字,53,177 条拼音变体)构建
``{base_pinyin: [chars]}`` 反向索引,作为 L3 模糊匹配 / OCR 误差
扩展的数据底座.

为什么不用纯 pypinyin 默认行为?
---------------------------------

``pypinyin.pinyin('张丽', heteronym=True)`` 只能给出『这个字读什么』;
要做『这个字可能被打成什么』的反向查询,需要自己维护
``pinyin → [chars]`` 的反向索引. 本模块即提供该索引.

对外接口
--------

- :func:`build_homophone_table`  构建 / 缓存同音字表,返回 ``Dict[str, List[str]]``
- :func:`expand_homophones`  给定 base 拼音,返回同音字列表(不含自身)
- :func:`get_char_pinyins`  给定汉字,返回所有 base 拼音候选
- :func:`phonetic_neighbors`  给定姓名,生成近音候选姓名集合(用于 OCR 误差匹配)
- :func:`add_ocr_confusion`  运行时注入『OCR 误差字对』(允许扩展)

设计取舍
--------

1. 同音字表只覆盖『读音相同』;视觉/字形相似的『OCR 误差字』单独
   通过 :data:`_OCR_CONFUSION` 维护,与同音字表解耦,便于扩展.
2. 同音字表的 key 是 **base 拼音(无声调)**;匹配层做归一时已
   去除声调,无需在查询时再处理.
3. 复姓 / 多字姓名不在同音字表里,只对**单字**生成候选;
   ``phonetic_neighbors`` 内部按单字分别扩展再笛卡尔积.
4. 罕见字(扩展 B/C/D 区)在 pypinyin 词表中已有收录,可直接查到.

合规说明
--------

- 不调用任何外部 API;构建完全离线;
- 仅在内存中维护一张小表(典型 < 200KB),可序列化到 JSON
  落盘作为运行时缓存,但默认不写盘.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from pypinyin import pinyin as _pypinyin_pinyin
from pypinyin import pinyin_dict as _pypinyin_dict
from pypinyin import Style

from .surname_pronunciation import (
    _strip_tone,
    COMPOUND_SURNAME_BASE,
    SURNAME_BASE_LOCK,
)


# ---------------------------------------------------------------------------
# OCR / 简繁 / 异体字 误差对照(可运行时追加)
# ---------------------------------------------------------------------------
# 与『同音』不同,这里是『视觉/字形相近』的扩展候选,用于:
# 1. 自助机 OCR 读卡误差(0/O, 1/l, 户/戸, 关/関, 梁/樑);
# 2. 简繁混录(后/後, 马/馬);
# 3. 罕见异体字(䶮/龑/龙).
#
# 注意:这些**不是**同音关系,而是『OCR 容易被混淆的近形字』.
# 在 L3 模糊匹配里,这两类候选一起并入 phonetic_neighbors,有助于
# 召回跨院录入时常见的『生僻字被替换为常见字』的档案.
# ---------------------------------------------------------------------------

_OCR_CONFUSION: Dict[str, List[str]] = {
    # 形近 / 异体
    "梁": ["樑"],
    "樑": ["梁"],
    "户": ["戸"],
    "戸": ["户"],
    "关": ["関", "関"],
    "関": ["关"],
    "马": ["馬"],
    "馬": ["马"],
    "后": ["後"],
    "後": ["后"],
    "里": ["裏"],
    "裏": ["里"],
    "台": ["臺"],
    "臺": ["台"],
    "余": ["餘"],
    "餘": ["余"],
    "云": ["雲"],
    "雲": ["云"],
    "干": ["幹"],
    "幹": ["干"],
    "周": ["周"],
    # 罕见字被替换为常见字(对自测用例有用)
    "䶮": ["龙", "龑"],
    "龑": ["䶮", "龙"],
    "喆": ["哲"],  # 实际也是同音
    "哲": ["喆"],  # 实际也是同音
    "赟": ["赞"],
    "赞": ["赟"],
    # 自助机读卡器常见误识
    "辉": ["晖"],
    "晖": ["辉"],
    "伟": ["炜"],
    "炜": ["伟"],
    "建国": ["建國"],  # 简繁姓名
    "建國": ["建国"],
}


def add_ocr_confusion(char: str, candidates: Iterable[str]) -> None:
    """运行时向 OCR 误差对照表注入候选字对.

    示例::

        add_ocr_confusion("王", ["玉"])  # 视觉极相似

    重复注入同一字符,会自动合并去重.
    """
    if not char:
        return
    existing = list(_OCR_CONFUSION.get(char, []))
    seen = set(existing)
    for cand in candidates:
        if cand and cand != char and cand not in seen:
            existing.append(cand)
            seen.add(cand)
    _OCR_CONFUSION[char] = existing


# ---------------------------------------------------------------------------
# 同音字表(从 pypinyin 词表构建,带缓存)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _char_to_pinyins_internal() -> Dict[str, Tuple[str, ...]]:
    """构建 ``{char: (base_pinyin_1, base_pinyin_2, ...)}`` 索引.

    数据源:``pypinyin.pinyin_dict.pinyin_dict``(Unicode 码点 → 拼音串).
    返回值为 tuple 以便 lru_cache 可哈希.
    """
    result: Dict[str, Tuple[str, ...]] = {}
    raw = _pypinyin_dict.pinyin_dict
    for code, pinyin_str in raw.items():
        try:
            ch = chr(code)
        except (ValueError, OverflowError):
            continue
        # 拼音串形如 "líng,yuán,xīng";拆分为多条
        bases = tuple(
            _strip_tone(p) for p in pinyin_str.split(",") if p and p.strip()
        )
        if not bases:
            continue
        # 合并:同字可能在词表里有多个码点(罕用),按 union 处理
        existing = result.get(ch)
        if existing is None:
            result[ch] = bases
        else:
            merged: List[str] = list(existing)
            for b in bases:
                if b not in merged:
                    merged.append(b)
            result[ch] = tuple(merged)
    return result


@lru_cache(maxsize=1)
def _pinyin_to_chars_internal() -> Dict[str, Tuple[str, ...]]:
    """构建 ``{base_pinyin: (char1, char2, ...)}`` 反向索引.

    同音字表的本体. 排除非汉字、非候选项(空串)。
    """
    reverse: Dict[str, List[str]] = {}
    char_table = _char_to_pinyins_internal()
    for ch, bases in char_table.items():
        for base in bases:
            if not base:
                continue
            lst = reverse.setdefault(base, [])
            if ch not in lst:
                lst.append(ch)
    # 转 tuple
    return {p: tuple(chars) for p, chars in reverse.items()}


def build_homophone_table(force_rebuild: bool = False) -> Dict[str, List[str]]:
    """返回同音字表(``{base_pinyin: [chars]}``).

    参数:
        force_rebuild  是否重建(默认走 lru_cache)

    返回:
        字典,key 为 base 拼音(无声调),value 为该拼音下的所有候选字
        (含自身;调用方用 :func:`expand_homophones` 时再排除自身).
    """
    if force_rebuild:
        _char_to_pinyins_internal.cache_clear()
        _pinyin_to_chars_internal.cache_clear()
    return {p: list(chars) for p, chars in _pinyin_to_chars_internal().items()}


def expand_homophones(
    pinyin_or_char: str,
    *,
    exclude_self: bool = True,
) -> List[str]:
    """返回给定拼音或汉字的同音字列表.

    参数:
        pinyin_or_char  base 拼音(如 ``"long"``)或汉字(如 ``"龙"``)
        exclude_self    若输入是汉字,是否从结果中排除该字自身(默认 True)

    返回:
        同音字列表(已去重).若无同音,返回 ``[]``.
    """
    if not pinyin_or_char:
        return []

    reverse = _pinyin_to_chars_internal()
    char_table = _char_to_pinyins_internal()

    # 先按拼音查
    if pinyin_or_char in reverse:
        candidates = list(reverse[pinyin_or_char])
    elif pinyin_or_char in char_table:
        # 输入是汉字:取其所有 base 拼音的并集
        bases = char_table[pinyin_or_char]
        seen: Set[str] = set()
        candidates = []
        for b in bases:
            for ch in reverse.get(b, ()):
                if ch not in seen:
                    seen.add(ch)
                    candidates.append(ch)
    else:
        # 都不在:尝试用 pypinyin 临时求(可能是罕见字)
        try:
            result = _pypinyin_pinyin(pinyin_or_char, heteronym=True, style=Style.NORMAL)
            bases = tuple(_strip_tone(t) for t in result[0][0]) if result and result[0] else ()
        except Exception:
            bases = ()
        if not bases:
            return []
        seen = set()
        candidates = []
        for b in bases:
            for ch in reverse.get(b, ()):
                if ch not in seen:
                    seen.add(ch)
                    candidates.append(ch)

    if exclude_self and len(pinyin_or_char) == 1 and pinyin_or_char in candidates:
        candidates = [c for c in candidates if c != pinyin_or_char]

    return candidates


def get_char_pinyins(ch: str) -> List[str]:
    """返回单字的所有 base 拼音候选.

    参数:
        ch  单个汉字

    返回:
        base 拼音列表(已去重);非汉字或不在表内时返回 ``[]``.
    """
    if not ch or len(ch) != 1:
        return []
    table = _char_to_pinyins_internal()
    if ch in table:
        return list(table[ch])
    # 兜底:尝试 pypinyin 临时求
    try:
        result = _pypinyin_pinyin(ch, heteronym=True, style=Style.NORMAL)
        if not result or not result[0]:
            return []
        return [_strip_tone(t) for t in result[0] if t]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 近音候选生成(用于 L3 OCR 误差匹配)
# ---------------------------------------------------------------------------


def _per_char_neighbors(
    ch: str,
    *,
    include_ocr: bool = True,
    include_homophone: bool = True,
    max_per_char: int = 8,
) -> List[str]:
    """生成单字的『近音/近形』候选列表(不含自身).

    排序优先级(便于上层的『变化数+字母序』稳定排序):
        1. OCR 误差字(精准的近形字,优先召回)
        2. 同音字(可能非常多,按 max_per_char 截断)
    """
    if not ch:
        return []

    seen: Set[str] = set()
    out: List[str] = []

    # 1) OCR 误差字(双向:作为 key 或 value 都算)
    if include_ocr:
        for cand in _OCR_CONFUSION.get(ch, []):
            if cand and cand != ch and cand not in seen:
                seen.add(cand)
                out.append(cand)
        for src, cands in _OCR_CONFUSION.items():
            if ch in cands and src != ch and src not in seen:
                seen.add(src)
                out.append(src)

    # 2) 同音字(优先保留 OCR 位,剩余配额给同音字)
    if include_homophone and len(out) < max_per_char:
        budget = max_per_char - len(out)
        for cand in expand_homophones(ch, exclude_self=True):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
                budget -= 1
                if budget <= 0:
                    break

    return out


def phonetic_neighbors(
    name: str,
    k: int = 10,
    *,
    include_ocr: bool = True,
    include_homophone: bool = True,
    max_per_char: int = 8,
) -> List[str]:
    """为姓名生成近音候选集合(笛卡尔积前 k).

    参数:
        name             已归一化的姓名,如 ``"王龙"`` / ``"尉迟军"``
        k                返回候选数量上限
        include_ocr      是否包含 OCR 误差字(如 梁/樑)
        include_homophone  是否包含同音字
        max_per_char     每个字最多取的候选数(控制笛卡尔积爆炸)

    返回:
        候选姓名列表(去重、按"与原姓名的字符变化数"排序,取前 k).
    """
    if not name:
        return []

    # 姓氏段:沿用 converter 的检测;复姓优先
    surname: str = ""
    for length in (2, 3):
        if len(name) >= length and name[:length] in COMPOUND_SURNAME_BASE:
            surname = name[:length]
            break
    if not surname and len(name) >= 1 and name[0] in SURNAME_BASE_LOCK:
        surname = name[0]
    if not surname and len(name) >= 1:
        # 兜底:首字做姓(罕见姓)
        surname = name[0]
    given = name[len(surname):] if surname else name

    # 每个字生成候选集合(姓氏整体视作一个"字",不展开)
    # 但当姓名字符串就是 1 字时,需要把该字当作"名字"展开,否则单字名无候选
    char_options: List[List[str]] = []

    if surname and given:
        # 正常情况:姓整体保留,名字逐字扩展
        char_options.append([surname])
        chars_to_expand = list(given)
    elif surname and not given:
        # 单字姓名,且该字命中姓氏表:仍要扩展它(单字查询的合理行为)
        chars_to_expand = list(surname)
    else:
        chars_to_expand = list(name)

    for ch in chars_to_expand:
        opts = _per_char_neighbors(
            ch,
            include_ocr=include_ocr,
            include_homophone=include_homophone,
            max_per_char=max_per_char,
        )
        # 若没有候选,保留自身;否则按预算截断(_per_char_neighbors 已截)
        char_options.append(opts if opts else [ch])

    # 笛卡尔积
    seen: Set[str] = set()
    candidates: List[Tuple[str, int]] = []  # (name, change_count)
    for combo in product(*char_options):
        new_name = "".join(combo)
        if new_name == name or new_name in seen:
            continue
        seen.add(new_name)
        # 变化数:与原姓名逐字比较
        changes = sum(1 for a, b in zip(name, new_name) if a != b)
        changes += abs(len(new_name) - len(name))  # 长度差
        candidates.append((new_name, changes))

    # 按变化数排序,稳定排序
    candidates.sort(key=lambda x: (x[1], x[0]))
    return [n for n, _ in candidates[:k]]


# ---------------------------------------------------------------------------
# 统计 / 自测
# ---------------------------------------------------------------------------


def homophone_table_stats() -> Dict[str, int]:
    """返回同音字表统计信息."""
    char_table = _char_to_pinyins_internal()
    pinyin_table = _pinyin_to_chars_internal()
    max_group = max((len(v) for v in pinyin_table.values()), default=0)
    avg_group = (
        sum(len(v) for v in pinyin_table.values()) / len(pinyin_table)
        if pinyin_table
        else 0
    )
    return {
        "chars_in_table": len(char_table),
        "unique_pinyins": len(pinyin_table),
        "largest_group_size": max_group,
        "avg_group_size": round(avg_group, 2),
    }


def _self_test() -> None:
    """内联自测.

    覆盖:
    - 同音字表规模
    - 喆/哲 互为同音
    - 䶮/龙 通过 OCR 误差对照表互为近音(但**不是**同音)
    - phonetic_neighbors 生成候选并按变化数排序
    """
    print("== 同音字表统计 ==")
    stats = homophone_table_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print()
    print("== 同音查询:喆/哲 ==")
    zhe_homo = expand_homophones("zhe")
    zhe_chars = build_homophone_table().get("zhe", [])
    print(f"  pinyin 'zhe' -> 候选字数 {len(zhe_chars)};含 喆/哲: "
          f"{('喆' in zhe_chars)}/{('哲' in zhe_chars)}")
    print(f"  expand_homophones('喆')(前 8) = {expand_homophones('喆')[:8]}")
    print(f"  expand_homophones('哲')(前 8) = {expand_homophones('哲')[:8]}")

    print()
    print("== OCR 误差查询:䶮/龙 ==")
    yan_homo = expand_homophones("yan")
    long_homo = expand_homophones("long")
    print(f"  pinyin 'yan' 含 䶮: {'䶮' in yan_homo};含 龙: {'龙' in yan_homo}")
    print(f"  pinyin 'long' 含 龙: {'龙' in long_homo};含 䶮: {'䶮' in long_homo}")
    print(f"  phonetic_neighbors('䶮')(前 6) = {phonetic_neighbors('䶮', k=6)}")
    print(f"  phonetic_neighbors('龙')(前 6) = {phonetic_neighbors('龙', k=6)}")
    # 期望: phonetic_neighbors('龙') 应通过 OCR 误差表包含 䶮/龑
    # 由于同音字有 800+, 按字母序排后 OCR 候选可能落在 top-10 之外,
    # 这里用 k=200 取较大集合再断言成员关系
    long_neighbors_large = phonetic_neighbors("龙", k=200)
    yan_neighbors_large = phonetic_neighbors("䶮", k=200)
    long_has_yan = any("䶮" in n for n in long_neighbors_large)
    long_has_yan_alt = any("龑" in n for n in long_neighbors_large)
    yan_has_long = any("龙" in n for n in yan_neighbors_large)
    print(f"  phonetic_neighbors('龙', k=200) 含 䶮: {long_has_yan}, 含 龑: {long_has_yan_alt}")
    print(f"  phonetic_neighbors('䶮', k=200) 含 龙: {yan_has_long}")
    if not (long_has_yan or long_has_yan_alt):
        raise SystemExit("FAIL: phonetic_neighbors('龙') 应通过 OCR 误差表包含 䶮 或 龑")
    if not yan_has_long:
        raise SystemExit("FAIL: phonetic_neighbors('䶮') 应通过 OCR 误差表包含 龙")

    print()
    print("== phonetic_neighbors 完整姓名 ==")
    cases: List[Tuple[str, int]] = [
        ("王丽", 5),
        ("张喆", 8),
        ("尉迟军", 6),
        ("买买提艾力", 10),
    ]
    failures = 0
    for raw, top_k in cases:
        cands = phonetic_neighbors(raw, k=top_k)
        print(f"  {raw!r:12s} -> top-{top_k} 候选:")
        for c in cands[:8]:
            print(f"      {c}")
        if len(cands) > 8:
            print(f"      ... (共 {len(cands)})")
        # 至少应有一个候选(否则视为异常)
        if not cands:
            print(f"  [FAIL] {raw!r} 没有生成任何近音候选")
            failures += 1

    print()
    print("== get_char_pinyins 单字查询 ==")
    for ch in ["龙", "䶮", "喆", "丽", "莉", "尉", "乐", "长"]:
        pys = get_char_pinyins(ch)
        print(f"  {ch!r:6s} -> {pys}")

    print()
    print("== 运行时注入 OCR 误差对照(自测 add_ocr_confusion) ==")
    add_ocr_confusion("王", ["玉"])
    print(f"  phonetic_neighbors('王', k=4) = {phonetic_neighbors('王', k=4)}")

    if failures:
        raise SystemExit(f"自测失败 {failures} 项")
    print()
    print("ALL PASS")


if __name__ == "__main__":  # pragma: no cover
    _self_test()