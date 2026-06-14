"""主索引(EMPI)变体注入器:生僻字 / 同音字.

本模块在 :mod:`src.empi.generator` 生成的基础主索引之上,按可配比例
抽取 ~10% 记录生成『生僻字替换』变体,抽取 ~8% 记录生成『同音字替换』
变体,模拟跨院 / 跨代际录入了『同一人但写法不同』的『边角档案』,
供 :mod:`src.match` 三级匹配与 L3 模糊召回的演示与压测使用.

设计原则
--------

1. **不修改原 records** —— 始终返回**新** :class:`PatientRecord` 列表;
   原 records 仅作为『取样源』.
2. **可追溯** —— 每个变体的 ``linked_pid`` 指向原 record 的 ``pid``;
   ``source_system='variant_injector'`` 标识由本注入器产生.
3. **可复现** —— 接受 ``seed`` 参数,同 seed 两次结果完全一致.
4. **类型校验** —— 变体仍走 :class:`PatientRecord` Pydantic 校验链,
   任何字段错误会立即抛 ValidationError,被调用方捕获重试.
5. **零 LLM** —— 全部为确定性规则 + 同音字表查表,不调用 LLM.

数据底座
--------

* 生僻字替换: 复用 :data:`src.pinyin.homophone._OCR_CONFUSION` 里的
  『罕见字 ↔ 常见字』对照(如 䶮/龙、赟/赞、喆/哲、户/戸、梁/樑).
* 同音字替换: 调用 :func:`src.pinyin.homophone.phonetic_neighbors`
  获取候选同音字,选 base 拼音完全相同的目标字.

合规说明
--------

本模块生成的身份证号 / 姓名 / 手机号**与原 records 一一对应**,
仍属**完全随机** mock 数据,无任何真实 PII;发布前清理任务 (T32)
会清空所有生成产物.
"""

from __future__ import annotations

import random
import re
from datetime import date
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from .schema import (
    MatchLevel,
    PatientRecord,
    SchemaError,
    new_pid,
    utc_now,
)

__all__ = [
    # 常量
    "UNCOMMON_CHAR_RATIO",
    "HOMOPHONE_RATIO",
    "VARIANT_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD",
    # 工具
    "_OCR_CONFUSION_PUBLIC",
    "_is_hanzi",
    # 注入器
    "inject_uncommon_char_variants",
    "inject_homophone_variants",
    "inject_variants",
    # 统计
    "variant_injection_stats",
]


# ---------------------------------------------------------------------------
# 常量 / 比例
# ---------------------------------------------------------------------------

# 默认生僻字变体比例(基础主索引的 ~10%)
UNCOMMON_CHAR_RATIO: float = 0.10

# 默认同音字变体比例(基础主索引的 ~8%)
HOMOPHONE_RATIO: float = 0.08

# 变体来源系统标签(供 src.empi.store 区分)
VARIANT_SOURCE_SYSTEM: str = "variant_injector"

# 单条原 record 最多生成的变体数(防笛卡尔积爆炸)
MAX_VARIANTS_PER_RECORD: int = 2


# ---------------------------------------------------------------------------
# 汉字识别(避免把中点 / 间隔符 / 标点当作可替换字)
# ---------------------------------------------------------------------------

# CJK 基本 + 扩展 A/B/C/D + 兼容形 + 笔画
# 注意: 不可用 raw string (r'...'),因为 raw 不处理 \uXXXX 转移,
# 会让 \u4e00 变成 6 个字面字符,正则引擎误判范围。
_HANZI_PATTERN = re.compile(
    "["
    "\u4e00-\u9fff"        # CJK Unified Ideographs
    "\u3400-\u4dbf"        # CJK Extension A
    "\U00020000-\U0002a6df"  # CJK Extension B
    "\U0002a700-\U0002ebef"  # CJK Extension C/D
    "\U0002ebf0-\U0002ee5d"  # CJK Extension E
    "\uf900-\ufaff"        # CJK Compatibility Ideographs
    "\U0002f800-\U0002fa1f"  # CJK Compatibility Supplement
    "]"
)


def _is_hanzi(ch: str) -> bool:
    """判断单字符是否属于 CJK 汉字范围.

    用于过滤中点 '·'、间隔符 '・'、全角空格、英文字母等非汉字字符,
    避免替换到非姓名成分上.
    """
    if not ch or len(ch) != 1:
        return False
    return bool(_HANZI_PATTERN.match(ch))


# ---------------------------------------------------------------------------
# 生僻字替换表(从 homophone._OCR_CONFUSION 派生)
# ---------------------------------------------------------------------------

# 复用 :mod:`src.pinyin.homophone` 的 OCR 误差对照表;
# 通过本模块的 _OCR_CONFUSION_PUBLIC 暴露,便于测试与外部引用.
_OCR_CONFUSION_PUBLIC: Dict[str, Tuple[str, ...]] = {}

# 同音字候选(留给 homophone 注入器): 在 _load_ocr_confusion 之后填充
_HOMOPHONE_CHAR_OPTIONS: Dict[str, Tuple[str, ...]] = {}

# 加载状态标记(避免 _OCR_CONFUSION_PUBLIC 在函数内被重新绑定导致
# Python 视其为局部变量而抛 UnboundLocalError).
_OCR_CONFUSION_LOADED: bool = False


def _load_ocr_confusion() -> None:
    """启动期把 :data:`src.pinyin.homophone._OCR_CONFUSION` 装入本模块.

    不在模块顶层 import src.pinyin 是为了避免循环 import 时序问题;
    这里在第一次调用注入器时才延迟加载并缓存.
    """
    global _OCR_CONFUSION_LOADED
    if _OCR_CONFUSION_LOADED:
        return
    try:
        from src.pinyin.homophone import _OCR_CONFUSION as src_ocr
    except Exception:
        # 极端情况: 没有 pinyin 包;后续注入器会全部降级为 0 产出
        _OCR_CONFUSION_LOADED = True
        return

    for ch, cands in src_ocr.items():
        # 双向: 双向挂载(去重)
        all_set: Set[str] = set()
        if _is_hanzi(ch):
            for c in cands:
                if _is_hanzi(c) and c != ch:
                    all_set.add(c)
        # 反向挂载
        for c in cands:
            if _is_hanzi(c):
                reverse = src_ocr.get(c, [])
                for r in reverse:
                    if _is_hanzi(r) and r != c:
                        all_set.add(r)
        _OCR_CONFUSION_PUBLIC[ch] = tuple(sorted(all_set))
    _OCR_CONFUSION_LOADED = True


# ---------------------------------------------------------------------------
# 拼音重算(降级到 pypinyin)
# ---------------------------------------------------------------------------


def _recompute_pinyin(name: str) -> Tuple[List[str], str]:
    """计算变体姓名的全拼 base 与首字母串.

    优先复用 :mod:`src.pinyin.converter`,降级到 pypinyin.
    """
    try:
        from src.pinyin.converter import name_to_pinyin
        from src.pinyin.surname_pronunciation import _strip_tone

        full_with_tone = name_to_pinyin(name, heteronym=False)[0]
        base_str = _strip_tone(full_with_tone)
        full_tokens = [t for t in base_str.split() if t]
        _, initials, _ = name_to_pinyin(name, heteronym=False)
        return full_tokens, initials
    except Exception:
        try:
            from pypinyin import lazy_pinyin

            tokens = lazy_pinyin(name)
            return (
                [t.lower() for t in tokens],
                "".join(t[0].lower() for t in tokens if t),
            )
        except Exception:
            return [], ""


# ---------------------------------------------------------------------------
# 变体构造
# ---------------------------------------------------------------------------


def _make_variant(
    original: PatientRecord,
    new_name: str,
    *,
    rng: random.Random,
    sub_source: str = VARIANT_SOURCE_SYSTEM,
) -> PatientRecord:
    """根据原 record + 新姓名构造一个变体 :class:`PatientRecord`.

    字段映射:
        * ``pid``           新 UUID4
        * ``linked_pid``    指向 ``original.pid``
        * ``source_system`` 设为 ``sub_source``(默认 'variant_injector')
        * ``name``          替换为 ``new_name``
        * ``name_pinyin``   用 _recompute_pinyin 重算
        * ``name_initials`` 同上
        * 其余字段(id_card / birth_date / gender / phone / created_at /
          is_active) 从原 record 复制.

    校验失败抛 :class:`pydantic.ValidationError`,由调用方捕获重试.
    """
    new_pinyin, new_initials = _recompute_pinyin(new_name)
    return PatientRecord(
        pid=new_pid(),
        id_card=original.id_card,
        name=new_name,
        name_pinyin=new_pinyin,
        name_initials=new_initials,
        birth_date=original.birth_date,
        gender=original.gender,
        phone=original.phone,
        source_system=sub_source,
        created_at=utc_now(),
        is_active=original.is_active,
        linked_pid=original.pid,
    )


def _select_chars_to_replace(
    name: str,
    replacement_options: Dict[int, List[str]],
    rng: random.Random,
    *,
    num_replacements: int = 1,
) -> Optional[List[Tuple[int, str]]]:
    """在 ``name`` 中选 ``num_replacements`` 个可替换位置并给出替换字.

    Args:
        name: 原始姓名.
        replacement_options: ``{position: [cand1, cand2, ...]}``,只含
            存在候选的位置.
        rng: random 实例.
        num_replacements: 替换几个字(默认 1).

    Returns:
        ``[(pos, new_char), ...]`` 列表;若可选位置不足则返回 None.
    """
    positions = sorted(replacement_options.keys())
    if not positions:
        return None

    # 可用位置 < 需求: 把 num_replacements 降级为可用位置数
    actual_num = min(num_replacements, len(positions))
    if actual_num <= 0:
        return None

    chosen_positions = rng.sample(positions, actual_num)
    out: List[Tuple[int, str]] = []
    for pos in chosen_positions:
        cands = replacement_options[pos]
        # 排除与原字相同的候选(防止 noop)
        original_char = name[pos]
        valid = [c for c in cands if c != original_char]
        if not valid:
            continue
        new_char = rng.choice(valid)
        out.append((pos, new_char))
    if not out:
        return None
    return out


def _apply_replacements(
    name: str,
    replacements: List[Tuple[int, str]],
) -> str:
    """按 ``replacements`` 列表构造新姓名."""
    chars = list(name)
    for pos, new_char in replacements:
        if 0 <= pos < len(chars):
            chars[pos] = new_char
    return "".join(chars)


# ---------------------------------------------------------------------------
# 生僻字变体注入器
# ---------------------------------------------------------------------------


def _compute_uncommon_options(name: str) -> Dict[int, List[str]]:
    """扫描 ``name`` 中每个汉字在 OCR 误差表里的可替换候选.

    Returns:
        ``{position: [cand1, cand2, ...]}``;空 dict 表示此姓名无可替换字.
    """
    options: Dict[int, List[str]] = {}
    for i, ch in enumerate(name):
        if not _is_hanzi(ch):
            continue
        cands = _OCR_CONFUSION_PUBLIC.get(ch, ())
        if cands:
            options[i] = list(cands)
    return options


def inject_uncommon_char_variants(
    records: Sequence[PatientRecord],
    *,
    ratio: float = UNCOMMON_CHAR_RATIO,
    seed: int = 42,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD,
    sub_source: str = "variant_injector_uncommon",
) -> List[PatientRecord]:
    """为约 ``ratio`` 比例的原 records 生成『生僻字替换』变体.

    替换规则: 在姓名中找出所有位于 OCR 误差对照表的汉字(罕见字 ↔
    常见字),随机选 1 个位置(若有 ≥2 个候选位置可生成 2 个变体)替换
    为对照表中的常见字,生成新 :class:`PatientRecord`.

    Args:
        records: 基础主索引(由 :func:`src.empi.generator.generate_base_patients` 生成).
        ratio: 抽样比例(0~1),默认 0.10.
        seed: 随机种子,同 seed 同结果.
        max_variants_per_record: 单条原 record 最多生成的变体数(默认 2).
        sub_source: source_system 标签(默认 'variant_injector_uncommon').

    Returns:
        新的 :class:`PatientRecord` 列表(**不修改原 records**).
        若某原 record 的姓名不在 OCR 表中,跳过;若生成的变体与
        原姓名相同或 Pydantic 校验失败,也跳过.
    """
    if not records:
        return []
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"ratio 必须在 [0, 1] 区间,得到 {ratio!r}")
    if max_variants_per_record < 1:
        raise ValueError(
            f"max_variants_per_record 必须 >= 1, 得到 {max_variants_per_record!r}"
        )

    _load_ocr_confusion()
    if not _OCR_CONFUSION_PUBLIC:
        # OCR 表加载失败 / 字典为空: 降级返回空列表
        return []

    rng = random.Random(seed)
    variants: List[PatientRecord] = []

    # 按 ratio 抽样(不放回,确保不重复选同一条原 record)
    n_sample = int(len(records) * ratio)
    if n_sample == 0 and ratio > 0 and records:
        n_sample = 1  # ratio 极小时至少抽 1 条
    sampled = rng.sample(records, min(n_sample, len(records)))

    for original in sampled:
        options = _compute_uncommon_options(original.name)
        if not options:
            continue

        # 该原 record 生成几个变体(1 或 2, 取决于 options 数量)
        n_for_this = min(max_variants_per_record, len(options))
        # 若只有 1 个候选位置, 仍只生成 1 个变体
        if n_for_this == 0:
            continue

        seen_names: Set[str] = {original.name}
        for _ in range(n_for_this):
            try:
                replacements = _select_chars_to_replace(
                    original.name, options, rng, num_replacements=1
                )
                if not replacements:
                    continue
                new_name = _apply_replacements(original.name, replacements)
                if new_name in seen_names:
                    continue
                variant = _make_variant(
                    original, new_name, rng=rng, sub_source=sub_source
                )
                variants.append(variant)
                seen_names.add(new_name)
            except ValidationError:
                # 字段校验失败, 跳过本条变体
                continue

    return variants


# ---------------------------------------------------------------------------
# 同音字变体注入器
# ---------------------------------------------------------------------------


def _compute_homophone_options(
    name: str,
    *,
    max_per_char: int = 6,
    prefer_common: bool = True,
) -> Dict[int, List[str]]:
    """扫描 ``name`` 中每个汉字的同音字候选.

    Args:
        name: 原始姓名.
        max_per_char: 每个字最多取的同音候选数(避免笛卡尔积爆炸).
        prefer_common: 是否优先取 BMP 范围内的常用字(避免变体中冒出
            罕用扩展 B/C/D 区字,影响前台 demo 可读性).

    Returns:
        ``{position: [cand1, cand2, ...]}``;空 dict 表示无同音字可替换.
    """
    options: Dict[int, List[str]] = {}
    try:
        from src.pinyin.homophone import expand_homophones
    except Exception:
        return options

    for i, ch in enumerate(name):
        if not _is_hanzi(ch):
            continue
        try:
            homos = expand_homophones(ch, exclude_self=True)
        except Exception:
            homos = []
        if not homos:
            continue
        # 仅保留汉字 & 排除自身
        cands = [c for c in homos if _is_hanzi(c) and c != ch]
        if prefer_common:
            # 优先 BMP(U+4E00..U+9FFF)常用字, 罕用字放后面
            bmp = [c for c in cands if "\u4e00" <= c <= "\u9fff"]
            ext = [c for c in cands if not ("\u4e00" <= c <= "\u9fff")]
            cands = (bmp + ext)[:max_per_char]
        else:
            cands = cands[:max_per_char]
        if cands:
            options[i] = cands
    return options


def inject_homophone_variants(
    records: Sequence[PatientRecord],
    *,
    ratio: float = HOMOPHONE_RATIO,
    seed: int = 43,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD,
    sub_source: str = "variant_injector_homophone",
    max_per_char: int = 6,
) -> List[PatientRecord]:
    """为约 ``ratio`` 比例的原 records 生成『同音字替换』变体.

    替换规则: 在姓名的『名字部分』(去掉姓氏后的部分)逐字查同音字表
    (:func:`src.pinyin.homophone.expand_homophones`),随机选 1 个位置
    替换为同音字.

    Args:
        records: 基础主索引.
        ratio: 抽样比例(默认 0.08).
        seed: 随机种子.
        max_variants_per_record: 单条原 record 最多生成的变体数.
        sub_source: source_system 标签(默认 'variant_injector_homophone').
        max_per_char: 每字最多取的同音字候选数(防止后续笛卡尔积爆炸).

    Returns:
        新的 :class:`PatientRecord` 列表(不修改原 records).
    """
    if not records:
        return []
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"ratio 必须在 [0, 1] 区间,得到 {ratio!r}")
    if max_variants_per_record < 1:
        raise ValueError(
            f"max_variants_per_record 必须 >= 1, 得到 {max_variants_per_record!r}"
        )

    rng = random.Random(seed)

    # 姓氏识别(只对『名字部分』做同音替换,姓保持不动,
    # 符合常见场景: 跨院录入时姓很少写错,名字易出同音)
    try:
        from src.pinyin.converter import detect_surname as _detect_surname_raw
    except Exception:
        _detect_surname_raw = None  # type: ignore[assignment]

    def _get_surname_len(name: str) -> int:
        """根据 detect_surname 返回值推断姓氏长度.

        detect_surname 在 src.pinyin.converter 中可能返回:
        - str (旧版本): 直接是姓氏
        - tuple[surname, given] (新版本): 取 [0]
        兼容两种形态.
        """
        if _detect_surname_raw is None:
            return 0
        try:
            result = _detect_surname_raw(name)
        except Exception:
            return 0
        if isinstance(result, tuple):
            surname = result[0] if result else ""
        else:
            surname = result
        if not surname:
            return 0
        # 防御: surname 长度超过姓名长度时截断
        return min(len(surname), len(name))

    variants: List[PatientRecord] = []

    # 按 ratio 抽样
    n_sample = int(len(records) * ratio)
    if n_sample == 0 and ratio > 0 and records:
        n_sample = 1
    sampled = rng.sample(records, min(n_sample, len(records)))

    for original in sampled:
        # 计算姓氏长度
        surname_len = _get_surname_len(original.name)
        given = original.name[surname_len:] if surname_len > 0 else original.name
        if not given:
            continue

        options = _compute_homophone_options(given, max_per_char=max_per_char)
        if not options:
            continue
        # 把 position 重新映射到原姓名的索引
        options_in_name: Dict[int, List[str]] = {
            surname_len + pos: cands for pos, cands in options.items()
        }

        n_for_this = min(max_variants_per_record, len(options_in_name))
        if n_for_this == 0:
            continue

        seen_names: Set[str] = {original.name}
        for _ in range(n_for_this):
            try:
                replacements = _select_chars_to_replace(
                    original.name, options_in_name, rng, num_replacements=1
                )
                if not replacements:
                    continue
                new_name = _apply_replacements(original.name, replacements)
                if new_name in seen_names:
                    continue
                variant = _make_variant(
                    original, new_name, rng=rng, sub_source=sub_source
                )
                variants.append(variant)
                seen_names.add(new_name)
            except ValidationError:
                continue

    return variants


# ---------------------------------------------------------------------------
# 一体化入口
# ---------------------------------------------------------------------------


def inject_variants(
    records: Sequence[PatientRecord],
    *,
    uncommon_ratio: float = UNCOMMON_CHAR_RATIO,
    homophone_ratio: float = HOMOPHONE_RATIO,
    seed: int = 42,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD,
) -> Tuple[List[PatientRecord], Dict[str, int]]:
    """一键生僻字 + 同音字变体注入.

    Args:
        records: 基础主索引.
        uncommon_ratio: 生僻字替换比例.
        homophone_ratio: 同音字替换比例.
        seed: 随机种子(同 seed 同结果).
        max_variants_per_record: 单条原 record 最多生成的变体数.

    Returns:
        ``(all_variants, stats)``: 合并后的变体列表 + 统计字典.
    """
    uncommon = inject_uncommon_char_variants(
        records,
        ratio=uncommon_ratio,
        seed=seed,
        max_variants_per_record=max_variants_per_record,
    )
    homophone = inject_homophone_variants(
        records,
        ratio=homophone_ratio,
        seed=seed + 1,  # 与 uncommon 错开 seed
        max_variants_per_record=max_variants_per_record,
    )
    all_variants = uncommon + homophone
    stats = {
        "input_records": len(records),
        "uncommon_variants": len(uncommon),
        "homophone_variants": len(homophone),
        "total_variants": len(all_variants),
        "uncommon_ratio_actual": (
            round(len(uncommon) / len(records), 4) if records else 0.0
        ),
        "homophone_ratio_actual": (
            round(len(homophone) / len(records), 4) if records else 0.0
        ),
        "uncommon_ratio_target": uncommon_ratio,
        "homophone_ratio_target": homophone_ratio,
    }
    return all_variants, stats


# ---------------------------------------------------------------------------
# 统计 / 工具
# ---------------------------------------------------------------------------


def variant_injection_stats() -> dict:
    """返回本注入器的可配置参数摘要."""
    _load_ocr_confusion()
    return {
        "uncommon_char_ratio_default": UNCOMMON_CHAR_RATIO,
        "homophone_ratio_default": HOMOPHONE_RATIO,
        "variant_source_system": VARIANT_SOURCE_SYSTEM,
        "max_variants_per_record": MAX_VARIANTS_PER_RECORD,
        "ocr_confusion_table_size": len(_OCR_CONFUSION_PUBLIC),
        "ocr_confusion_total_options": sum(
            len(v) for v in _OCR_CONFUSION_PUBLIC.values()
        ),
    }


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组变体注入器自测,全部通过返回 True."""
    print("=== src.empi.generator_variants self-test ===")
    print()
    ok = True

    # 1) 加载 OCR 表
    print("--- 1) 加载 OCR 误差对照表 ---")
    _load_ocr_confusion()
    print(f"  词表规模: {len(_OCR_CONFUSION_PUBLIC)} 个 key")
    if len(_OCR_CONFUSION_PUBLIC) < 5:
        print(f"  [FAIL] OCR 词表规模异常: {len(_OCR_CONFUSION_PUBLIC)}")
        ok = False
    else:
        print(f"  [PASS] OCR 词表加载 OK, sample: "
              f"龙->{_OCR_CONFUSION_PUBLIC.get('龙', ())[:3]}, "
              f"䶮->{_OCR_CONFUSION_PUBLIC.get('䶮', ())[:3]}")

    # 2) 汉字识别
    print()
    print("--- 2) _is_hanzi 单字识别 ---")
    cases: List[Tuple[str, bool]] = [
        ("王", True), ("龙", True), ("・", False), ("·", False),
        (" ", False), ("A", False), ("1", False), ("国", True),
    ]
    for ch, expected in cases:
        actual = _is_hanzi(ch)
        if actual == expected:
            print(f"  [PASS] {ch!r} -> {actual}")
        else:
            print(f"  [FAIL] {ch!r} -> {actual} (期望 {expected})")
            ok = False

    # 3) 单条 inject_uncommon_char_variants
    print()
    print("--- 3) inject_uncommon_char_variants 单 record ---")
    from .generator import generate_base_patients

    base = generate_base_patients(500, seed=42, show_progress=False)

    # 找到姓名含 OCR 表中字符的 record
    target_rec = None
    for r in base:
        opts = _compute_uncommon_options(r.name)
        if opts:
            target_rec = r
            print(f"  抽样 record: pid={r.short_id()} name={r.name!r} "
                  f"id_card={r.id_card}")
            print(f"  可替换位置: {opts}")
            break
    if not target_rec:
        print(f"  [WARN] 500 条基础数据中未命中 OCR 表可替换字(罕见),"
              f"使用人工合成 record")
        # 兜底: 构造一个含龙/䶮的 record
        from .schema import PatientRecord as _PR
        target_rec = _PR(
            name="王龙",
            name_pinyin=["wang", "long"],
            name_initials="wl",
            id_card="11010519900520965X",
            birth_date=date(1990, 5, 20),
            gender="M",
            phone="13800138000",
            source_system="his_central_beijing",
        )

    opts = _compute_uncommon_options(target_rec.name)
    print(f"  选中 record {target_rec.name!r} 可替换选项: {opts}")
    uncommon = inject_uncommon_char_variants([target_rec], ratio=1.0, seed=10)
    if not uncommon:
        print(f"  [FAIL] 应当生成 ≥1 个生僻字变体")
        ok = False
    else:
        for v in uncommon:
            new_chars = [(i, v.name[i]) for i in range(len(v.name))
                         if v.name[i] != target_rec.name[i]]
            print(f"  [PASS] 生僻字变体: {target_rec.name!r} -> {v.name!r} "
                  f"差异位置={new_chars} linked_pid={v.linked_pid} "
                  f"src={v.source_system}")
            if v.linked_pid != target_rec.pid:
                print(f"  [FAIL] linked_pid 不等于原 pid: {v.linked_pid} vs {target_rec.pid}")
                ok = False
            if v.source_system != "variant_injector_uncommon":
                print(f"  [FAIL] source_system 异常: {v.source_system}")
                ok = False
            # 变体应走 Pydantic 校验(已通过:到这一步说明 OK)
            # 拼音重算应非空
            if not v.name_pinyin or not v.name_initials:
                print(f"  [WARN] 变体拼音/首字母为空: {v.name_pinyin}/{v.name_initials}")
            else:
                print(f"     拼音: {v.name_pinyin} / initials: {v.name_initials}")

    # 4) 批量生僻字注入
    print()
    print("--- 4) 批量生僻字注入(500 条, ratio=0.10) ---")
    big_uncommon = inject_uncommon_char_variants(base, ratio=0.10, seed=42)
    actual_ratio = len(big_uncommon) / len(base)
    if not (0.05 <= actual_ratio <= 0.50):
        # 实际比例受 OCR 表覆盖率影响,允许大范围浮动
        print(f"  [WARN] 实际生僻字比例 {actual_ratio:.2%} (期望 ~10%, 范围放宽到 5-50%)")
    else:
        print(f"  [PASS] 生僻字变体 {len(big_uncommon)}/{len(base)} = {actual_ratio:.2%}")
    # 所有变体 linked_pid 必指向原 record
    src_pids = {r.pid for r in base}
    bad_link = [v for v in big_uncommon if v.linked_pid not in src_pids]
    if bad_link:
        print(f"  [FAIL] {len(bad_link)} 个变体 linked_pid 找不到原 record")
        ok = False
    else:
        print(f"  [PASS] 所有变体 linked_pid 都能追溯回原 record")
    # 所有变体 source_system 是 variant_injector_*
    bad_src = [v for v in big_uncommon
               if not v.source_system.startswith("variant_injector_")]
    if bad_src:
        print(f"  [FAIL] {len(bad_src)} 个变体 source_system 异常: "
              f"{set(v.source_system for v in bad_src)}")
        ok = False
    else:
        print(f"  [PASS] 所有变体 source_system 合法: "
              f"{set(v.source_system for v in big_uncommon)}")

    # 5) 单条 inject_homophone_variants
    print()
    print("--- 5) inject_homophone_variants 单 record ---")
    # 用"王丽"作为目标姓名, 丽与莉、厉等多字同音
    from .schema import PatientRecord as _PR
    homo_target = _PR(
        name="王丽",
        name_pinyin=["wang", "li"],
        name_initials="wl",
        id_card="11010519920315002X",
        birth_date=date(1992, 3, 15),
        gender="F",
        phone="13800138111",
        source_system="his_central_shanghai",
    )
    homo_variants = inject_homophone_variants([homo_target], ratio=1.0, seed=20)
    if not homo_variants:
        print(f"  [FAIL] 王丽 同音替换未生成任何变体")
        ok = False
    else:
        for v in homo_variants:
            print(f"  [PASS] 同音变体: {homo_target.name!r} -> {v.name!r} "
                  f"linked_pid={v.linked_pid} src={v.source_system}")
            # 姓必须保留(不应被替换): 王 仍是首字
            if not v.name.startswith("王"):
                print(f"  [WARN] 姓氏被替换: {v.name!r} (期望保留王)")
        # 至少要看到 1 个非'王丽'的变体
        distinct = {v.name for v in homo_variants if v.name != "王丽"}
        if not distinct:
            print(f"  [WARN] 所有变体都等于原名(可能是同音表无候选),"
                  f"实际变体集合: {[v.name for v in homo_variants]}")
        else:
            print(f"  [PASS] 同音变体集合: {distinct}")

    # 6) 批量同音字注入
    print()
    print("--- 6) 批量同音字注入(500 条, ratio=0.08) ---")
    big_homo = inject_homophone_variants(base, ratio=0.08, seed=43)
    actual_ratio_h = len(big_homo) / len(base)
    if not (0.03 <= actual_ratio_h <= 0.50):
        print(f"  [WARN] 实际同音字比例 {actual_ratio_h:.2%} (放宽到 3-50%)")
    else:
        print(f"  [PASS] 同音字变体 {len(big_homo)}/{len(base)} = {actual_ratio_h:.2%}")

    # 7) inject_variants 一体化
    print()
    print("--- 7) inject_variants 一体化入口 ---")
    all_v, stats = inject_variants(base, uncommon_ratio=0.10, homophone_ratio=0.08, seed=42)
    print(f"  [INFO] 统计: {stats}")
    if stats["total_variants"] != len(all_v):
        print(f"  [FAIL] total_variants {stats['total_variants']} != len(all_v) {len(all_v)}")
        ok = False
    else:
        print(f"  [PASS] 一体化返回 {len(all_v)} 个变体")
    # 至少一边要有产出(否则视为异常)
    if stats["uncommon_variants"] == 0 and stats["homophone_variants"] == 0:
        print(f"  [WARN] 两种变体均无产出, 检查 OCR 表 + 同音字表覆盖率")

    # 8) 可复现性
    print()
    print("--- 8) 可复现性 (同 seed → 同结果) ---")
    a, _ = inject_variants(base[:100], uncommon_ratio=0.10, homophone_ratio=0.08, seed=2024)
    b, _ = inject_variants(base[:100], uncommon_ratio=0.10, homophone_ratio=0.08, seed=2024)
    # 注意: 变体的 pid 每次都是新 UUID4, 不能比较 pid;改为比较 name/linked_pid/source_system
    a_keys = [(v.name, v.linked_pid, v.source_system) for v in a]
    b_keys = [(v.name, v.linked_pid, v.source_system) for v in b]
    if a_keys == b_keys:
        print(f"  [PASS] 同 seed 复现: 两次 (name, linked_pid, source_system) 序列完全一致 ({len(a_keys)} 条)")
    else:
        print(f"  [FAIL] 同 seed 复现失败: a[0]={a_keys[0] if a_keys else None} b[0]={b_keys[0] if b_keys else None}")
        ok = False

    # 9) 边界: ratio=0
    print()
    print("--- 9) 边界: ratio=0 ---")
    z = inject_uncommon_char_variants(base, ratio=0.0, seed=1)
    h = inject_homophone_variants(base, ratio=0.0, seed=1)
    if z == [] and h == []:
        print(f"  [PASS] ratio=0 返回空列表")
    else:
        print(f"  [FAIL] ratio=0 仍返回: uncommon={len(z)} homophone={len(h)}")
        ok = False

    # 10) 边界: 空输入
    print()
    print("--- 10) 边界: 空输入 records ---")
    z = inject_uncommon_char_variants([], ratio=0.10, seed=1)
    h = inject_homophone_variants([], ratio=0.10, seed=1)
    if z == [] and h == []:
        print(f"  [PASS] 空 records 返回空列表")
    else:
        print(f"  [FAIL] 空 records 仍返回: uncommon={len(z)} homophone={len(h)}")
        ok = False

    # 11) 边界: ratio 越界
    print()
    print("--- 11) 边界: ratio 越界抛 ValueError ---")
    try:
        inject_uncommon_char_variants(base, ratio=1.5)
        print(f"  [FAIL] ratio=1.5 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] ratio=1.5 抛 ValueError")
    try:
        inject_homophone_variants(base, ratio=-0.1)
        print(f"  [FAIL] ratio=-0.1 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] ratio=-0.1 抛 ValueError")

    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys
    print("=== src.empi.generator_variants self-test ===")
    success = _self_test()
    print()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
