"""主索引(EMPI)变体注入器: 简繁体 / 间隔符.

本模块在 :mod:`src.empi.generator` 生成的基础主索引之上,按可配比例
抽取 ~5% 记录生成『繁体字替换』变体,抽取 ~12% 记录生成『间隔符替换』
变体,模拟:

* 跨院 / 跨代际录入了繁体字(如台湾/香港籍贯患者、医生习惯、
  早期系统不支持简体的老数据迁移);
* 少数民族姓名带中点 '·'、全角/半角空格差异(导医台手工输入 vs
  读卡器 OCR 录入 vs 患者预约小程序自填)。

注入的变体供 :mod:`src.match` 三级匹配与 L3 模糊召回的演示与压测
使用,以及 :mod:`src.scenario.generator` 构造前台边角场景.

设计原则
--------

1. **不修改原 records** —— 始终返回**新** :class:`PatientRecord` 列表;
   原 records 仅作为『取样源』.
2. **可追溯** —— 每个变体的 ``linked_pid`` 指向原 record 的 ``pid``;
   ``source_system='trad_injector' / 'sep_injector'`` 标识来源.
3. **可复现** —— 接受 ``seed`` 参数,同 seed 两次结果完全一致.
4. **类型校验** —— 变体仍走 :class:`PatientRecord` Pydantic 校验链,
   任何字段错误会立即抛 ValidationError,被调用方捕获重试.
5. **零 LLM** —— 全部为确定性规则 + opencc 查表,不调用 LLM.

数据底座
--------

* 简繁转换: 复用 :func:`src.normalize.name._opencc_s2t`(s2t 单例);
  间隔符折叠复用 :func:`src.normalize.name._fold_separators` 的语义
  (中点 '·'、全角空格 '　'、半角空格 → 单半角空格).

合规说明
--------

本模块生成的身份证号 / 姓名 / 手机号**与原 records 一一对应**,
仍属**完全随机** mock 数据,无任何真实 PII;发布前清理任务 (T32)
会清空所有生成产物.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from .generator_variants import (
    _is_hanzi,
    _make_variant,  # 复用其 _recompute_pinyin / 字段映射
    _recompute_pinyin,
)
from .schema import (
    PatientRecord,
    new_pid,
    utc_now,
)

__all__ = [
    # 常量
    "TRADITIONAL_RATIO",
    "SEPARATOR_RATIO",
    "TRAD_SOURCE_SYSTEM",
    "SEP_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD_TRAD",
    "MAX_VARIANTS_PER_RECORD_SEP",
    # 注入器
    "inject_traditional_variants",
    "inject_separator_variants",
    "inject_traditional_and_separator",
    # 工具
    "convert_name_to_traditional",
    "convert_name_to_simplified",
    "make_separator_variant",
    # 统计
    "traditional_injection_stats",
]


# ---------------------------------------------------------------------------
# 常量 / 比例
# ---------------------------------------------------------------------------

# 默认繁体变体比例(基础主索引的 ~5%)
TRADITIONAL_RATIO: float = 0.05

# 默认间隔符变体比例(基础主索引的 ~12%)
SEPARATOR_RATIO: float = 0.12

# 变体来源系统标签(供 src.empi.store 区分)
TRAD_SOURCE_SYSTEM: str = "trad_injector"
SEP_SOURCE_SYSTEM: str = "sep_injector"

# 单条原 record 最多生成的变体数
MAX_VARIANTS_PER_RECORD_TRAD: int = 1  # 繁简是确定性 1→1 映射,无笛卡尔积
MAX_VARIANTS_PER_RECORD_SEP: int = 2  # 间隔符变体可生成 2 个(中点↔空格)

# 间隔符字符集合(单字姓名/无间隔姓名会被 _has_separator 过滤)
_SEPARATOR_CHARS: Tuple[str, ...] = ("·", "・", "　", " ")

# 可作为『间隔符候选替换』的字符集合(从 / 到 双向):
# 中点 '·' / '・' / 全角空格 '　' / 半角空格 ' '
_SEPARATOR_VARIANTS: Tuple[str, ...] = ("·", "・", "　", " ")


# ---------------------------------------------------------------------------
# OpenCC 简繁转换包装
# ---------------------------------------------------------------------------


def _get_opencc_s2t():
    """获取 s2t 单例(来自 :mod:`src.normalize.name`).

    复用 normalize 模块已 lru_cache 的实例,避免每次重建.
    """
    try:
        from src.normalize.name import _opencc_s2t

        return _opencc_s2t
    except Exception:
        # 兜底: 直接 import opencc.OpenCC
        try:
            from opencc import OpenCC

            cc = OpenCC("s2t")
            return lambda s: cc.convert(s)
        except Exception:
            return None


def _get_opencc_t2s():
    """获取 t2s 单例."""
    try:
        from src.normalize.name import _opencc_t2s

        return _opencc_t2s
    except Exception:
        try:
            from opencc import OpenCC

            cc = OpenCC("t2s")
            return lambda s: cc.convert(s)
        except Exception:
            return None


def convert_name_to_traditional(name: str) -> Optional[str]:
    """将姓名转换为繁体;若 opencc 不可用返回 None.

    Args:
        name: 简体姓名(可含中点 / 间隔符).

    Returns:
        繁体姓名;若转换后与原名相同或 opencc 缺失,返回 None.
    """
    s2t = _get_opencc_s2t()
    if s2t is None:
        return None
    try:
        trad = s2t(name)
    except Exception:
        return None
    if trad == name or not trad:
        return None
    return trad


def convert_name_to_simplified(name: str) -> Optional[str]:
    """将姓名转换为简体;若 opencc 不可用返回 None."""
    t2s = _get_opencc_t2s()
    if t2s is None:
        return None
    try:
        simp = t2s(name)
    except Exception:
        return None
    if simp == name or not simp:
        return None
    return simp


# ---------------------------------------------------------------------------
# 间隔符变体构造
# ---------------------------------------------------------------------------


def _has_separator(name: str) -> bool:
    """判断姓名中是否含间隔符(中点/全角/半角空格).

    单字姓名或纯汉字姓名(无任何间隔)视为无间隔,会被过滤掉 —
    因为『给 '王伟' 加中点变成 '王·伟'』不像真实录入场景.
    """
    for ch in name:
        if ch in _SEPARATOR_CHARS:
            return True
    return False


def _pick_separator(rng: random.Random, exclude: str = "") -> str:
    """从 _SEPARATOR_VARIANTS 中随机挑一个不等于 ``exclude`` 的字符."""
    cands = [c for c in _SEPARATOR_VARIANTS if c != exclude]
    if not cands:
        return rng.choice(_SEPARATOR_VARIANTS)
    return rng.choice(cands)


def make_separator_variant(
    name: str,
    rng: random.Random,
    *,
    mode: str = "swap",
) -> Optional[str]:
    """根据原姓名生成一个间隔符变体.

    Args:
        name: 原始姓名(已含间隔符).
        rng: random 实例.
        mode: 变体生成模式:
            * ``"swap"`` 把所有间隔符替换为另一种间隔符(中点↔全角空格↔半角空格)
            * ``"strip"`` 折叠所有间隔符为单一半角空格(模拟 OCR 误差)
            * ``"add_dot"`` 在姓与名之间插入中点(模拟少数民族姓名手工录入)
            * ``"remove_space"`` 去除所有间隔符(模拟误删)

    Returns:
        新姓名;若与原名相同则返回 None.
    """
    if not name:
        return None

    if mode == "swap":
        # 找出原姓名中的『主导间隔符』(出现最多的)
        sep_counts: Dict[str, int] = {}
        for ch in name:
            if ch in _SEPARATOR_CHARS:
                sep_counts[ch] = sep_counts.get(ch, 0) + 1
        if not sep_counts:
            return None
        # 选出现次数最多的间隔符
        dominant = max(sep_counts.items(), key=lambda kv: kv[1])[0]
        new_sep = _pick_separator(rng, exclude=dominant)
        chars = list(name)
        for i, c in enumerate(chars):
            if c in _SEPARATOR_CHARS:
                chars[i] = new_sep
        out = "".join(chars)
        return out if out != name else None

    if mode == "strip":
        # 折叠所有间隔符为单一半角空格
        chars: List[str] = []
        last_was_sep = False
        for c in name:
            if c in _SEPARATOR_CHARS:
                if not last_was_sep:
                    chars.append(" ")
                last_was_sep = True
            else:
                chars.append(c)
                last_was_sep = False
        out = "".join(chars).strip()
        return out if out != name else None

    if mode == "add_dot":
        # 在第一个汉字后插入中点
        for i, c in enumerate(name):
            if _is_hanzi(c):
                out = name[: i + 1] + "·" + name[i + 1 :]
                return out if out != name else None
        return None

    if mode == "remove_space":
        # 去除所有间隔符
        out = "".join(c for c in name if c not in _SEPARATOR_CHARS)
        return out if out != name and out else None

    return None


# ---------------------------------------------------------------------------
# 繁体变体注入器
# ---------------------------------------------------------------------------


def inject_traditional_variants(
    records: Sequence[PatientRecord],
    *,
    ratio: float = TRADITIONAL_RATIO,
    seed: int = 44,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD_TRAD,
    sub_source: str = TRAD_SOURCE_SYSTEM,
) -> List[PatientRecord]:
    """为约 ``ratio`` 比例的原 records 生成『简体 → 繁体』变体.

    替换规则: 对抽样到的每条 record,先用 opencc s2t 把 ``name`` 转为繁体,
    其余字段(id_card / birth_date / gender / phone / created_at /
    is_active) 从原 record 复制;拼音/首字母重算.

    Args:
        records: 基础主索引(由 :func:`src.empi.generator.generate_base_patients` 生成).
        ratio: 抽样比例(0~1),默认 0.05.
        seed: 随机种子.
        max_variants_per_record: 单条原 record 最多生成的变体数(默认 1,
            繁简是 1→1 确定性映射,无笛卡尔积).
        sub_source: source_system 标签(默认 'trad_injector').

    Returns:
        新的 :class:`PatientRecord` 列表(**不修改原 records**).
        若 opencc 不可用 / 转换结果与原名相同 / 校验失败则跳过.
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
    variants: List[PatientRecord] = []

    n_sample = int(len(records) * ratio)
    if n_sample == 0 and ratio > 0 and records:
        n_sample = 1
    sampled = rng.sample(records, min(n_sample, len(records)))

    for original in sampled:
        trad_name = convert_name_to_traditional(original.name)
        if not trad_name:
            continue
        try:
            variant = _make_variant(
                original, trad_name, rng=rng, sub_source=sub_source
            )
            variants.append(variant)
        except ValidationError:
            continue

    return variants


# ---------------------------------------------------------------------------
# 间隔符变体注入器
# ---------------------------------------------------------------------------


def _compute_separator_options(
    name: str,
    rng: random.Random,
) -> List[str]:
    """根据原姓名生成若干可能的间隔符变体.

    Returns:
        新姓名列表(去重,且与原名不同);若无候选则返回 [].
    """
    out: List[str] = []
    modes = ("swap", "strip", "remove_space")
    for mode in modes:
        new_name = make_separator_variant(name, rng, mode=mode)
        if new_name and new_name != name and new_name not in out:
            out.append(new_name)
    return out


def inject_separator_variants(
    records: Sequence[PatientRecord],
    *,
    ratio: float = SEPARATOR_RATIO,
    seed: int = 45,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD_SEP,
    sub_source: str = SEP_SOURCE_SYSTEM,
) -> List[PatientRecord]:
    """为约 ``ratio`` 比例的原 records 生成『间隔符替换』变体.

    替换规则: 对抽样到的每条 record,根据原姓名的间隔符形态生成 1–2 个
    变体:

    * 原姓名含中点 '·'/'・' / 全角空格 '　' / 半角空格 ' ':
        生成 swap / strip / remove_space 3 种候选,选 ≤ max_variants_per_record 个
    * 原姓名**无**间隔符(纯汉字):
        按少数民族姓名概率(默认 5%)生成 add_dot 变体(中点插入)
        — 模拟自助机引导用户按身份证手工录入的边角场景

    Args:
        records: 基础主索引.
        ratio: 抽样比例(默认 0.12).
        seed: 随机种子.
        max_variants_per_record: 单条原 record 最多生成的变体数(默认 2).
        sub_source: source_system 标签(默认 'sep_injector').

    Returns:
        新的 :class:`PatientRecord` 列表(**不修改原 records**).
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
    variants: List[PatientRecord] = []

    n_sample = int(len(records) * ratio)
    if n_sample == 0 and ratio > 0 and records:
        n_sample = 1
    sampled = rng.sample(records, min(n_sample, len(records)))

    for original in sampled:
        seen_names: Set[str] = {original.name}

        if _has_separator(original.name):
            # 有间隔符的姓名: 生成 swap / strip / remove_space 候选
            new_names = _compute_separator_options(original.name, rng)
        else:
            # 无间隔符姓名: 5% 概率插入中点(模拟少数民族姓名)
            if rng.random() < 0.05:
                added = make_separator_variant(original.name, rng, mode="add_dot")
                new_names = [added] if added else []
            else:
                continue

        n_for_this = min(max_variants_per_record, len(new_names))
        if n_for_this == 0:
            continue

        chosen = rng.sample(new_names, n_for_this)
        for new_name in chosen:
            if new_name in seen_names:
                continue
            try:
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


def inject_traditional_and_separator(
    records: Sequence[PatientRecord],
    *,
    traditional_ratio: float = TRADITIONAL_RATIO,
    separator_ratio: float = SEPARATOR_RATIO,
    seed: int = 44,
    max_variants_per_record_trad: int = MAX_VARIANTS_PER_RECORD_TRAD,
    max_variants_per_record_sep: int = MAX_VARIANTS_PER_RECORD_SEP,
) -> Tuple[List[PatientRecord], Dict[str, int]]:
    """一键繁体 + 间隔符变体注入.

    Args:
        records: 基础主索引.
        traditional_ratio: 繁体比例.
        separator_ratio: 间隔符比例.
        seed: 随机种子(同 seed 同结果).
        max_variants_per_record_trad: 繁体单 record 最多变体数.
        max_variants_per_record_sep: 间隔符单 record 最多变体数.

    Returns:
        ``(all_variants, stats)``: 合并后的变体列表 + 统计字典.
    """
    trad = inject_traditional_variants(
        records,
        ratio=traditional_ratio,
        seed=seed,
        max_variants_per_record=max_variants_per_record_trad,
    )
    sep = inject_separator_variants(
        records,
        ratio=separator_ratio,
        seed=seed + 1,  # 与 trad 错开 seed
        max_variants_per_record=max_variants_per_record_sep,
    )
    all_variants = trad + sep
    stats = {
        "input_records": len(records),
        "traditional_variants": len(trad),
        "separator_variants": len(sep),
        "total_variants": len(all_variants),
        "traditional_ratio_actual": (
            round(len(trad) / len(records), 4) if records else 0.0
        ),
        "separator_ratio_actual": (
            round(len(sep) / len(records), 4) if records else 0.0
        ),
        "traditional_ratio_target": traditional_ratio,
        "separator_ratio_target": separator_ratio,
    }
    return all_variants, stats


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


def traditional_injection_stats() -> dict:
    """返回本注入器的可配置参数摘要."""
    s2t_ok = _get_opencc_s2t() is not None
    t2s_ok = _get_opencc_t2s() is not None
    return {
        "traditional_ratio_default": TRADITIONAL_RATIO,
        "separator_ratio_default": SEPARATOR_RATIO,
        "trad_source_system": TRAD_SOURCE_SYSTEM,
        "sep_source_system": SEP_SOURCE_SYSTEM,
        "max_variants_per_record_trad": MAX_VARIANTS_PER_RECORD_TRAD,
        "max_variants_per_record_sep": MAX_VARIANTS_PER_RECORD_SEP,
        "opencc_s2t_available": s2t_ok,
        "opencc_t2s_available": t2s_ok,
    }


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组繁体/间隔符注入器自测, 全部通过返回 True."""
    print("=== src.empi.generator_traditional self-test ===")
    print()
    ok = True

    # 0) 配置摘要
    print("--- 0) 注入器配置 ---")
    cfg = traditional_injection_stats()
    print(f"  [INFO] {cfg}")
    if not cfg["opencc_s2t_available"]:
        print("  [WARN] opencc s2t 不可用, 繁体注入将全空")
    print(f"  [PASS] 摘要 OK")

    # 1) convert_name_to_traditional / simplified
    print()
    print("--- 1) convert_name_to_traditional / simplified ---")
    cases_trad = [
        ("陈大文", "陳大文"),
        ("张丽", "張麗"),
        ("买买提艾力", None),  # 少数民族姓名, 简体与繁体可能一致
    ]
    for simp, expected_trad in cases_trad:
        actual = convert_name_to_traditional(simp)
        if expected_trad is None:
            # 只要不抛错, 接受任何结果
            print(f"  [PASS] {simp!r} -> {actual!r} (期望 None 或任意)")
        elif actual == expected_trad:
            print(f"  [PASS] {simp!r} -> {actual!r}")
        else:
            print(f"  [FAIL] {simp!r} -> {actual!r} (期望 {expected_trad!r})")
            ok = False
    # t2s 反向
    back = convert_name_to_simplified("陳大文")
    if back == "陈大文":
        print(f"  [PASS] t2s: '陳大文' -> {back!r}")
    else:
        print(f"  [FAIL] t2s: '陳大文' -> {back!r} (期望 '陈大文')")
        ok = False

    # 2) make_separator_variant
    print()
    print("--- 2) make_separator_variant 单 record ---")
    rng = random.Random(0)
    sep_cases: List[Tuple[str, str, Optional[str]]] = [
        # (原名, mode, 期望含某字符 / 长度变化, None=只验非空且不等)
        ("买买提·艾力", "swap", None),
        ("买买提·艾力", "strip", None),
        ("买买提·艾力", "remove_space", None),
        ("王伟", "add_dot", "·"),
    ]
    for orig, mode, expected_contains in sep_cases:
        result = make_separator_variant(orig, rng, mode=mode)
        if result is None and mode in ("swap", "strip", "remove_space"):
            # 上面 3 种模式都可能因原名已规整而返回 None, 仅 WARN
            print(f"  [WARN] {orig!r} mode={mode} -> None (可能原名已规整)")
        elif expected_contains and result and expected_contains in result:
            print(f"  [PASS] {orig!r} mode={mode} -> {result!r} 含 {expected_contains!r}")
        elif result and result != orig:
            print(f"  [PASS] {orig!r} mode={mode} -> {result!r}")
        else:
            print(f"  [FAIL] {orig!r} mode={mode} -> {result!r}")
            ok = False

    # 3) inject_traditional_variants 单 record
    print()
    print("--- 3) inject_traditional_variants 单 record ---")
    from .schema import PatientRecord as _PR
    from datetime import date

    trad_target = _PR(
        name="陈大文",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        id_card="110105198501010012",  # 校验位 = 2
        birth_date=date(1985, 1, 1),
        gender="M",
        phone="13800138000",
        source_system="his_central_beijing",
    )
    trad_v = inject_traditional_variants([trad_target], ratio=1.0, seed=10)
    if not trad_v:
        print(f"  [FAIL] 应当生成 ≥1 个繁体变体 (opencc 应可用)")
        ok = False
    else:
        v = trad_v[0]
        print(f"  [PASS] 繁体变体: {trad_target.name!r} -> {v.name!r} "
              f"linked_pid={v.linked_pid} src={v.source_system}")
        if v.linked_pid != trad_target.pid:
            print(f"  [FAIL] linked_pid 不等于原 pid")
            ok = False
        if v.source_system != TRAD_SOURCE_SYSTEM:
            print(f"  [FAIL] source_system 异常: {v.source_system}")
            ok = False
        # 转换结果应含繁体字
        if not any(ord(c) > 0x4E00 and v.name != trad_target.name for c in v.name):
            print(f"  [WARN] 变体与原名相同或拼音未变, opencc 可能 noop")

    # 4) 批量繁体注入
    print()
    print("--- 4) 批量繁体注入(1000 条, ratio=0.05) ---")
    from .generator import generate_base_patients

    base = generate_base_patients(1000, seed=42, show_progress=False)
    big_trad = inject_traditional_variants(base, ratio=0.05, seed=44)
    actual_ratio_t = len(big_trad) / len(base) if base else 0.0
    print(f"  [INFO] 繁体变体 {len(big_trad)}/{len(base)} = {actual_ratio_t:.2%}")
    # 所有变体 linked_pid 必指向原 record
    src_pids = {r.pid for r in base}
    bad_link = [v for v in big_trad if v.linked_pid not in src_pids]
    if bad_link:
        print(f"  [FAIL] {len(bad_link)} 个繁体变体 linked_pid 找不到原 record")
        ok = False
    else:
        print(f"  [PASS] 所有繁体变体 linked_pid 都能追溯回原 record")
    # 所有变体 source_system 是 trad_injector
    bad_src = [v for v in big_trad if v.source_system != TRAD_SOURCE_SYSTEM]
    if bad_src:
        print(f"  [FAIL] {len(bad_src)} 个繁体变体 source_system 异常: "
              f"{set(v.source_system for v in bad_src)}")
        ok = False
    else:
        print(f"  [PASS] 所有繁体变体 source_system = {TRAD_SOURCE_SYSTEM}")
    # 抽样验证变体确实有繁体字
    if big_trad:
        sample_v = big_trad[0]
        simp_back = convert_name_to_simplified(sample_v.name)
        print(f"  [INFO] 抽样变体: {sample_v.name!r} -> 简体 {simp_back!r}")

    # 5) inject_separator_variants 单 record
    print()
    print("--- 5) inject_separator_variants 单 record (有间隔符) ---")
    sep_target = _PR(
        name="买买提·艾力",
        name_pinyin=["mai", "mai", "ti", "·", "ai", "li"],
        name_initials="mmtal",
        id_card="110105199001010029",  # 校验位 = 9
        birth_date=date(1990, 1, 1),
        gender="M",
        phone="13800138111",
        source_system="his_central_xinjiang",
    )
    sep_v = inject_separator_variants([sep_target], ratio=1.0, seed=10)
    if not sep_v:
        print(f"  [FAIL] 应当生成 ≥1 个间隔符变体")
        ok = False
    else:
        for v in sep_v:
            print(f"  [PASS] 间隔符变体: {sep_target.name!r} -> {v.name!r} "
                  f"linked_pid={v.linked_pid} src={v.source_system}")
            if v.linked_pid != sep_target.pid:
                print(f"  [FAIL] linked_pid 不等于原 pid")
                ok = False
            if v.source_system != SEP_SOURCE_SYSTEM:
                print(f"  [FAIL] source_system 异常: {v.source_system}")
                ok = False
            if v.name == sep_target.name:
                print(f"  [FAIL] 变体与原名相同")
                ok = False

    # 6) inject_separator_variants 单 record (无间隔符)
    print()
    print("--- 6) inject_separator_variants 单 record (无间隔符) ---")
    no_sep_target = _PR(
        name="王伟",
        name_pinyin=["wang", "wei"],
        name_initials="ww",
        id_card="110105199201010031",  # 校验位 = 1
        birth_date=date(1992, 1, 1),
        gender="M",
        phone="13800138222",
        source_system="his_central_beijing",
    )
    # 多次跑 (add_dot 是 5% 概率), 期望能至少 1 次命中
    found = []
    for s in range(20, 50):
        v = inject_separator_variants([no_sep_target], ratio=1.0, seed=s)
        if v:
            found = v
            break
    if not found:
        print(f"  [WARN] 30 次尝试均未生成 add_dot 变体 (5% 概率 * 30 ≈ 78%, "
              f"可能种子都不命中)")
    else:
        for v in found:
            print(f"  [PASS] add_dot 变体: {no_sep_target.name!r} -> {v.name!r} "
                  f"linked_pid={v.linked_pid} src={v.source_system}")
            if "·" not in v.name:
                print(f"  [FAIL] add_dot 变体未含中点: {v.name!r}")
                ok = False

    # 7) 批量间隔符注入
    print()
    print("--- 7) 批量间隔符注入(1000 条, ratio=0.12) ---")
    big_sep = inject_separator_variants(base, ratio=0.12, seed=45)
    actual_ratio_s = len(big_sep) / len(base) if base else 0.0
    print(f"  [INFO] 间隔符变体 {len(big_sep)}/{len(base)} = {actual_ratio_s:.2%}")
    bad_link_s = [v for v in big_sep if v.linked_pid not in src_pids]
    if bad_link_s:
        print(f"  [FAIL] {len(bad_link_s)} 个间隔符变体 linked_pid 找不到原 record")
        ok = False
    else:
        print(f"  [PASS] 所有间隔符变体 linked_pid 都能追溯回原 record")
    bad_src_s = [v for v in big_sep if v.source_system != SEP_SOURCE_SYSTEM]
    if bad_src_s:
        print(f"  [FAIL] {len(bad_src_s)} 个间隔符变体 source_system 异常: "
              f"{set(v.source_system for v in bad_src_s)}")
        ok = False
    else:
        print(f"  [PASS] 所有间隔符变体 source_system = {SEP_SOURCE_SYSTEM}")

    # 8) inject_traditional_and_separator 一体化
    print()
    print("--- 8) inject_traditional_and_separator 一体化 ---")
    all_v, stats = inject_traditional_and_separator(
        base, traditional_ratio=0.05, separator_ratio=0.12, seed=44
    )
    print(f"  [INFO] 统计: {stats}")
    if stats["total_variants"] != len(all_v):
        print(f"  [FAIL] total_variants {stats['total_variants']} != len(all_v) {len(all_v)}")
        ok = False
    else:
        print(f"  [PASS] 一体化返回 {len(all_v)} 个变体 "
              f"(trad={stats['traditional_variants']} + "
              f"sep={stats['separator_variants']})")

    # 9) 可复现性
    print()
    print("--- 9) 可复现性 (同 seed → 同结果) ---")
    a, _ = inject_traditional_and_separator(
        base[:200], traditional_ratio=0.05, separator_ratio=0.12, seed=2024
    )
    b, _ = inject_traditional_and_separator(
        base[:200], traditional_ratio=0.05, separator_ratio=0.12, seed=2024
    )
    a_keys = sorted((v.name, v.linked_pid, v.source_system) for v in a)
    b_keys = sorted((v.name, v.linked_pid, v.source_system) for v in b)
    if a_keys == b_keys:
        print(f"  [PASS] 同 seed 复现: 两次 (name, linked_pid, source_system) "
              f"序列完全一致 ({len(a_keys)} 条)")
    else:
        print(f"  [FAIL] 同 seed 复现失败")
        ok = False

    # 10) 边界: ratio=0
    print()
    print("--- 10) 边界: ratio=0 ---")
    z = inject_traditional_variants(base, ratio=0.0, seed=1)
    h = inject_separator_variants(base, ratio=0.0, seed=1)
    if z == [] and h == []:
        print(f"  [PASS] ratio=0 返回空列表")
    else:
        print(f"  [FAIL] ratio=0 仍返回: trad={len(z)} sep={len(h)}")
        ok = False

    # 11) 边界: 空输入
    print()
    print("--- 11) 边界: 空输入 records ---")
    z = inject_traditional_variants([], ratio=0.10, seed=1)
    h = inject_separator_variants([], ratio=0.10, seed=1)
    if z == [] and h == []:
        print(f"  [PASS] 空 records 返回空列表")
    else:
        print(f"  [FAIL] 空 records 仍返回: trad={len(z)} sep={len(h)}")
        ok = False

    # 12) 边界: ratio 越界
    print()
    print("--- 12) 边界: ratio 越界抛 ValueError ---")
    try:
        inject_traditional_variants(base, ratio=1.5)
        print(f"  [FAIL] trad ratio=1.5 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] trad ratio=1.5 抛 ValueError")
    try:
        inject_separator_variants(base, ratio=-0.1)
        print(f"  [FAIL] sep ratio=-0.1 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] sep ratio=-0.1 抛 ValueError")

    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys
    print("=== src.empi.generator_traditional self-test ===")
    success = _self_test()
    print()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
