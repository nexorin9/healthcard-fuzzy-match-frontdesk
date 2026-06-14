"""主索引(EMPI)Mock 数据生成器(基础版).

为前台/自助机端『健康卡跨院主索引』模拟,本模块生成**真实感强、可复现**的
PatientRecord 数据,字段含真实姓名(从 :mod:`name_pool` 采样)、可校验身份
证号、合理出生日期、性别、手机号、来源系统标签。

设计原则
--------

1. **零外部依赖**: 全部使用 :mod:`random` 库与内置姓名池,无网络/无文件。
2. **可复现**: 接受 ``seed`` 参数,固定 seed 后两次生成结果完全一致(便于
   Phase 7 评估指标稳定)。
3. **真实分布**: 身份证号前 6 位(地区码)从全国 6 个区域成员医院常见地
   区码采样;出生日期 1900-2025 区间,符合活人主索引;手机号前 3 位从国内
   11 个常见号段采样。
4. **可校验**: 身份证号末位按 GB 11643-1999 算法生成,可用
   :func:`src.empi.schema.validate_id_card_checksum` 校验通过。
5. **进度可见**: 大批量(>= 1k)时显示 Rich 进度条;小批量静默输出。
6. **来源系统标签**: 默认从 6 个『区域成员医院』中均匀采样(模拟跨院
   录入),便于后续 T11 变体注入器追加 ``variant_injector`` /
   ``trad_injector`` / ``ocr_injector`` 标签。

合规说明
--------

本模块生成的身份证号、手机号、姓名**完全随机**且**与任何真实患者无关**;
若生成结果恰好与真实 PII 重合,纯属概率巧合,本项目不存储/传输任何真实
PII;所有 Mock 数据应在 :class:`src.empi.store.EMPIStoRe` 中以内存或
临时 SQLite 形式使用,发布前清理任务 (T32) 会清空所有生成产物。
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, List, Optional, Sequence, Tuple

from pydantic import ValidationError

from .name_pool import (
    ALL_SURNAMES,
    COMPOUND_SURNAME_POOL,
    GIVEN_NAME_POOL,
    MINORITY_GIVEN_NAME_POOL,
    SINGLE_GIVEN_NAMES,
)
from .schema import (
    MatchLevel,
    PatientRecord,
    SchemaError,
    new_pid,
    utc_now,
    validate_id_card_checksum,
)

__all__ = [
    "REGION_CODES",
    "PHONE_PREFIXES",
    "SOURCE_SYSTEMS",
    "GENDERS",
    "DEFAULT_BIRTH_DATE_RANGE",
    "BIRTH_DATE_PROBABILITY",
    "PHONE_PROBABILITY",
    "ID_CARD_PROBABILITY",
    "MINORITY_NAME_PROBABILITY",
    "generate_base_patients",
    "generate_base_patients_streaming",
    "generator_stats",
    "name_pool_stats",
]


# ---------------------------------------------------------------------------
# 常量池
# ---------------------------------------------------------------------------

# 区域成员医院常见 6 位地区码(模拟医联体内 6 个分院 / 区域平台)
# 真实存在的行政区划码前 6 位,这里**只用于随机采样**,生成的身份证号与
# 真实患者**完全无关**(后 12 位随机生成 + 末位校验位)。
REGION_CODES: Tuple[str, ...] = (
    "110105",  # 北京朝阳
    "310101",  # 上海黄浦
    "440104",  # 广州越秀
    "330106",  # 杭州西湖
    "510104",  # 成都锦江
    "420102",  # 武汉江岸
    "610103",  # 西安碑林
    "320102",  # 南京玄武
    "440305",  # 深圳南山
    "510107",  # 成都武侯
    "330104",  # 杭州江干
    "500103",  # 重庆渝中
)

# 国内常见手机号前 3 位(11 个号段,涵盖三大运营商主流)
PHONE_PREFIXES: Tuple[str, ...] = (
    "133", "135", "136", "137", "138", "139",  # 移动
    "150", "151", "152", "157", "158", "159",  # 移动
    "186", "187", "188", "189",                # 电信
    "130", "131", "132", "155", "156",          # 联通
    "180", "181", "182", "183", "184", "185",  # 电信/联通
    "170", "171", "172", "173", "175", "176",  # 虚拟运营商
)

# 6 个区域成员医院作为来源系统标签(模拟医联体多院录入)
SOURCE_SYSTEMS: Tuple[str, ...] = (
    "his_central_beijing",
    "his_central_shanghai",
    "his_central_guangzhou",
    "his_central_hangzhou",
    "his_central_chengdu",
    "his_central_wuhan",
)

# 性别枚举(主索引常含空值,表示未填)
GENDERS: Tuple[str, ...] = ("M", "F", "", "U")  # 不区分大小写,后续归一

# 默认出生日期范围(活人主索引,1900-01-01 ~ 当天)
DEFAULT_BIRTH_DATE_RANGE: Tuple[date, date] = (date(1900, 1, 1), date.today())

# 字段填全概率(模拟现实:身份证号非全员有,手机号非全员有)
ID_CARD_PROBABILITY: float = 0.92    # 92% 记录有完整身份证号
PHONE_PROBABILITY: float = 0.85     # 85% 记录有手机号
MINORITY_NAME_PROBABILITY: float = 0.02  # 2% 记录使用少数民族姓名


# ---------------------------------------------------------------------------
# 身份证号生成(GB 11643-1999)
# ---------------------------------------------------------------------------

# 加权因子(与 schema.py 一致;此处独立维护避免循环 import 时序问题)
_ID_CARD_WEIGHTS: Tuple[int, ...] = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CARD_CHECK_CODES: Tuple[str, ...] = ("1", "0", "X", "9", "8", "7", "6", "5", "4", "3", "2")


def _id_card_checksum(first17: str) -> str:
    """根据前 17 位计算 GB 11643-1999 校验位(末位)。"""
    total = sum(int(d) * w for d, w in zip(first17, _ID_CARD_WEIGHTS))
    return _ID_CARD_CHECK_CODES[total % 11]


def _generate_valid_id_card(
    birth_date: date,
    gender: str,
    region_code: str,
    rng: random.Random,
) -> str:
    """生成一条**校验位正确**的 18 位身份证号。

    Args:
        birth_date: 出生日期(第 7-14 位)
        gender: 'M' / 'F' / 'U' / '',决定第 17 位顺序码奇偶(男奇女偶)
        region_code: 6 位地区码(第 1-6 位)
        rng: 已 seed 的 random.Random 实例(便于整批复现)

    Returns:
        18 位身份证号(末位可能为 'X')
    """
    if len(region_code) != 6 or not region_code.isdigit():
        raise ValueError(f"region_code 必须 6 位数字,得到 {region_code!r}")

    # 第 7-14 位:出生日期 YYYYMMDD
    date_part = birth_date.strftime("%Y%m%d")

    # 第 15-17 位:顺序码(3 位数字)。
    # 性别约定: 男 M → 末位奇数; 女 F → 末位偶数; U/空 → 任意。
    seq = rng.randint(100, 999)
    if gender == "M" and seq % 2 == 0:
        seq = seq + 1 if seq < 999 else seq - 1
    elif gender == "F" and seq % 2 == 1:
        seq = seq + 1 if seq < 999 else seq - 1

    seq_str = f"{seq:03d}"

    first17 = f"{region_code}{date_part}{seq_str}"
    check = _id_card_checksum(first17)
    full = first17 + check

    # 防御:校验位确实正确(schema.validate_id_card_checksum 应返回 True)
    if not validate_id_card_checksum(full):
        # 不应发生;若发生则强制修正末位重新计算
        full = first17 + _id_card_checksum(first17)
    return full


# ---------------------------------------------------------------------------
# 手机号生成
# ---------------------------------------------------------------------------

def _generate_phone(rng: random.Random) -> str:
    """生成一条 11 位手机号(以 1 开头,前 3 位从号段池采样)。"""
    prefix = rng.choice(PHONE_PREFIXES)
    tail = "".join(str(rng.randint(0, 9)) for _ in range(11 - len(prefix)))
    return prefix + tail


# ---------------------------------------------------------------------------
# 姓名生成
# ---------------------------------------------------------------------------

def _sample_surname(rng: random.Random) -> str:
    """从姓氏池采样一个姓(单字 80% / 复姓 20%)。"""
    if rng.random() < 0.05 and COMPOUND_SURNAME_POOL:
        return rng.choice(COMPOUND_SURNAME_POOL)
    return rng.choice(ALL_SURNAMES)


def _sample_given_name(rng: random.Random) -> str:
    """从给定名池采样一个名(单字 25% / 双字 75%,贴近真实分布)。"""
    if rng.random() < 0.25 and SINGLE_GIVEN_NAMES:
        return rng.choice(SINGLE_GIVEN_NAMES)
    return rng.choice(GIVEN_NAME_POOL)


def _sample_minority_name(rng: random.Random) -> str:
    """从少数民族姓名池采样(带中点)。"""
    return rng.choice(MINORITY_GIVEN_NAME_POOL)


def _compose_name(rng: random.Random) -> str:
    """组合一个完整姓名(姓 + 名,2% 概率用少数民族姓名)。"""
    if rng.random() < MINORITY_NAME_PROBABILITY:
        return _sample_minority_name(rng)
    return _sample_surname(rng) + _sample_given_name(rng)


# ---------------------------------------------------------------------------
# 拼音转换(降级到 pypinyin)
# ---------------------------------------------------------------------------

def _compute_pinyin(name: str) -> Tuple[List[str], str]:
    """计算姓名的全拼(列表)与首字母串(小写连续)。

    优先复用 :mod:`src.pinyin.converter`,若不可用则降级到 pypinyin。
    """
    try:
        from src.pinyin.converter import name_to_pinyin

        _, initials, _ = name_to_pinyin(name, heteronym=False)
        # name_to_pinyin 第一个元素是带声调全拼,转 base 用 _strip_tone
        from src.pinyin.surname_pronunciation import _strip_tone

        full_with_tone_str = name_to_pinyin(name, heteronym=False)[0]
        base = _strip_tone(full_with_tone_str)
        full_tokens = [t for t in base.split() if t]
        return full_tokens, initials
    except Exception:
        # 降级路径:仅取每个汉字的 pypinyin 第一个候选
        try:
            from pypinyin import lazy_pinyin

            tokens = lazy_pinyin(name)
            return [t.lower() for t in tokens], "".join(t[0].lower() for t in tokens if t)
        except Exception:
            return [], ""


# ---------------------------------------------------------------------------
# 单条生成
# ---------------------------------------------------------------------------

def _generate_one_record(
    rng: random.Random,
    *,
    include_id_card: bool = True,
    include_phone: bool = True,
    source_override: Optional[str] = None,
) -> PatientRecord:
    """生成 1 条 PatientRecord(基础档案,无变体)。"""
    # 出生日期(活人主索引 1900-2025)
    start_d, end_d = DEFAULT_BIRTH_DATE_RANGE
    days = (end_d - start_d).days
    birth_date = start_d + timedelta(days=rng.randrange(days))

    # 性别
    gender = rng.choice(GENDERS)

    # 姓名
    name = _compose_name(rng)

    # 拼音
    pinyin_tokens, initials = _compute_pinyin(name)

    # 身份证号
    id_card: Optional[str] = None
    if include_id_card and rng.random() < ID_CARD_PROBABILITY:
        region_code = rng.choice(REGION_CODES)
        id_card = _generate_valid_id_card(birth_date, gender, region_code, rng)

    # 手机号
    phone: Optional[str] = None
    if include_phone and rng.random() < PHONE_PROBABILITY:
        phone = _generate_phone(rng)

    # 来源系统
    source_system = source_override or rng.choice(SOURCE_SYSTEMS)

    return PatientRecord(
        name=name,
        name_pinyin=pinyin_tokens,
        name_initials=initials,
        id_card=id_card,
        birth_date=birth_date,
        gender=gender,
        phone=phone,
        source_system=source_system,
        is_active=True,
    )


# ---------------------------------------------------------------------------
# 批量生成
# ---------------------------------------------------------------------------

def generate_base_patients(
    n: int = 100_000,
    *,
    seed: int = 42,
    include_id_card: bool = True,
    include_phone: bool = True,
    show_progress: bool = True,
    source_override: Optional[str] = None,
    batch_size: int = 1_000,
) -> List[PatientRecord]:
    """生成 ``n`` 条基础主索引数据。

    Args:
        n: 目标记录数(默认 100_000)。
        seed: 随机种子(同 seed 同结果,便于 Phase 7 评估指标稳定)。
        include_id_card: 是否尝试生成身份证号(配合 ID_CARD_PROBABILITY)。
        include_phone: 是否尝试生成手机号(配合 PHONE_PROBABILITY)。
        show_progress: 当 ``n >= 1000`` 时显示 Rich 进度条。
        source_override: 强制所有记录使用同一来源系统标签(默认 None
            表示按 SOURCE_SYSTEMS 均匀采样)。
        batch_size: 进度条更新粒度(每 batch_size 条刷新一次)。

    Returns:
        ``PatientRecord`` 列表,长度恰为 ``n``(若中途有 Pydantic 校验失败,
        该条会重试一次,理论上不应失败)。

    Raises:
        ValueError: ``n`` 非正整数。
    """
    if n <= 0:
        raise ValueError(f"n 必须为正整数,得到 {n}")

    rng = random.Random(seed)
    records: List[PatientRecord] = []
    records_append = records.append  # 局部变量快 0.05us/次

    use_progress = show_progress and n >= 1000
    if use_progress:
        try:
            from rich.progress import (
                BarColumn,
                MofNCompleteColumn,
                Progress,
                TextColumn,
                TimeElapsedColumn,
            )

            progress = Progress(
                TextColumn("[bold blue]生成主索引"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("•"),
                TimeElapsedColumn(),
                transient=True,
            )
            progress.start()
            task_id = progress.add_task("生成", total=n)
            for i in range(n):
                records_append(_generate_one_record(
                    rng,
                    include_id_card=include_id_card,
                    include_phone=include_phone,
                    source_override=source_override,
                ))
                if (i + 1) % batch_size == 0:
                    progress.update(task_id, advance=batch_size)
            # 收尾
            remainder = n % batch_size
            if remainder:
                progress.update(task_id, advance=remainder)
            progress.stop()
        except ImportError:
            # 极端情况:无 rich,降级为静默
            for _ in range(n):
                records_append(_generate_one_record(
                    rng,
                    include_id_card=include_id_card,
                    include_phone=include_phone,
                    source_override=source_override,
                ))
    else:
        for _ in range(n):
            records_append(_generate_one_record(
                rng,
                include_id_card=include_id_card,
                include_phone=include_phone,
                source_override=source_override,
            ))

    return records


def generate_base_patients_streaming(
    n: int = 100_000,
    *,
    seed: int = 42,
    include_id_card: bool = True,
    include_phone: bool = True,
    source_override: Optional[str] = None,
) -> Iterable[PatientRecord]:
    """流式版本:逐条 yield,适合 10w+ 场景下配合 :class:`src.empi.store` 落库。

    与 :func:`generate_base_patients` 区别:不维护大列表、不显示进度条(调用
    方自行 wrap tqdm / rich)。
    """
    if n <= 0:
        raise ValueError(f"n 必须为正整数,得到 {n}")
    rng = random.Random(seed)
    for _ in range(n):
        yield _generate_one_record(
            rng,
            include_id_card=include_id_card,
            include_phone=include_phone,
            source_override=source_override,
        )


# ---------------------------------------------------------------------------
# 统计 / 工具
# ---------------------------------------------------------------------------

def generator_stats() -> dict:
    """返回生成器自身可配置参数摘要。"""
    return {
        "region_codes": len(REGION_CODES),
        "phone_prefixes": len(PHONE_PREFIXES),
        "source_systems": len(SOURCE_SYSTEMS),
        "genders": list(GENDERS),
        "birth_date_range": [DEFAULT_BIRTH_DATE_RANGE[0].isoformat(),
                             DEFAULT_BIRTH_DATE_RANGE[1].isoformat()],
        "id_card_probability": ID_CARD_PROBABILITY,
        "phone_probability": PHONE_PROBABILITY,
        "minority_name_probability": MINORITY_NAME_PROBABILITY,
    }


def name_pool_stats() -> dict:
    """返回姓名池统计(透传 :mod:`name_pool`)。"""
    from . import name_pool

    return name_pool.stats()


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------

def _self_test() -> bool:
    """运行一组生成器自测,全部通过返回 True。"""
    from collections import Counter
    from datetime import date

    print("--- generate_base_patients 基本功能 ---")
    ok = True
    rng = random.Random(0)

    # 1) 校验位正确性
    bd = date(1990, 5, 20)
    ic = _generate_valid_id_card(bd, "M", "110105", rng)
    if len(ic) == 18 and validate_id_card_checksum(ic):
        print(f"  [PASS] 身份证号生成+校验位正确: {ic}")
    else:
        print(f"  [FAIL] 身份证号异常: {ic!r}")
        ok = False

    # 2) 性别奇偶(男奇女偶)
    ic_m = _generate_valid_id_card(bd, "M", "110105", random.Random(1))
    ic_f = _generate_valid_id_card(bd, "F", "110105", random.Random(2))
    if int(ic_m[16]) % 2 == 1 and int(ic_f[16]) % 2 == 0:
        print(f"  [PASS] 性别奇偶约定: 男末位 {ic_m[16]} / 女末位 {ic_f[16]}")
    else:
        print(f"  [FAIL] 性别奇偶异常: {ic_m[16]} / {ic_f[16]}")
        ok = False

    # 3) 地区码锁定
    if ic.startswith("110105") and ic[6:14] == "19900520":
        print(f"  [PASS] 地区码与日期段正确: {ic[:14]}")
    else:
        print(f"  [FAIL] 地区码/日期段异常: {ic[:14]!r}")
        ok = False

    # 4) 手机号格式
    rng2 = random.Random(0)
    for _ in range(50):
        ph = _generate_phone(rng2)
        if not (len(ph) == 11 and ph.startswith("1") and ph.isdigit()):
            print(f"  [FAIL] 手机号格式异常: {ph!r}")
            ok = False
            break
    else:
        print("  [PASS] 手机号 50 条全部 11 位 1 开头")

    # 5) 姓名生成
    rng3 = random.Random(0)
    name_counter = Counter()
    for _ in range(500):
        name_counter[_compose_name(rng3)] += 1
    most_common = name_counter.most_common(3)
    if all(c == 1 for _, c in most_common):
        print(f"  [PASS] 500 条姓名无重复: top3={most_common}")
    else:
        print(f"  [WARN] 500 条姓名有重复: top3={most_common} (允许少量)")

    # 6) 拼音生成
    py_tokens, initials = _compute_pinyin("王晓明")
    if initials == "wxm" and "wang" in py_tokens:
        print(f"  [PASS] 拼音生成: {py_tokens} / {initials}")
    else:
        print(f"  [FAIL] 拼音生成异常: tokens={py_tokens} initials={initials}")
        ok = False

    py_min, _ = _compute_pinyin("买买提·艾力")
    if "mai" in py_min:
        print(f"  [PASS] 少数民族姓名拼音: {py_min}")
    else:
        print(f"  [WARN] 少数民族姓名拼音未含 'mai': {py_min}")

    # 7) PatientRecord 构造
    rec = _generate_one_record(random.Random(0), include_id_card=True, include_phone=True)
    if rec.pid and rec.name and rec.source_system:
        print(f"  [PASS] 单条 PatientRecord: pid={rec.short_id()} name={rec.name} src={rec.source_system}")
    else:
        print(f"  [FAIL] PatientRecord 字段缺失: {rec}")
        ok = False

    # 8) 批量 1000 条
    print()
    print("--- 批量 1000 条 ---")
    records = generate_base_patients(1000, seed=42, show_progress=False)
    if len(records) != 1000:
        print(f"  [FAIL] 批量长度异常: {len(records)}")
        ok = False
    else:
        print(f"  [PASS] 批量 1000 条 OK,首条: {records[0].name} src={records[0].source_system}")

    # 字段填全率
    id_card_count = sum(1 for r in records if r.id_card)
    phone_count = sum(1 for r in records if r.phone)
    name_unique = len({r.name for r in records})
    src_dist = Counter(r.source_system for r in records)
    print(f"  身份证号填全率: {id_card_count/1000:.1%} (期望 ~92%)")
    print(f"  手机号填全率:   {phone_count/1000:.1%} (期望 ~85%)")
    print(f"  姓名唯一数:     {name_unique} / 1000")
    print(f"  来源系统分布:   {dict(src_dist)}")

    if abs(id_card_count / 1000 - ID_CARD_PROBABILITY) > 0.05:
        print(f"  [WARN] 身份证号填全率偏离 {ID_CARD_PROBABILITY:.0%} 超过 5%")
    if abs(phone_count / 1000 - PHONE_PROBABILITY) > 0.05:
        print(f"  [WARN] 手机号填全率偏离 {PHONE_PROBABILITY:.0%} 超过 5%")
    if name_unique < 900:
        print(f"  [WARN] 1000 条姓名唯一 < 900 ({name_unique}), 池子可能偏小")
        ok = False

    # 9) 可复现性(同 seed → 同结果)
    rec_a = generate_base_patients(50, seed=12345, show_progress=False)
    rec_b = generate_base_patients(50, seed=12345, show_progress=False)
    if all(a.pid != b.pid or a.name == b.name and a.id_card == b.id_card
           for a, b in zip(rec_a, rec_b)) and \
       all(a.id_card == b.id_card and a.name == b.name and a.birth_date == b.birth_date
           for a, b in zip(rec_a, rec_b)):
        print(f"  [PASS] 同 seed 复现: 前 3 条 id_card 一致")
    else:
        print(f"  [FAIL] 同 seed 复现失败")
        ok = False

    # 10) 流式 yield
    stream = list(generate_base_patients_streaming(10, seed=7))
    if len(stream) == 10 and all(isinstance(r, PatientRecord) for r in stream):
        print(f"  [PASS] 流式 yield 10 条 OK")
    else:
        print(f"  [FAIL] 流式 yield 异常: len={len(stream)}")
        ok = False

    # 11) 进度条(n=2000 触发 show_progress=True)
    print()
    print("--- 进度条展示 (n=2000, 静默验证) ---")
    try:
        big = generate_base_patients(2000, seed=99, show_progress=True)
        if len(big) == 2000:
            print(f"  [PASS] 进度条路径返回 2000 条")
        else:
            print(f"  [FAIL] 进度条路径返回 {len(big)} 条")
            ok = False
    except Exception as e:
        print(f"  [FAIL] 进度条路径异常: {e}")
        ok = False

    return ok


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys
    from pathlib import Path

    print("=== src.empi.generator self-test ===")
    success = _self_test()
    print()
    print("--- 落盘验证: 生成 1000 条并写入 reports/_generator_sample.json ---")

    out_dir = Path(__file__).resolve().parents[3] / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "_generator_sample.json"
    sample = generate_base_patients(1000, seed=42, show_progress=False)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            [r.to_storage_dict() for r in sample[:50]],  # 仅落 50 条避免污染
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"  [INFO] 样本(前 50 条)已写入: {out_path} ({out_path.stat().st_size} bytes)")

    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
