"""前台场景化数据生成器.

模拟前台/自助机端真实业务场景的输入数据,供 ``evaluate`` 与 ``demo``
模块复用。每个 Scenario 描述:

    * type           'enroll' / 'card_read' / 'manual_input'
    * difficulty     'easy' / 'medium' / 'hard'
    * input_record   前台录入的 PatientRecord(脏数据/缺项/误差)
    * ground_truth   预期应匹配的 pid 集合(可能含变体档案)
    * expected_min_level  预期最低匹配等级(L1/L2/L3)
    * description    人话描述,便于审计与 demo 文案

设计原则:
    * **零 LLM** —— 全部确定性规则 + 随机种子控制, 便于回归测试。
    * **可复现** —— 同 seed 两次 run 输出顺序与内容完全一致。
    * **难度递增** —— easy 字段完整;medium 缺关键字段;hard 故意
      触发主索引边角化解路径(生僻字/同音/繁简/OCR/间隔符)。
    * **可追溯** —— 每个 scenario 携带 ground_truth pids 与 ground_truth
      names, 便于 ``evaluate`` 做精度/召回/误合并率统计。

不做:
    * 不构造真实患者姓名/身份证号 —— 全部从 :class:`EMPIStore` 已写入
      的档案里采样, ground_truth 即对应原始 pid。
    * 不模拟外部读卡器协议 —— 只生成『前台看到的输入数据』, 协议层
      留给后续 PR (T24 demo 子命令接入).
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.empi.schema import MatchLevel, PatientRecord
from src.empi.store import EMPIStore
from src.empi.generator_ocr import (
    OCR_CONFUSION_TABLE,
    count_ocr_confusables,
    has_ocr_confusable,
    make_ocr_confusion_name,
)
from src.empi.generator_traditional import convert_name_to_traditional, make_separator_variant
from src.pinyin.homophone import expand_homophones, get_char_pinyins
from src.pinyin.converter import name_to_pinyin
from src.normalize.name import normalize_name

__all__ = [
    "ScenarioType",
    "ScenarioDifficulty",
    "Scenario",
    "ScenarioStats",
    "DEFAULT_EASY_RATIO",
    "DEFAULT_MEDIUM_RATIO",
    "DEFAULT_HARD_RATIO",
    "DEFAULT_TYPE_DISTRIBUTION",
    "generate_easy_scenarios",
    "generate_medium_scenarios",
    "generate_hard_scenarios",
    "generate_scenarios",
    "scenario_generator_stats",
]


# ---------------------------------------------------------------------------
# 枚举 / 常量
# ---------------------------------------------------------------------------


class ScenarioType(str, Enum):
    """前台场景类型.

    * ENROLL         自助机建档(无 id_card / 全字段需前台手工录入)
    * CARD_READ      健康卡/身份证读卡器输入(id_card 已读取, 但姓名可能 OCR 误差)
    * MANUAL_INPUT   前台手工输入(姓名 + 关键字段, 经常有同音字/简繁/中点差异)
    """

    ENROLL = "enroll"
    CARD_READ = "card_read"
    MANUAL_INPUT = "manual_input"

    def __str__(self) -> str:  # noqa: D401
        return self.value


class ScenarioDifficulty(str, Enum):
    """场景难度(影响字段缺失率与『边角化』程度).

    * EASY    字段完整, 前台只需调用 L1 即可直接定位
    * MEDIUM  缺关键字段(id_card 或 出生日期缺失), 需 L2 强匹配兜底
    * HARD    故意触发生僻字/同音/繁简/OCR/间隔符误差, 需 L3 模糊匹配兜底
    """

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

    def __str__(self) -> str:  # noqa: D401
        return self.value


# 默认难度占比(易:中:难 = 5:3:2, 与真实前台流量大致相符)
DEFAULT_EASY_RATIO = 0.50
DEFAULT_MEDIUM_RATIO = 0.30
DEFAULT_HARD_RATIO = 0.20

# 默认 type 分布(自助机建档 30% / 读卡 50% / 手工 20%)
DEFAULT_TYPE_DISTRIBUTION: Dict[ScenarioType, float] = {
    ScenarioType.CARD_READ: 0.50,
    ScenarioType.ENROLL: 0.30,
    ScenarioType.MANUAL_INPUT: 0.20,
}


# ---------------------------------------------------------------------------
# Scenario 数据类
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    """单个前台场景.

    字段:
        scenario_id         场景唯一 ID(便于 audit / 报告里引用)
        scenario_type       'enroll' / 'card_read' / 'manual_input'
        difficulty          'easy' / 'medium' / 'hard'
        input_record        前台录入的 PatientRecord(可能是缺项/误差数据)
        ground_truth_pids   预期应命中的 pid 集合(含原档案 + 变体档案)
        ground_truth_names  对应原姓名集合(便于脱敏展示)
        expected_min_level  预期最低匹配等级(L1/L2/L3); 低于此等级算召回失败
        description         一句话描述(中文, 供 demo / audit)
        source_pid          ground_truth 主档案 pid(便于追溯)
    """

    scenario_id: str
    scenario_type: ScenarioType
    difficulty: ScenarioDifficulty
    input_record: PatientRecord
    ground_truth_pids: Set[str]
    ground_truth_names: List[str]
    expected_min_level: MatchLevel
    description: str
    source_pid: str

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict(供 JSON 报告 / Markdown 输出)."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_type": str(self.scenario_type),
            "difficulty": str(self.difficulty),
            "input_record": self.input_record.to_storage_dict(),
            "ground_truth_pids": sorted(self.ground_truth_pids),
            "ground_truth_names": self.ground_truth_names,
            "expected_min_level": str(self.expected_min_level),
            "description": self.description,
            "source_pid": self.source_pid,
        }

    def short_input_summary(self, max_name_len: int = 4) -> str:
        """脱敏摘要(供 Rich 表格/审计).

        姓名截断到姓 + ***; pid 仅末 4 位; 不含完整 id_card / phone.
        """
        name = self.input_record.name or ""
        if len(name) <= 1:
            masked_name = name + "***"
        else:
            masked_name = name[0] + "***"

        pid = self.input_record.pid or ""
        short_pid = pid[-4:] if len(pid) >= 4 else pid

        return (
            f"name='{masked_name}' "
            f"pid=...{short_pid} "
            f"type={self.scenario_type.value} "
            f"diff={self.difficulty.value} "
            f"expect≥{self.expected_min_level.value}"
        )


@dataclass
class ScenarioStats:
    """生成结果统计."""

    total: int = 0
    by_type: Dict[str, int] = field(default_factory=dict)
    by_difficulty: Dict[str, int] = field(default_factory=dict)
    by_expected_level: Dict[str, int] = field(default_factory=dict)
    source_pids_used: int = 0
    pids_with_variants: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "by_type": dict(self.by_type),
            "by_difficulty": dict(self.by_difficulty),
            "by_expected_level": dict(self.by_expected_level),
            "source_pids_used": self.source_pids_used,
            "pids_with_variants": self.pids_with_variants,
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _new_scenario_id() -> str:
    return f"scn_{uuid.uuid4().hex[:12]}"


def _short_name(name: str) -> str:
    """脱敏姓名: 姓 + *** (PatientRecord 没有 short_name, 工具函数替代)."""
    if not name:
        return "***"
    if len(name) <= 1:
        return name + "***"
    return name[0] + "***"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _has_id_card(record: PatientRecord) -> bool:
    """记录是否带『可用的』身份证号(18 位 + 校验位 + 大小写归一)."""
    if record.id_card is None:
        return False
    s = record.id_card.strip()
    return len(s) == 18


def _pick_random_type(
    rng: random.Random,
    type_distribution: Optional[Dict[ScenarioType, float]] = None,
) -> ScenarioType:
    dist = type_distribution or DEFAULT_TYPE_DISTRIBUTION
    types = list(dist.keys())
    weights = [max(0.0, dist[t]) for t in types]
    total = sum(weights)
    if total <= 0:
        return ScenarioType.CARD_READ
    weights = [w / total for w in weights]
    return rng.choices(types, weights=weights, k=1)[0]


def _resolve_ground_truth_pids(
    store: EMPIStore,
    original_pid: str,
) -> Tuple[Set[str], List[str]]:
    """解析 ground_truth: 主档案 pid + 通过 linked_pid 关联的变体档案.

    返回 (pids, names). 仅包含 active 档案.
    """
    pids: Set[str] = set()
    names: List[str] = []

    main = store.get_by_pid(original_pid)
    if main is not None and main.is_active:
        pids.add(main.pid)
        names.append(main.name)

    # 通过 linked_pid 反向查变体
    try:
        for variant in store.list_all(only_active=True, limit=10_000_000):
            if (
                variant.linked_pid == original_pid
                and variant.pid != original_pid
                and variant.is_active
            ):
                pids.add(variant.pid)
                names.append(variant.name)
    except Exception:
        # list_all 不可用 / 出错时, 至少保留主档案
        pass

    return pids, names


def _build_input_record(
    *,
    pid: str,
    id_card: Optional[str],
    name: str,
    birth_date: Optional[date],
    gender: Optional[str],
    phone: Optional[str],
    source_system: str,
    linked_pid: Optional[str],
    name_pinyin: Optional[Sequence[str]] = None,
    name_initials: Optional[str] = None,
) -> PatientRecord:
    """构造 PatientRecord(允许 id_card / phone 为 None, 便于 medium 难度).

    Pydantic schema 校验不允许 18 位以下 id_card, 这里对 medium 难度故意
    用 model_construct 跳过字段校验,模拟『前台录入的脏数据』(同 level1/2/3 测试).
    """
    # 计算拼音(若调用方未指定)
    if name_pinyin is None or name_initials is None:
        py_full, py_init, _cands = name_to_pinyin(name, heteronym=False)
        if name_pinyin is None:
            # base 形式(无声调), 与 schema 中 name_pinyin 约定一致
            cands = _cands[0] if _cands else py_full
            name_pinyin = cands.split() if cands else []
        if name_initials is None:
            name_initials = py_init

    name_pinyin_list = list(name_pinyin)

    # 字段完整性差异:
    # - id_card: 可能为 None / 短号 / 含 X 大小写(走 model_construct)
    # - birth_date: 可能为 None
    # - phone: 可能为 None
    needs_construct = False
    if id_card is not None and id_card != "":
        cleaned = id_card.strip()
        if len(cleaned) != 18:
            needs_construct = True
        # 校验位错 / 含空格也走 model_construct
        elif (
            cleaned != cleaned.upper()
            and cleaned[-1] in "xX"
            and not cleaned.isupper()
        ):
            needs_construct = True

    if needs_construct:
        # 跳过严格校验,模拟前台脏数据
        return PatientRecord.model_construct(
            pid=pid,
            id_card=id_card,
            name=name,
            name_pinyin=name_pinyin_list,
            name_initials=name_initials,
            birth_date=birth_date,
            gender=gender if gender is not None else "",
            phone=phone,
            source_system=source_system,
            created_at=_utc_now(),
            is_active=True,
            linked_pid=linked_pid,
        )

    return PatientRecord(
        pid=pid,
        id_card=id_card,
        name=name,
        name_pinyin=name_pinyin_list,
        name_initials=name_initials,
        birth_date=birth_date,
        gender=gender if gender is not None else "",
        phone=phone,
        source_system=source_system,
        created_at=_utc_now(),
        is_active=True,
        linked_pid=linked_pid,
    )


# ---------------------------------------------------------------------------
# Easy 场景(全字段完整, L1 即可定位)
# ---------------------------------------------------------------------------


def generate_easy_scenarios(
    store: EMPIStore,
    n: int = 6,
    *,
    seed: int = 1001,
) -> List[Scenario]:
    """生成 easy 场景: 直接复制主索引档案作为输入.

    特征:
        * 输入与主索引档案字段完全一致
        * id_card 完整、姓名无差异
        * expected_min_level = L1_EXACT
        * 场景类型 CARD_READ(读卡器正常, 字段完整)
    """
    rng = random.Random(seed)
    scenarios: List[Scenario] = []

    # 选 id_card 非空 + is_active + 非注入器来源 的档案, 优先有身份证号
    candidates = [
        r
        for r in store.list_all(only_active=True, limit=10_000_000)
        if _has_id_card(r)
        and r.source_system not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
        and r.birth_date is not None
    ]
    if not candidates:
        candidates = [
            r
            for r in store.list_all(only_active=True, limit=10_000_000)
            if _has_id_card(r)
        ]

    if not candidates:
        return scenarios

    picks = rng.sample(candidates, min(n, len(candidates)))

    for src in picks:
        gt_pids, gt_names = _resolve_ground_truth_pids(store, src.pid)
        # 输入 = 原档案(直接复制, 不做修改)
        input_record = _build_input_record(
            pid=f"inp_{_new_scenario_id()}",
            id_card=src.id_card,
            name=src.name,
            birth_date=src.birth_date,
            gender=src.gender,
            phone=src.phone,
            source_system="frontdesk_easy",
            linked_pid=None,
            name_pinyin=src.name_pinyin,
            name_initials=src.name_initials,
        )
        scenarios.append(
            Scenario(
                scenario_id=_new_scenario_id(),
                scenario_type=ScenarioType.CARD_READ,
                difficulty=ScenarioDifficulty.EASY,
                input_record=input_record,
                ground_truth_pids=gt_pids,
                ground_truth_names=gt_names,
                expected_min_level=MatchLevel.L1_EXACT,
                description=f"读卡器正常输入, 与主索引 {_short_name(src.name)} 完全一致",
                source_pid=src.pid,
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# Medium 场景(缺关键字段, 走 L2 强匹配)
# ---------------------------------------------------------------------------


def generate_medium_scenarios(
    store: EMPIStore,
    n: int = 4,
    *,
    seed: int = 2002,
) -> List[Scenario]:
    """生成 medium 场景: 缺 id_card 或 缺出生日期, 需 L2 强匹配兜底.

    三种 sub-pattern(轮转):
        * m1: 缺失 id_card, 走 拼音+生日+性别 三项强匹配
        * m2: 缺失 出生日期, 走 拼音+性别 两项强匹配(降权)
        * m3: 性别缺失, 走 拼音+生日 两项强匹配
    """
    rng = random.Random(seed)
    scenarios: List[Scenario] = []

    candidates = [
        r
        for r in store.list_all(only_active=True, limit=10_000_000)
        if r.source_system not in (
            "variant_injector",
            "trad_injector",
            "sep_injector",
            "ocr_injector",
        )
    ]
    if not candidates:
        return scenarios

    picks = rng.sample(candidates, min(n, len(candidates)))

    for idx, src in enumerate(picks):
        # 轮转三种 sub-pattern
        pattern = idx % 3

        # 基础字段全部保留
        input_id_card = src.id_card
        input_birth = src.birth_date
        input_gender = src.gender

        desc_suffix = ""
        if pattern == 0:
            # 缺 id_card (前台手工输入, 无读卡器)
            input_id_card = None
            input_phone = src.phone
            scenario_type = ScenarioType.MANUAL_INPUT
            expected_min_level = MatchLevel.L2_STRONG
            desc_suffix = "手工输入, 身份证号缺失, 走 L2 拼音+生日+性别"
        elif pattern == 1:
            # 缺 出生日期 (港澳/外籍患者)
            input_birth = None
            input_phone = src.phone
            scenario_type = ScenarioType.MANUAL_INPUT
            expected_min_level = MatchLevel.L2_STRONG
            desc_suffix = "出生日期缺失, 走 L2 拼音+性别"
        else:
            # 性别缺失 (前台误选/默认 'U')
            input_gender = "U"
            input_phone = src.phone
            scenario_type = ScenarioType.CARD_READ
            expected_min_level = MatchLevel.L2_STRONG
            desc_suffix = "性别缺失(默认 U), 走 L2 拼音+生日"

        input_record = _build_input_record(
            pid=f"inp_{_new_scenario_id()}",
            id_card=input_id_card,
            name=src.name,
            birth_date=input_birth,
            gender=input_gender,
            phone=input_phone,
            source_system="frontdesk_medium",
            linked_pid=None,
            name_pinyin=src.name_pinyin,
            name_initials=src.name_initials,
        )

        gt_pids, gt_names = _resolve_ground_truth_pids(store, src.pid)

        scenarios.append(
            Scenario(
                scenario_id=_new_scenario_id(),
                scenario_type=scenario_type,
                difficulty=ScenarioDifficulty.MEDIUM,
                input_record=input_record,
                ground_truth_pids=gt_pids,
                ground_truth_names=gt_names,
                expected_min_level=expected_min_level,
                description=f"原档案 {_short_name(src.name)}, {desc_suffix}",
                source_pid=src.pid,
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# Hard 场景(故意触发边角化, 走 L3 模糊匹配)
# ---------------------------------------------------------------------------


# Hard 场景模式: (模式名, 函数签名) - 函数输入原名, 输出变体名(可能为 None 表示无候选)
def _hard_pattern_ocr(name: str, rng: random.Random) -> Optional[str]:
    """OCR 误差: 把姓名中 1-2 个含 OCR 误差表字的位置替换."""
    if not has_ocr_confusable(name):
        return None
    new_name = make_ocr_confusion_name(name, rng, num_replacements=1)
    if new_name is None or new_name == name:
        return None
    return new_name


def _hard_pattern_homophone(name: str, rng: random.Random) -> Optional[str]:
    """同音字替换: 把姓名中第 1 个可同音替换的字替换."""
    chars = list(name)
    if not chars:
        return None
    pos = rng.randrange(len(chars))
    ch = chars[pos]
    pinyins = get_char_pinyins(ch)
    if not pinyins:
        return None
    py = pinyins[0]
    homos = expand_homophones(py, exclude_self=True)
    if not homos:
        return None
    # 优先 BMP 常用字, 避免扩展区罕用字污染 demo
    common = [h for h in homos if 0x4E00 <= ord(h) <= 0x9FFF]
    pool = common if common else homos
    new_char = rng.choice(pool)
    if new_char == ch:
        return None
    chars[pos] = new_char
    return "".join(chars)


def _hard_pattern_traditional(name: str, rng: random.Random) -> Optional[str]:
    """繁简替换: 简体 → 繁体(若转换后与原名不同)."""
    trad = convert_name_to_traditional(name)
    if trad is None or trad == name:
        return None
    return trad


def _hard_pattern_separator(name: str, rng: random.Random) -> Optional[str]:
    """间隔符替换: strip 间隔符 + 重新插入中点(模拟少数民族姓名录入差异)."""
    stripped = make_separator_variant(name, rng, mode="strip")
    if stripped is None or stripped == name:
        return None
    # 模拟录入时把半角空格又改回中点
    if " " in stripped:
        # 第一个空格替换为中点
        pos = stripped.index(" ")
        return stripped[:pos] + "·" + stripped[pos + 1:]
    return stripped


_HARD_PATTERNS = [
    ("ocr", _hard_pattern_ocr),
    ("homophone", _hard_pattern_homophone),
    ("traditional", _hard_pattern_traditional),
    ("separator", _hard_pattern_separator),
]


def generate_hard_scenarios(
    store: EMPIStore,
    n: int = 4,
    *,
    seed: int = 3003,
    max_attempts_multiplier: int = 8,
) -> List[Scenario]:
    """生成 hard 场景: 故意触发主索引边角化解路径.

    策略:
        * 从主索引采样(优先选姓名含 OCR 表字 / 可同音替换 / 可繁简转换的)
        * 遍历 4 种 hard pattern(OCR/同音/繁简/间隔符), 任一成功即可
        * 若 4 种都不成功, 跳过(避免生成『与原档案完全一致』的伪 hard 场景)

    期望:
        * expected_min_level = L3_FUZZY(L1/L2 都命中不到)
        * ground_truth 必须包含原档案(否则评估无意义)
    """
    rng = random.Random(seed)
    scenarios: List[Scenario] = []

    candidates = [
        r
        for r in store.list_all(only_active=True, limit=10_000_000)
        if r.source_system not in (
            "variant_injector",
            "trad_injector",
            "sep_injector",
            "ocr_injector",
        )
    ]
    if not candidates:
        return scenarios

    # 候选按『可触发 hard 模式的概率』降序: OCR > 同音 > 繁简 > 间隔符
    def _hard_priority(r: PatientRecord) -> int:
        score = 0
        if has_ocr_confusable(r.name):
            score += 4
        if any(get_char_pinyins(ch) for ch in r.name):
            score += 2
        if convert_name_to_traditional(r.name) and convert_name_to_traditional(r.name) != r.name:
            score += 1
        return score

    candidates.sort(key=_hard_priority, reverse=True)

    # 采样策略: 先按比例挑前 N 个优先级高的, 不足时再随机补
    target_pick = min(n * max_attempts_multiplier, len(candidates))
    top_pool = candidates[: target_pick]
    rng.shuffle(top_pool)

    for src in top_pool:
        if len(scenarios) >= n:
            break

        # 依次尝试 4 种 hard 模式
        successful_pattern = None
        successful_new_name = None
        for pat_name, pat_fn in _HARD_PATTERNS:
            try:
                candidate_name = pat_fn(src.name, rng)
            except Exception:
                candidate_name = None
            if candidate_name and candidate_name != src.name and candidate_name != normalize_name(src.name):
                successful_pattern = pat_name
                successful_new_name = candidate_name
                break

        if successful_pattern is None or successful_new_name is None:
            continue

        # 构造 input_record: 保留 id_card / 生日 / 性别(便于前置 L1/L2 失败
        # 后明确『L3 是唯一兜底路径』, 否则 hard 场景可能命中 L2, 评估失真)
        input_record = _build_input_record(
            pid=f"inp_{_new_scenario_id()}",
            id_card=src.id_card,
            name=successful_new_name,
            birth_date=src.birth_date,
            gender=src.gender,
            phone=src.phone,
            source_system="frontdesk_hard",
            linked_pid=None,
            # 不指定 name_pinyin / name_initials, 让构造器重算
        )

        gt_pids, gt_names = _resolve_ground_truth_pids(store, src.pid)

        scenarios.append(
            Scenario(
                scenario_id=_new_scenario_id(),
                scenario_type=ScenarioType.CARD_READ,
                difficulty=ScenarioDifficulty.HARD,
                input_record=input_record,
                ground_truth_pids=gt_pids,
                ground_truth_names=gt_names,
                expected_min_level=MatchLevel.L3_FUZZY,
                description=(
                    f"原档案 {_short_name(src.name)}, {successful_pattern} 模式触发, "
                    f"输入姓名='{successful_new_name}', 走 L3 模糊兜底"
                ),
                source_pid=src.pid,
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# 一体化入口
# ---------------------------------------------------------------------------


def generate_scenarios(
    store: EMPIStore,
    n: int = 14,
    *,
    seed: int = 42,
    easy_ratio: float = DEFAULT_EASY_RATIO,
    medium_ratio: float = DEFAULT_MEDIUM_RATIO,
    hard_ratio: float = DEFAULT_HARD_RATIO,
    type_distribution: Optional[Dict[ScenarioType, float]] = None,
) -> Tuple[List[Scenario], ScenarioStats]:
    """一体化入口: 按比例生成 easy/medium/hard 场景并打乱顺序.

    参数:
        n          场景总数(默认 14: 7 easy + 4 medium + 3 hard)
        seed       总随机种子, 子 seed 自动派生(easy=seed*10+1, ...)
        *_ratio    三种难度占比(和应为 1.0)

    返回:
        (scenarios, stats)
    """
    # 比例边界
    total_ratio = easy_ratio + medium_ratio + hard_ratio
    if total_ratio <= 0:
        raise ValueError(f"ratios sum must be > 0, got {total_ratio}")
    if n < 1:
        return [], ScenarioStats()
    easy_ratio, medium_ratio, hard_ratio = (
        easy_ratio / total_ratio,
        medium_ratio / total_ratio,
        hard_ratio / total_ratio,
    )

    n_easy = max(0, round(n * easy_ratio))
    n_medium = max(0, round(n * medium_ratio))
    n_hard = max(0, n - n_easy - n_medium)

    easy_seeds = [seed * 10 + 1 + i for i in range(n_easy)]
    medium_seeds = [seed * 10 + 2 + i for i in range(n_medium)]
    hard_seeds = [seed * 10 + 3 + i for i in range(n_hard)]

    # 用子 seed 调用各难度生成器(支持批量)
    # 单次调用取 1 个 seed, 通过 RNG 内部做多次抽样
    scenarios: List[Scenario] = []

    if n_easy > 0:
        # 一次性生成 n_easy 条, 子 seed 只用首个
        scenarios.extend(generate_easy_scenarios(store, n=n_easy, seed=easy_seeds[0]))

    if n_medium > 0:
        scenarios.extend(generate_medium_scenarios(store, n=n_medium, seed=medium_seeds[0]))

    if n_hard > 0:
        scenarios.extend(generate_hard_scenarios(store, n=n_hard, seed=hard_seeds[0]))

    # 打乱顺序(用独立 RNG, 不污染 difficulty 内部抽样)
    shuffle_rng = random.Random(seed + 999)
    shuffle_rng.shuffle(scenarios)

    # 统计
    stats = ScenarioStats(total=len(scenarios))
    for sc in scenarios:
        stats.by_type[str(sc.scenario_type)] = stats.by_type.get(str(sc.scenario_type), 0) + 1
        stats.by_difficulty[str(sc.difficulty)] = stats.by_difficulty.get(str(sc.difficulty), 0) + 1
        stats.by_expected_level[str(sc.expected_min_level)] = (
            stats.by_expected_level.get(str(sc.expected_min_level), 0) + 1
        )
    stats.source_pids_used = len({sc.source_pid for sc in scenarios})
    stats.pids_with_variants = sum(
        1 for sc in scenarios if len(sc.ground_truth_pids) > 1
    )

    return scenarios, stats


def scenario_generator_stats() -> Dict[str, Any]:
    """生成器配置摘要(供 audit / Markdown 输出)."""
    return {
        "easy_ratio": DEFAULT_EASY_RATIO,
        "medium_ratio": DEFAULT_MEDIUM_RATIO,
        "hard_ratio": DEFAULT_HARD_RATIO,
        "type_distribution": {str(t): w for t, w in DEFAULT_TYPE_DISTRIBUTION.items()},
        "hard_patterns": [name for name, _ in _HARD_PATTERNS],
        "ocr_table_size": len(OCR_CONFUSION_TABLE),
    }


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------


def _self_test() -> None:  # noqa: C901  (测试函数较长, 不拆分)
    """本地自测: 不依赖 pytest, 跑过即视为通过."""
    from src.empi.generator import generate_base_patients
    from src.empi.generator_variants import inject_variants
    from src.empi.generator_traditional import inject_traditional_and_separator
    from src.empi.generator_ocr import inject_ocr_variants

    print("[scenario.generator] 启动自测...")

    # 1) 构造主索引: 1000 条 base + 4 个变体注入器
    base_records = generate_base_patients(n=1000, seed=2025, show_progress=False)
    var1 = inject_variants(base_records, seed=3030)
    var2 = inject_traditional_and_separator(base_records, seed=4040)
    var3_list = inject_ocr_variants(base_records, seed=5050)
    all_records = base_records + var1[0] + var2[0] + var3_list

    store = EMPIStore()
    store.insert_many(all_records)
    print(
        f"[scenario.generator] 主索引: total={store.count()} "
        f"base={len(base_records)} var1={len(var1[0])} "
        f"var2={len(var2[0])} var3={len(var3_list)}"
    )

    # 2) 工具函数自测
    assert ScenarioType.CARD_READ.value == "card_read"
    assert ScenarioType.MANUAL_INPUT.value == "manual_input"
    assert ScenarioDifficulty.EASY.value == "easy"
    print("[scenario.generator] [1] 枚举值 OK")

    # 3) Scenario dataclass: to_dict / short_input_summary
    sc_dummy = Scenario(
        scenario_id="scn_test",
        scenario_type=ScenarioType.CARD_READ,
        difficulty=ScenarioDifficulty.EASY,
        input_record=_build_input_record(
            pid="inp_test",
            id_card="110105199001011232",
            name="陈大文",
            birth_date=date(1990, 1, 1),
            gender="M",
            phone=None,
            source_system="frontdesk_test",
            linked_pid=None,
        ),
        ground_truth_pids={"pid_a", "pid_b"},
        ground_truth_names=["陈大文", "陳大文"],
        expected_min_level=MatchLevel.L1_EXACT,
        description="test",
        source_pid="pid_a",
    )
    d = sc_dummy.to_dict()
    assert d["scenario_type"] == "card_read"
    assert d["expected_min_level"] == "L1"
    assert "pid_b" in d["ground_truth_pids"]
    summary = sc_dummy.short_input_summary()
    assert "陈**" in summary
    assert "scn_test" not in summary  # 不含完整 id
    print("[scenario.generator] [2] Scenario dataclass OK")

    # 4) Easy 场景
    easy = generate_easy_scenarios(store, n=4, seed=11)
    assert len(easy) >= 1, "easy 场景应至少生成 1 条"
    assert all(s.difficulty == ScenarioDifficulty.EASY for s in easy)
    assert all(s.expected_min_level == MatchLevel.L1_EXACT for s in easy)
    assert all(s.input_record.id_card for s in easy)
    # ground_truth 必含源 pid
    for s in easy:
        assert s.source_pid in s.ground_truth_pids, (
            f"easy ground_truth 应含 source_pid: {s.short_input_summary()}"
        )
    print(f"[scenario.generator] [3] easy 场景: {len(easy)} 条, 全 L1")

    # 5) Medium 场景
    medium = generate_medium_scenarios(store, n=4, seed=22)
    assert len(medium) >= 1, "medium 场景应至少生成 1 条"
    assert all(s.difficulty == ScenarioDifficulty.MEDIUM for s in medium)
    assert all(s.expected_min_level == MatchLevel.L2_STRONG for s in medium)
    # 至少有部分场景确实缺字段
    missing_id = sum(1 for s in medium if s.input_record.id_card is None)
    missing_birth = sum(1 for s in medium if s.input_record.birth_date is None)
    missing_gender = sum(1 for s in medium if s.input_record.gender in ("", "U"))
    print(
        f"[scenario.generator] [4] medium 场景: {len(medium)} 条, "
        f"缺id={missing_id} 缺生日={missing_birth} 缺性别={missing_gender}"
    )
    assert (missing_id + missing_birth + missing_gender) >= 1

    # 6) Hard 场景
    hard = generate_hard_scenarios(store, n=3, seed=33)
    assert len(hard) >= 1, "hard 场景应至少生成 1 条"
    assert all(s.difficulty == ScenarioDifficulty.HARD for s in hard)
    assert all(s.expected_min_level == MatchLevel.L3_FUZZY for s in hard)
    # hard 场景的输入姓名必须与源姓名不同
    src_names = {s.source_pid: s.ground_truth_names[0] for s in hard}
    for s in hard:
        src_name = src_names[s.source_pid]
        assert s.input_record.name != src_name, (
            f"hard 场景输入名应与源名不同: {s.input_record.name} vs {src_name}"
        )
        assert s.input_record.name != normalize_name(src_name), (
            f"hard 场景归一化后也应不同: {s.input_record.name}"
        )
    print(f"[scenario.generator] [5] hard 场景: {len(hard)} 条, 输入与源名全部不同")

    # 7) 一体化入口: generate_scenarios
    all_scenarios, stats = generate_scenarios(store, n=14, seed=42)
    assert len(all_scenarios) == 14, f"应有 14 条场景, 实际 {len(all_scenarios)}"
    # 三种难度都有
    diff_set = {str(s.difficulty) for s in all_scenarios}
    assert diff_set == {"easy", "medium", "hard"}, f"难度应覆盖三种: {diff_set}"
    # 统计数字一致
    assert stats.total == len(all_scenarios)
    assert sum(stats.by_type.values()) == len(all_scenarios)
    assert sum(stats.by_difficulty.values()) == len(all_scenarios)
    # 顺序被打乱(连续两个场景的 source_pid 应该大多数情况下不同)
    consecutive_same = sum(
        1
        for i in range(len(all_scenarios) - 1)
        if all_scenarios[i].source_pid == all_scenarios[i + 1].source_pid
    )
    print(
        f"[scenario.generator] [6] generate_scenarios: total={stats.total}, "
        f"by_difficulty={stats.by_difficulty}, "
        f"by_type={stats.by_type}, "
        f"by_level={stats.by_expected_level}, "
        f"连续同源={consecutive_same}"
    )

    # 8) 配置摘要
    cfg = scenario_generator_stats()
    assert cfg["easy_ratio"] + cfg["medium_ratio"] + cfg["hard_ratio"] == 1.0
    assert "ocr" in cfg["hard_patterns"]
    assert cfg["ocr_table_size"] >= 100
    print(f"[scenario.generator] [7] 配置摘要: {cfg}")

    # 9) 边界: 比例和为 0
    try:
        generate_scenarios(store, n=10, seed=1, easy_ratio=0, medium_ratio=0, hard_ratio=0)
        raise AssertionError("比例和为 0 应抛 ValueError")
    except ValueError:
        pass
    print("[scenario.generator] [8] 边界比例=0 抛 ValueError OK")

    # 10) 边界: n=0
    empty, empty_stats = generate_scenarios(store, n=0, seed=1)
    assert empty == []
    assert empty_stats.total == 0
    print("[scenario.generator] [9] 边界 n=0 返回空 OK")

    # 11) 复现性: 同 seed 两次
    s1, _ = generate_scenarios(store, n=14, seed=42)
    s2, _ = generate_scenarios(store, n=14, seed=42)
    assert len(s1) == len(s2) == 14
    for a, b in zip(s1, s2):
        assert a.input_record.name == b.input_record.name
        assert a.input_record.id_card == b.input_record.id_card
        assert a.source_pid == b.source_pid
        assert a.scenario_type == b.scenario_type
    print("[scenario.generator] [10] 同 seed 两次结果完全一致 OK")

    print("[scenario.generator] 自测全部通过 ✅")


if __name__ == "__main__":
    _self_test()
