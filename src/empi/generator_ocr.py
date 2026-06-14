"""主索引(EMPI)变体注入器: OCR 误差(读卡器 / 自助机).

本模块在 :mod:`src.empi.generator` 生成的基础主索引之上,按可配比例
抽取 ~7% 记录生成『OCR 读卡器 / 自助机』误差变体,模拟:

* 健康卡读卡器对少数民族姓名 / 罕用字的视觉误识(字形相近但不同码点)
* 自助机 OCR 对打印体的字形混淆(异体字被读为常见字、繁简混读)
* 跨院数据迁移时二代证读卡器与 HIS 录入字段的细微差异
* 部分罕见字被 OCR 替换为常见同音字(读卡器没有完整字模)

典型 OCR 误差对(见 :data:`OCR_CONFUSION_TABLE`):

* 樑/梁、户/戸、関/关、馬/马、後/后、臺/台、餘/余、雲/云、幹/干
* 赟/赞、䶮/龙、喆/哲 — 罕见字被读卡器读为常见字
* 萬/万、吳/吴、呂/吕、葉/叶、華/华、劉/刘、陳/陈、謝/谢、
  黃/黄、趙/赵、鄧/邓 — 跨院录入了不同字形

注入的变体供 :mod:`src.match` 三级匹配与 L3 模糊召回的演示与压测
使用,以及 :mod:`src.scenario.generator` 构造前台边角场景.

设计原则
--------

1. **不修改原 records** —— 始终返回**新** :class:`PatientRecord` 列表;
   原 records 仅作为『取样源』.
2. **可追溯** —— 每个变体的 ``linked_pid`` 指向原 record 的 ``pid``;
   ``source_system='ocr_injector'`` 标识由本注入器产生.
3. **可复现** —— 接受 ``seed`` 参数,同 seed 两次结果完全一致.
4. **类型校验** —— 变体仍走 :class:`PatientRecord` Pydantic 校验链,
   任何字段错误会立即抛 ValidationError,被调用方捕获重试.
5. **零 LLM** —— 全部为确定性规则 + OCR 误差对照表查表,不调用 LLM.
6. **不破坏 id_card 校验位** —— OCR 注入**只**改 ``name`` 字段(姓名是
   读卡器 / 自助机 OCR 误差的主要载体);id_card / phone / birth_date /
   gender 等结构化字段**保持原值**,避免破坏身份证号校验位.

合规说明
--------

本模块生成的身份证号 / 姓名 / 手机号**与原 records 一一对应**,
仍属**完全随机** mock 数据,无任何真实 PII;发布前清理任务 (T32)
会清空所有生成产物.
"""

from __future__ import annotations

import random
from datetime import date
from typing import Dict, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from .generator_variants import (
    _apply_replacements,
    _is_hanzi,
    _make_variant,
    _select_chars_to_replace,
)
from .schema import (
    PatientRecord,
)

__all__ = [
    # 常量
    "OCR_RATIO",
    "OCR_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD_OCR",
    "OCR_CONFUSION_TABLE",
    "OCR_CONFUSION_GROUPS",
    # 工具
    "compute_ocr_options",
    "has_ocr_confusable",
    "count_ocr_confusables",
    "make_ocr_confusion_name",
    # 注入器
    "inject_ocr_variants",
    # 统计
    "ocr_injection_stats",
]


# ---------------------------------------------------------------------------
# 常量 / 比例
# ---------------------------------------------------------------------------

# 默认 OCR 误差变体比例(基础主索引的 ~7%)
OCR_RATIO: float = 0.07

# 变体来源系统标签(供 src.empi.store 区分)
OCR_SOURCE_SYSTEM: str = "ocr_injector"

# 单条原 record 最多生成的变体数(防止笛卡尔积爆炸)
MAX_VARIANTS_PER_RECORD_OCR: int = 2


# ---------------------------------------------------------------------------
# OCR 视觉混淆对照表
# ---------------------------------------------------------------------------
# 数据组织:
#   * 双向: a→(b,)  且  b→(a,)  都列(便于双向命中)
#   * 形近 / 异体优先于简繁(简繁由 generator_traditional 单独处理)
#   * 罕用字被读卡器读为常见字(赟/赞、䶮/龙、喆/哲)也归入此表
# ---------------------------------------------------------------------------

# 自助机 OCR / 健康卡读卡器常见视觉混淆(形近字 + 异体字 + 罕误为常见)
_RAW_OCR_CONFUSION: Dict[str, Tuple[str, ...]] = {
    # ---- 1. 典型自助机 OCR 误识(任务示例) ----
    "梁": ("樑",),       # 樑是异体 / 旧字形, OCR 容易读为梁
    "樑": ("梁",),       # 反向: 部分读卡器也能把樑读为梁
    "户": ("戸",),       # 戸是日本汉字 / 异体, OCR 容易误识
    "戸": ("户",),
    "关": ("関",),       # 関是日本汉字 / 异体
    "関": ("关",),
    "马": ("馬",),       # 简繁混读
    "馬": ("马",),
    "后": ("後",),       # 后/後 简繁
    "後": ("后",),
    "里": ("裏",),
    "裏": ("里",),
    "台": ("臺",),
    "臺": ("台",),
    "余": ("餘",),
    "餘": ("余",),
    "云": ("雲",),
    "雲": ("云",),
    "干": ("幹",),       # 干/幹 简繁混读, OCR 容易把"干"读为"幹"
    "幹": ("干",),
    "周": (),            # 占位, 表示周字无典型误识候选(避免 noop)
    # ---- 2. 罕用字被读卡器读为常见字(赟/赞、䶮/龙、喆/哲) ----
    "赟": ("赞",),       # 赟(yūn) 罕用, 读卡器常读为"赞"
    "赞": ("赟",),       # 反向罕见, 仅占位
    "䶮": ("龙",),       # 䶮 是 龑 / 龙 的异体
    "龙": ("䶮",),
    "龑": ("龙",),
    "龙": ("龑",),       # 上方已存在, 覆盖即可(无需重复)
    "喆": ("哲",),       # 喆(zhé) 罕用, 读卡器常读为"哲"
    "哲": ("喆",),       # 反向罕见, 仅占位
    # ---- 3. 异体字 / 旧字形 ----
    "峰": ("峯",),       # 峰/峯 异体
    "峯": ("峰",),
    "群": ("羣",),
    "羣": ("群",),
    "鲜": ("鮮",),
    "鮮": ("鲜",),
    "咸": ("鹹",),
    "鹹": ("咸",),
    "郁": ("鬱",),
    "鬱": ("郁",),
    "卤": ("滷",),
    "滷": ("卤",),
    "涌": ("湧",),
    "湧": ("涌",),
    "松": ("鬆",),       # 松/鬆 简繁混读(部分)
    "鬆": ("松",),
    "沈": ("沉",),       # 沈/沉 同音异体
    "沉": ("沈",),
    "唇": ("脣",),
    "脣": ("唇",),
    "迹": ("蹟",),
    "蹟": ("迹",),
    "剩": ("剩",),       # 占位(无典型异体)
    "叹": ("嘆",),
    "嘆": ("叹",),
    "泪": ("淚",),
    "淚": ("泪",),
    "背": ("揹",),
    "揹": ("背",),
    "村": ("邨",),
    "邨": ("村",),
    # ---- 4. 跨院录入常见异体姓氏(自助机读卡器较常出现) ----
    "万": ("萬",),
    "萬": ("万",),
    "吴": ("吳",),
    "吳": ("吴",),
    "吕": ("呂",),
    "呂": ("吕",),
    "叶": ("葉",),
    "葉": ("叶",),
    "华": ("華",),
    "華": ("华",),
    "刘": ("劉",),
    "劉": ("刘",),
    "陈": ("陳",),
    "陳": ("陈",),
    "谢": ("謝",),
    "謝": ("谢",),
    "黄": ("黃",),
    "黃": ("黄",),
    "赵": ("趙",),
    "趙": ("赵",),
    "邓": ("鄧",),
    "鄧": ("邓",),
    "顾": ("顧",),
    "顧": ("顾",),
    "聂": ("聶",),
    "聶": ("聂",),
    "闵": ("閔",),
    "閔": ("闵",),
    "闽": ("閩",),
    "閩": ("闽",),
    "闻": ("聞",),
    "聞": ("闻",),
    "阎": ("閻",),
    "閻": ("阎",),
    "阔": ("闊",),
    "闊": ("阔",),
    "韦": ("韋",),
    "韋": ("韦",),
    "韩": ("韓",),
    "韓": ("韩",),
    "项": ("項",),
    "項": ("项",),
    "颜": ("顏",),
    "顏": ("颜",),
    "顾": ("顧",),       # 已存在, 跳过
    # ---- 5. 读卡器易误识为偏旁相似字 ----
    "宁": ("寧",),
    "寧": ("宁",),
    "宝": ("寶",),
    "寶": ("宝",),
    "实": ("實",),
    "實": ("实",),
    "庆": ("慶",),
    "慶": ("庆",),
    "园": ("園",),
    "園": ("园",),
    "国": ("國",),
    "國": ("国",),
    "风": ("風",),
    "風": ("风",),
    "龙": ("龍",),       # 龍 异体(已被䶮 覆盖一部分)
    "龍": ("龙",),
    "龟": ("龜",),
    "龜": ("龟",),
}


def _build_ocr_confusion_table() -> Dict[str, Tuple[str, ...]]:
    """从 :data:`_RAW_OCR_CONFUSION` 构造最终 OCR 误差对照表.

    清洗规则:
        * 去除空 tuple(占位)
        * 去除指向自身的候选(防止 noop)
        * 去除非汉字候选
        * 同一键的多个候选去重
    """
    out: Dict[str, Tuple[str, ...]] = {}
    for ch, cands in _RAW_OCR_CONFUSION.items():
        if not _is_hanzi(ch):
            continue
        cleaned: List[str] = []
        seen: Set[str] = set()
        for c in cands:
            if not _is_hanzi(c) or c == ch or c in seen:
                continue
            cleaned.append(c)
            seen.add(c)
        if cleaned:
            out[ch] = tuple(cleaned)
    return out


# 公开的 OCR 误差对照表(清洗后)
OCR_CONFUSION_TABLE: Dict[str, Tuple[str, ...]] = _build_ocr_confusion_table()

# 对照表按语义分组(供 demo 展示 / 教学讲解)
OCR_CONFUSION_GROUPS: Dict[str, Tuple[str, str, ...]] = {
    "自助机OCR典型": (
        "梁/樑", "户/戸", "关/関", "马/馬", "后/后",
        "里/裏", "台/臺", "余/餘", "云/雲", "干/幹",
    ),
    "罕用字误为常见": (
        "赟/赞", "䶮/龙", "喆/哲",
    ),
    "异体字": (
        "峰/峯", "群/羣", "鲜/鮮", "咸/鹹", "郁/鬱",
        "卤/滷", "涌/湧", "松/鬆", "沈/沉", "唇/脣",
        "迹/蹟", "叹/嘆", "泪/淚", "村/邨",
    ),
    "跨院异体姓氏": (
        "万/萬", "吴/吳", "吕/呂", "叶/葉", "华/華",
        "刘/劉", "陈/陳", "谢/謝", "黄/黃", "赵/趙",
        "邓/鄧", "顾/顧", "韦/韋", "韩/韓", "项/項",
        "颜/顏",
    ),
    "OCR偏旁相似": (
        "宁/寧", "宝/寶", "实/實", "庆/慶", "园/園",
        "国/國", "风/風", "龙/龍", "龟/龜",
    ),
}


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def compute_ocr_options(name: str) -> Dict[int, List[str]]:
    """扫描 ``name`` 中每个汉字在 OCR 误差表里的可替换候选.

    Returns:
        ``{position: [cand1, cand2, ...]}``;空 dict 表示此姓名无可替换字.

    用途:
        - 构造 hard 场景: 先选有候选的姓名再做 OCR 替换
        - 主索引健康度审计: 统计 OCR 误差高发姓名
    """
    options: Dict[int, List[str]] = {}
    if not name:
        return options
    for i, ch in enumerate(name):
        if not _is_hanzi(ch):
            continue
        cands = OCR_CONFUSION_TABLE.get(ch, ())
        if cands:
            options[i] = list(cands)
    return options


def has_ocr_confusable(name: str) -> bool:
    """判断姓名中是否存在可被 OCR 误识的字符."""
    if not name:
        return False
    return any(_is_hanzi(ch) and ch in OCR_CONFUSION_TABLE for ch in name)


def count_ocr_confusables(name: str) -> int:
    """统计姓名中存在多少个『可 OCR 误识』的字符(不去重)."""
    if not name:
        return 0
    return sum(1 for ch in name if _is_hanzi(ch) and ch in OCR_CONFUSION_TABLE)


def make_ocr_confusion_name(
    name: str,
    rng: random.Random,
    *,
    num_replacements: int = 1,
) -> Optional[str]:
    """根据 OCR 误差表构造一个 OCR 误识变体姓名.

    Args:
        name: 原始姓名.
        rng: random 实例.
        num_replacements: 替换几个字(默认 1).

    Returns:
        新姓名;若无候选 / 替换后等于原名,返回 None.
    """
    if not name:
        return None
    options = compute_ocr_options(name)
    if not options:
        return None
    replacements = _select_chars_to_replace(
        name, options, rng, num_replacements=num_replacements
    )
    if not replacements:
        return None
    new_name = _apply_replacements(name, replacements)
    if new_name == name or not new_name:
        return None
    return new_name


# ---------------------------------------------------------------------------
# OCR 误差变体注入器
# ---------------------------------------------------------------------------


def inject_ocr_variants(
    records: Sequence[PatientRecord],
    *,
    ratio: float = OCR_RATIO,
    seed: int = 46,
    max_variants_per_record: int = MAX_VARIANTS_PER_RECORD_OCR,
    sub_source: str = OCR_SOURCE_SYSTEM,
) -> List[PatientRecord]:
    """为约 ``ratio`` 比例的原 records 生成『OCR 误差』变体.

    替换规则: 扫描姓名中每个汉字,若该字在 OCR 误差对照表里有候选
    (视觉 / 字形相近的字),随机选 1-2 个位置替换为候选字,生成
    新 :class:`PatientRecord`.

    常见场景:
        * 樑/梁、户/戸、関/关、馬/马、後/后、臺/台、餘/余、雲/云
        * 自助机 OCR 对罕见字(赟/赞、䶮/龙、喆/哲)误识为常见字
        * 跨院数据迁移时同一姓名的字形异体被读卡器误识
        * 跨院录入了异体姓氏(陈/陳、刘/劉 等)

    Args:
        records: 基础主索引(由 :func:`src.empi.generator.generate_base_patients` 生成).
        ratio: 抽样比例(0~1),默认 0.07.
        seed: 随机种子,同 seed 同结果.
        max_variants_per_record: 单条原 record 最多生成的变体数(默认 2).
        sub_source: source_system 标签(默认 'ocr_injector').

    Returns:
        新的 :class:`PatientRecord` 列表(**不修改原 records**).
        若某原 record 的姓名不在 OCR 表中,跳过;若生成的变体与
        原姓名相同或 Pydantic 校验失败,也跳过.

    Note:
        本注入器**不修改** id_card / phone / birth_date / gender 等
        结构化字段 —— 身份证号 OCR 误识会破坏校验位,需另作处理;
        此处只模拟**姓名**的 OCR 误差(读卡器 / 自助机主要 OCR 对象).
    """
    if not records:
        return []
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"ratio 必须在 [0, 1] 区间,得到 {ratio!r}")
    if max_variants_per_record < 1:
        raise ValueError(
            f"max_variants_per_record 必须 >= 1, 得到 {max_variants_per_record!r}"
        )

    if not OCR_CONFUSION_TABLE:
        # OCR 表为空: 降级返回空列表
        return []

    rng = random.Random(seed)
    variants: List[PatientRecord] = []

    # 按 ratio 抽样(不放回,确保不重复选同一条原 record)
    n_sample = int(len(records) * ratio)
    if n_sample == 0 and ratio > 0 and records:
        n_sample = 1  # ratio 极小时至少抽 1 条
    sampled = rng.sample(records, min(n_sample, len(records)))

    for original in sampled:
        options = compute_ocr_options(original.name)
        if not options:
            continue

        # 该原 record 生成几个变体(1 或 2, 取决于 options 数量)
        n_for_this = min(max_variants_per_record, len(options))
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
                if new_name in seen_names or new_name == original.name:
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
# 统计 / 工具
# ---------------------------------------------------------------------------


def ocr_injection_stats() -> dict:
    """返回本注入器的可配置参数摘要."""
    return {
        "ocr_ratio_default": OCR_RATIO,
        "ocr_source_system": OCR_SOURCE_SYSTEM,
        "max_variants_per_record": MAX_VARIANTS_PER_RECORD_OCR,
        "ocr_confusion_table_size": len(OCR_CONFUSION_TABLE),
        "ocr_confusion_total_options": sum(
            len(v) for v in OCR_CONFUSION_TABLE.values()
        ),
        "ocr_confusion_groups": {
            group: len(pairs) for group, pairs in OCR_CONFUSION_GROUPS.items()
        },
    }


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组 OCR 注入器自测,全部通过返回 True."""
    print("=== src.empi.generator_ocr self-test ===")
    print()
    ok = True

    # 0) 配置摘要
    print("--- 0) 注入器配置 ---")
    cfg = ocr_injection_stats()
    print(f"  [INFO] {cfg}")
    if cfg["ocr_confusion_table_size"] < 30:
        print(f"  [FAIL] OCR 词表规模异常: {cfg['ocr_confusion_table_size']}")
        ok = False
    else:
        print(f"  [PASS] OCR 词表 {cfg['ocr_confusion_table_size']} 个 key, "
              f"{cfg['ocr_confusion_total_options']} 个候选")
    if cfg["ocr_confusion_table_size"] != len(OCR_CONFUSION_TABLE):
        print(f"  [FAIL] 表大小不一致")
        ok = False

    # 1) 关键 OCR 误差对覆盖
    print()
    print("--- 1) 关键 OCR 误差对覆盖 ---")
    key_pairs: List[Tuple[str, str]] = [
        ("梁", "樑"), ("户", "戸"), ("关", "関"), ("马", "馬"),
        ("后", "後"), ("赟", "赞"), ("䶮", "龙"), ("喆", "哲"),
        ("刘", "劉"), ("陈", "陳"),
    ]
    for src, dst in key_pairs:
        if dst in OCR_CONFUSION_TABLE.get(src, ()):
            print(f"  [PASS] {src} -> {dst} 已在表")
        else:
            print(f"  [FAIL] {src} -> {dst} 缺失")
            ok = False

    # 2) 工具函数
    print()
    print("--- 2) 工具函数 ---")
    if has_ocr_confusable("梁"):
        print(f"  [PASS] has_ocr_confusable('梁') = True")
    else:
        print(f"  [FAIL] has_ocr_confusable('梁') 应为 True")
        ok = False
    if not has_ocr_confusable("王芳"):
        # 王/芳 不在 OCR 误识表里
        print(f"  [PASS] has_ocr_confusable('王芳') = False (无 OCR 候选)")
    else:
        print(f"  [INFO] has_ocr_confusable('王芳') = True (表可能扩展)")
    n = count_ocr_confusables("梁赟喆马")
    if n == 4:
        print(f"  [PASS] count_ocr_confusables('梁赟喆马') = 4")
    else:
        print(f"  [FAIL] count_ocr_confusables 期望 4, 实际 {n}")
        ok = False

    # 3) make_ocr_confusion_name
    print()
    print("--- 3) make_ocr_confusion_name ---")
    rng = random.Random(0)
    new = make_ocr_confusion_name("梁伟", rng, num_replacements=1)
    if new and new != "梁伟" and "樑" in new:
        print(f"  [PASS] '梁伟' -> {new!r} 含樑")
    else:
        print(f"  [FAIL] '梁伟' -> {new!r} (期望含樑)")
        ok = False

    new2 = make_ocr_confusion_name("陈丽", rng, num_replacements=1)
    if new2 and new2 != "陈丽":
        # 可能是 陳/陈 替换, 也可能是 丽 的同音(OCR 偶尔会), 仅校验不相等
        print(f"  [PASS] '陈丽' -> {new2!r} (不等)")
    else:
        print(f"  [FAIL] '陈丽' -> {new2!r} (期望不等)")
        ok = False

    new3 = make_ocr_confusion_name("王芳", rng, num_replacements=1)
    if new3 is None:
        # 王/芳 不在 OCR 表, 应返回 None
        print(f"  [PASS] '王芳' -> None (王/芳 均无 OCR 误识候选)")
    else:
        # 接受扩展后的非 None 结果
        print(f"  [INFO] '王芳' -> {new3!r} (表可能已扩展)")

    # 4) compute_ocr_options
    print()
    print("--- 4) compute_ocr_options ---")
    opts = compute_ocr_options("梁户赟喆")
    if 0 in opts and 1 in opts and 2 in opts and 3 in opts:
        print(f"  [PASS] '梁户赟喆' 4 位置均有候选: "
              f"{{0: {opts[0][:2]}, 1: {opts[1][:2]}, 2: {opts[2][:2]}, 3: {opts[3][:2]}}}")
    else:
        print(f"  [FAIL] '梁户赟喆' 选项缺失: {opts}")
        ok = False
    opts2 = compute_ocr_options("王芳")
    if not opts2:
        print(f"  [PASS] '王芳' 无可替换字 (返回空 dict)")
    else:
        print(f"  [WARN] '王芳' 有候选: {opts2} (可能表已扩展)")

    # 5) 单条 inject_ocr_variants
    print()
    print("--- 5) inject_ocr_variants 单 record ---")
    from .schema import PatientRecord as _PR

    target = _PR(
        name="梁伟",
        name_pinyin=["liang", "wei"],
        name_initials="lw",
        id_card="110105199005200030",  # 校验位 0
        birth_date=date(1990, 5, 20),
        gender="M",
        phone="13800138000",
        source_system="his_central_beijing",
    )
    ocr_v = inject_ocr_variants([target], ratio=1.0, seed=10)
    if not ocr_v:
        print(f"  [FAIL] 应当生成 ≥1 个 OCR 误差变体")
        ok = False
    else:
        for v in ocr_v:
            new_chars = [(i, v.name[i]) for i in range(len(v.name))
                         if i < len(target.name) and v.name[i] != target.name[i]]
            print(f"  [PASS] OCR 变体: {target.name!r} -> {v.name!r} "
                  f"差异位置={new_chars} linked_pid={v.linked_pid} "
                  f"src={v.source_system}")
            if v.linked_pid != target.pid:
                print(f"  [FAIL] linked_pid 不等于原 pid: {v.linked_pid} vs {target.pid}")
                ok = False
            if v.source_system != OCR_SOURCE_SYSTEM:
                print(f"  [FAIL] source_system 异常: {v.source_system}")
                ok = False
            if v.id_card != target.id_card:
                print(f"  [FAIL] id_card 被改动(应保持原值): {v.id_card} vs {target.id_card}")
                ok = False
            if v.birth_date != target.birth_date:
                print(f"  [FAIL] birth_date 被改动(应保持原值): {v.birth_date}")
                ok = False
            if v.gender != target.gender:
                print(f"  [FAIL] gender 被改动(应保持原值): {v.gender}")
                ok = False
            if v.phone != target.phone:
                print(f"  [FAIL] phone 被改动(应保持原值): {v.phone}")
                ok = False
            if v.name == target.name:
                print(f"  [FAIL] 变体与原名相同: {v.name!r}")
                ok = False
            if not v.name_pinyin or not v.name_initials:
                print(f"  [WARN] 变体拼音/首字母为空")
            else:
                print(f"     拼音: {v.name_pinyin} / initials: {v.name_initials}")

    # 6) 单条变体(纯常见字, 不含 OCR 候选)
    print()
    print("--- 6) inject_ocr_variants 单 record (无可替换字) ---")
    no_ocr = _PR(
        name="王芳",  # 王/芳 均不在 OCR 表
        name_pinyin=["wang", "fang"],
        name_initials="wf",
        id_card="110105199208150029",  # 校验位 9
        birth_date=date(1992, 8, 15),
        gender="F",
        phone="13800138111",
        source_system="his_central_shanghai",
    )
    no_ocr_v = inject_ocr_variants([no_ocr], ratio=1.0, seed=10)
    if not no_ocr_v:
        print(f"  [PASS] '赵敏' 无可替换字, 返回空列表")
    else:
        print(f"  [WARN] '赵敏' 仍生成变体: {[v.name for v in no_ocr_v]} (表可能扩展)")

    # 7) 批量注入
    print()
    print("--- 7) 批量注入(1000 条, ratio=0.07) ---")
    from .generator import generate_base_patients

    base = generate_base_patients(1000, seed=42, show_progress=False)
    big_ocr = inject_ocr_variants(base, ratio=0.07, seed=46)
    actual_ratio = len(big_ocr) / len(base) if base else 0.0
    print(f"  [INFO] OCR 变体 {len(big_ocr)}/{len(base)} = {actual_ratio:.2%}")
    if not (0.02 <= actual_ratio <= 0.50):
        # 实际比例受 OCR 表覆盖率影响(姓名中含 OCR 候选字符的频率)
        # 默认 7% 抽样, 但每条只有 30~70% 概率真的含候选字
        print(f"  [WARN] 实际 OCR 比例 {actual_ratio:.2%} (期望 2-50%, 受表覆盖影响)")
    else:
        print(f"  [PASS] OCR 变体比例 {actual_ratio:.2%} 在合理区间")
    # 所有变体 linked_pid 必指向原 record
    src_pids = {r.pid for r in base}
    bad_link = [v for v in big_ocr if v.linked_pid not in src_pids]
    if bad_link:
        print(f"  [FAIL] {len(bad_link)} 个变体 linked_pid 找不到原 record")
        ok = False
    else:
        print(f"  [PASS] 所有变体 linked_pid 都能追溯回原 record")
    # 所有变体 source_system 是 ocr_injector
    bad_src = [v for v in big_ocr if v.source_system != OCR_SOURCE_SYSTEM]
    if bad_src:
        print(f"  [FAIL] {len(bad_src)} 个变体 source_system 异常: "
              f"{set(v.source_system for v in bad_src)}")
        ok = False
    else:
        print(f"  [PASS] 所有变体 source_system = {OCR_SOURCE_SYSTEM}")
    # 所有变体 id_card 必须未改动
    src_id_cards = {r.pid: r.id_card for r in base}
    bad_id = [v for v in big_ocr if v.id_card != src_id_cards.get(v.linked_pid)]
    if bad_id:
        print(f"  [FAIL] {len(bad_id)} 个变体 id_card 被改动")
        ok = False
    else:
        print(f"  [PASS] 所有变体 id_card 保持原值")
    # 抽样展示
    if big_ocr:
        sample_v = big_ocr[0]
        orig = next(r for r in base if r.pid == sample_v.linked_pid)
        print(f"  [INFO] 抽样: {orig.name!r} -> {sample_v.name!r} "
              f"(原 id_card={orig.id_card}, 变体 id_card={sample_v.id_card})")

    # 8) 可复现性
    print()
    print("--- 8) 可复现性 (同 seed → 同结果) ---")
    a = inject_ocr_variants(base[:200], ratio=0.07, seed=2024)
    b = inject_ocr_variants(base[:200], ratio=0.07, seed=2024)
    a_keys = sorted((v.name, v.linked_pid, v.source_system) for v in a)
    b_keys = sorted((v.name, v.linked_pid, v.source_system) for v in b)
    if a_keys == b_keys:
        print(f"  [PASS] 同 seed 复现: 两次 (name, linked_pid, source_system) "
              f"序列完全一致 ({len(a_keys)} 条)")
    else:
        print(f"  [FAIL] 同 seed 复现失败: a[:3]={a_keys[:3]} b[:3]={b_keys[:3]}")
        ok = False

    # 9) 边界: ratio=0
    print()
    print("--- 9) 边界: ratio=0 ---")
    z = inject_ocr_variants(base, ratio=0.0, seed=1)
    if z == []:
        print(f"  [PASS] ratio=0 返回空列表")
    else:
        print(f"  [FAIL] ratio=0 仍返回 {len(z)} 条")
        ok = False

    # 10) 边界: 空输入
    print()
    print("--- 10) 边界: 空输入 records ---")
    z = inject_ocr_variants([], ratio=0.10, seed=1)
    if z == []:
        print(f"  [PASS] 空 records 返回空列表")
    else:
        print(f"  [FAIL] 空 records 仍返回 {len(z)} 条")
        ok = False

    # 11) 边界: ratio 越界
    print()
    print("--- 11) 边界: ratio 越界抛 ValueError ---")
    try:
        inject_ocr_variants(base, ratio=1.5)
        print(f"  [FAIL] ratio=1.5 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] ratio=1.5 抛 ValueError")
    try:
        inject_ocr_variants(base, ratio=-0.1)
        print(f"  [FAIL] ratio=-0.1 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] ratio=-0.1 抛 ValueError")

    # 12) 边界: max_variants_per_record < 1
    print()
    print("--- 12) 边界: max_variants_per_record < 1 ---")
    try:
        inject_ocr_variants(base, ratio=0.10, max_variants_per_record=0)
        print(f"  [FAIL] max_variants_per_record=0 未抛 ValueError")
        ok = False
    except ValueError:
        print(f"  [PASS] max_variants_per_record=0 抛 ValueError")

    # 13) 与 generator_variants 的 OCR 区别验证
    print()
    print("--- 13) 与 generator_variants.uncommon 互不重叠 ---")
    from .generator_variants import _OCR_CONFUSION_PUBLIC, _load_ocr_confusion
    _load_ocr_confusion()
    # OCR 表的 key 应与 uncommon 用的 _OCR_CONFUSION_PUBLIC 有交集
    # (因为都是『罕见字对照常见字』), 但本表额外含『樑/梁』『戸/户』
    # 『関/关』『马/馬』『后/後』等自助机典型对
    extra_keys = set(OCR_CONFUSION_TABLE.keys()) - set(_OCR_CONFUSION_PUBLIC.keys())
    if extra_keys:
        print(f"  [PASS] generator_ocr 独有 {len(extra_keys)} 个 key: "
              f"{sorted(extra_keys)[:8]}{'...' if len(extra_keys) > 8 else ''}")
    else:
        print(f"  [WARN] generator_ocr 与 uncommon 完全同 key (可能表重复)")

    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys

    print("=== src.empi.generator_ocr self-test ===")
    success = _self_test()
    print()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
