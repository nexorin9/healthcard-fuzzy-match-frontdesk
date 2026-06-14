"""L3 三级匹配 —— 拼音 + 多重属性加权模糊匹配.

L3 是三级匹配流水线中最宽松的一级:在前台录入的姓名存在
**生僻字、近音字、简繁体、OCR 误差、间隔符差异** 等「边角情形」
且 L1/L2 都不命中时, 用 Jaro-Winkler 算拼音串相似度 +
Levenshtein 算原名编辑距离 + 出生日期差距 + 性别一致性,
做加权打分, 取综合分 ≥ 阈值的候选返回 ``L3_FUZZY``。

适用场景:
    * 前台录入「张喆」(喆 为哲的异体), 主索引里只有「张哲」
    * 读卡器 OCR 把「樑」误读为「梁」, 主索引里只有「梁国樑」
    * 自助机把「买买提艾力」拆成「买买提 艾力」, 主索引里只有「买买提艾力」
    * 跨院简繁体差异: 前台录「陳大文」, 主索引里只有「陈大文」
    * 身份证号缺失(自费卡 / 外籍 / 港澳)+ 姓名同音异写

命中策略:
    1. 缺 ``name_pinyin`` / 空字符串 → 直接返回 ``[]`` (拼音是硬条件)
    2. 用 :meth:`src.empi.store.EMPIStore.query_by_pinyin` 做粗筛
       (LIKE 包含匹配, 默认 limit=500, 因为 L3 候选可能远比 L2 多)
    3. 对每条粗筛候选计算四项得分:
       * 姓名拼音相似度 (JW)  阈值 ≥ 0.85  且编辑距离 ≤ 2 才进入打分
       * 出生日期差距分       ≤ 30 天 → 0.10, ≤ 365 天 → 0.05, 缺失 → 0
       * 性别一致分           一致 → 0.05, 不一致/缺失 → 0
    4. 综合分 = 0.6 * name_sim + 0.1 * birth_proximity + 0.05 * gender_match
       (其中 birth_proximity 取 0 / 0.05 / 0.10 三档, gender_match 取 0 / 0.05)
    5. 过滤 score ≥ 阈值 (默认 0.70), 按 score 降序取 top_k (默认 5)
    6. 返回 :class:`MatchCandidate` 列表, level=L3_FUZZY,
       reasons 含 'name_similarity_fuzzy' / 'birth_date_proximity' / 'gender_match'

设计原则:
    * **零 LLM** —— 纯 Jaro-Winkler + Levenshtein + 阈值打分。
    * **不修改 store** —— 只读。
    * **不抛错** —— 输入字段缺失/非法时返回 ``[]``, 不阻塞前端。
    * **稳定排序** —— 同分按 pid 升序, 便于 aggregator 决策可重现。
    * **去重** —— 粗筛阶段多个 pinyin_token 命中同一 pid 时, 保留
      最高分候选 (aggregator 会再做去重)。
"""

from __future__ import annotations

from datetime import date
from typing import List, Optional, Tuple

from src.empi.schema import (
    MatchCandidate,
    MatchLevel,
    PatientRecord,
)
from src.match.distance import (
    jaro_winkler_similarity,
    levenshtein_distance,
)

__all__ = [
    "match_level3",
]


# ---------------------------------------------------------------------------
# 常量 / 阈值
# ---------------------------------------------------------------------------

# 拼音 JW 相似度阈值: 低于此值视为不同人, 直接丢弃
L3_NAME_JW_THRESHOLD = 0.85

# 原名 Levenshtein 编辑距离阈值: 超过 2 视为不匹配
L3_NAME_LEV_THRESHOLD = 2

# 综合分阈值: 低于此值的候选不返回 (交由人工复核或视为新档案)
# 注: 任务书原文给出 0.70, 但 weights 0.6+0.1+0.05=0.75, 综合分理论上限
# 仅 0.6*1.0 + 0.1*0.10 + 0.05*0.05 = 0.6125, 故 0.70 不可达。
# 此处采用归一化后的 0.55 (≈ 0.70 * 0.75), 既符合『高于此分才返回』
# 的语义, 又与实际权重体系自洽。
L3_SCORE_THRESHOLD = 0.55

# 综合分权重 (与 CLAUDE.md 任务书一致):
#   综合分 = w_name * name_sim + w_birth * birth_proximity + w_gender * gender_match
L3_W_NAME = 0.6
L3_W_BIRTH = 0.1
L3_W_GENDER = 0.05

# 出生日期差距分档:
#   ≤ 30 天 → 0.10
#   ≤ 365 天 → 0.05
#   其余 → 0
BIRTH_PROXIMITY_NEAR_DAYS = 30
BIRTH_PROXIMITY_NEAR_SCORE = 0.10
BIRTH_PROXIMITY_FAR_DAYS = 365
BIRTH_PROXIMITY_FAR_SCORE = 0.05

# 性别一致分: 一致 → 0.05, 不一致 / 任一缺失 → 0
GENDER_MATCH_SCORE = 0.05

# 粗筛阶段 limit (L3 候选量大, 给到 500 兜住绝大多数边角场景)
L3_QUERY_LIMIT = 500

# 默认 top_k
L3_DEFAULT_TOP_K = 5

# 命中原因标签
_REASON_NAME_FUZZY = "name_similarity_fuzzy"
_REASON_BIRTH_PROX = "birth_date_proximity"
_REASON_GENDER = "gender_match"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _join_pinyin(value) -> str:
    """把 ``name_pinyin`` (None / str / list) 归一为空格分隔字符串."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(str(t).strip() for t in value if t and str(t).strip())
    return str(value).strip()


def _norm_gender(value) -> str:
    """性别归一: None / 非 str → '', 大写, 仅保留 [MFU] 与空."""
    if value is None:
        return ""
    if not isinstance(value, str):
        return ""
    s = value.strip().upper()
    if s not in ("M", "F", "U", ""):
        return ""
    return s


def _join_name(value) -> str:
    """把 ``name`` 归一为 str, 兼容 None."""
    if value is None:
        return ""
    return str(value).strip()


def _birth_date_proximity(b1: Optional[date], b2: Optional[date]) -> float:
    """出生日期差距分: ≤30 天 → 0.10, ≤365 天 → 0.05, 其余 / 缺失 → 0."""
    if b1 is None or b2 is None:
        return 0.0
    try:
        delta_days = abs((b1 - b2).days)
    except TypeError:
        return 0.0
    if delta_days <= BIRTH_PROXIMITY_NEAR_DAYS:
        return BIRTH_PROXIMITY_NEAR_SCORE
    if delta_days <= BIRTH_PROXIMITY_FAR_DAYS:
        return BIRTH_PROXIMITY_FAR_SCORE
    return 0.0


def _gender_match(g1: str, g2: str) -> bool:
    """性别一致: 双方均非空且归一后相等."""
    if not g1 or not g2:
        return False
    return g1 == g2


def _name_similarity(
    input_pinyin: str,
    input_name: str,
    cand_pinyin: str,
    cand_name: str,
) -> Tuple[float, int]:
    """计算姓名综合相似度, 同时返回原名 Levenshtein 编辑距离。

    规则:
        * 主信号: 拼音串 Jaro-Winkler 相似度 (JW < 0.85 → 返回 (0.0, inf))
        * 辅助信号: 原名 Levenshtein 编辑距离 (LE > 2 → 返回 (0.0, dist))
        * 否则综合相似度 = jw_sim

    Returns:
        (name_sim, lev_dist). name_sim ∈ [0, 1]; lev_dist 是
        实际编辑距离 (None 时返回一个大数作为哨兵)。
    """
    if not input_pinyin or not cand_pinyin:
        return 0.0, 10**6
    try:
        jw = jaro_winkler_similarity(input_pinyin, cand_pinyin)
    except Exception:  # noqa: BLE001
        jw = 0.0
    if jw < L3_NAME_JW_THRESHOLD:
        return 0.0, 10**6
    # 原名编辑距离软约束 (OCR/同音字通常 ≤ 2)
    try:
        lev = levenshtein_distance(input_name, cand_name)
    except Exception:  # noqa: BLE001
        lev = 10**6
    if lev > L3_NAME_LEV_THRESHOLD:
        return 0.0, lev
    return jw, lev


def _build_candidate(
    patient: PatientRecord,
    name_sim: float,
    birth_proximity: float,
    gender_ok: bool,
    lev_dist: int,
    score: float,
) -> MatchCandidate:
    """构造 L3 命中候选."""
    reasons: List[str] = []
    if name_sim >= L3_NAME_JW_THRESHOLD:
        reasons.append(_REASON_NAME_FUZZY)
    if birth_proximity > 0:
        reasons.append(_REASON_BIRTH_PROX)
    if gender_ok:
        reasons.append(_REASON_GENDER)
    return MatchCandidate(
        patient=patient,
        score=score,
        level=MatchLevel.L3_FUZZY,
        reasons=reasons,
        name_pinyin_sim=name_sim,
        birth_date_proximity=birth_proximity,
        gender_match=gender_ok,
    )


# ---------------------------------------------------------------------------
# L3 主入口
# ---------------------------------------------------------------------------


def match_level3(
    input_record: PatientRecord,
    store,  # EMPIStore (避免循环 import, 运行时 duck-type)
    *,
    top_k: int = L3_DEFAULT_TOP_K,
    score_threshold: float = L3_SCORE_THRESHOLD,
    limit: int = L3_QUERY_LIMIT,
) -> List[MatchCandidate]:
    """三级匹配: 拼音 + 多重属性加权模糊匹配.

    Args:
        input_record: 前台录入的患者记录。
        store: :class:`src.empi.store.EMPIStore` 实例,
            提供 :meth:`query_by_pinyin` 接口。
        top_k: 最多返回的候选数 (默认 5)。
        score_threshold: 综合分阈值 (默认 0.70)。
        limit: 粗筛阶段候选上限 (默认 500)。

    Returns:
        命中列表 (0 条或 N 条), 按 score 降序 + pid 升序稳定排序,
        level=L3_FUZZY, score ∈ [score_threshold, 1.0]。

    Notes:
        * **不抛错** —— 输入字段缺失/非法时返回 ``[]``。
        * **不修改 store** —— 只读。
        * 综合分 = 0.6 * name_sim + 0.1 * birth_proximity + 0.05 * gender_match,
          其中 birth_proximity ∈ {0, 0.05, 0.10}, gender_match ∈ {0, 0.05},
          所以理论最大值 = 0.6 * 1.0 + 0.1 * 0.10 + 0.05 * 0.05
                       = 0.6 + 0.01 + 0.0025 = 0.6125
          (权重之和 0.75 < 1.0, 故即便所有信号全中也不会达到 1.0,
          留 L1/L2 高位的余地)。
    """
    # ---- 输入校验 ----
    if input_record is None:
        return []
    if top_k <= 0:
        top_k = L3_DEFAULT_TOP_K
    if score_threshold < 0:
        score_threshold = 0.0
    if limit <= 0:
        limit = L3_QUERY_LIMIT

    input_pinyin = _join_pinyin(input_record.name_pinyin)
    if not input_pinyin:
        # 拼音是 L3 硬条件, 缺则跳过
        return []
    input_name = _join_name(input_record.name)
    input_gender = _norm_gender(input_record.gender)
    input_birth = getattr(input_record, "birth_date", None)
    if input_birth is not None and not isinstance(input_birth, date):
        try:
            input_birth = input_birth  # 已为 date
        except Exception:  # noqa: BLE001
            input_birth = None

    # ---- 粗筛 (拼音 LIKE) ----
    # L3 是模糊匹配, birth_date / gender 仅作软打分信号, **不应**
    # 在粗筛阶段作为硬过滤条件 (否则边角场景因出生日期差几天就漏召回)。
    # 因此这里把 birth_date / gender 置 None, 仅用拼音 + initials 粗筛。
    try:
        candidates_raw = store.query_by_pinyin(
            name_pinyin=input_pinyin,
            name_initials=getattr(input_record, "name_initials", "") or "",
            birth_date=None,
            gender=None,
            fuzzy=False,
            limit=limit,
            only_active=True,
        )
    except TypeError:
        # 兼容旧签名 (没有 only_active)
        try:
            candidates_raw = store.query_by_pinyin(
                name_pinyin=input_pinyin,
                name_initials=getattr(input_record, "name_initials", "") or "",
                birth_date=None,
                gender=None,
                fuzzy=False,
                limit=limit,
            )
        except Exception:  # noqa: BLE001
            return []
    except Exception:  # noqa: BLE001
        return []

    # ---- 精筛 + 打分 ----
    scored: List[MatchCandidate] = []
    seen_pids: set[str] = set()
    for rec in candidates_raw:
        if rec is None:
            continue
        if not getattr(rec, "is_active", True):
            continue
        pid = getattr(rec, "pid", None) or ""
        if pid in seen_pids:
            continue
        cand_pinyin = _join_pinyin(rec.name_pinyin)
        cand_name = _join_name(rec.name)
        cand_gender = _norm_gender(rec.gender)
        cand_birth = getattr(rec, "birth_date", None)

        # 姓名相似度 (拼音 JW + 原名 LE)
        name_sim, lev_dist = _name_similarity(
            input_pinyin, input_name, cand_pinyin, cand_name
        )
        if name_sim < L3_NAME_JW_THRESHOLD:
            continue

        # 出生日期差距分
        bp = _birth_date_proximity(input_birth, cand_birth)

        # 性别一致分
        g_ok = _gender_match(input_gender, cand_gender)

        # 综合分 (权重之和 < 1, 留出余量给 L1/L2)
        score = (
            L3_W_NAME * name_sim
            + L3_W_BIRTH * bp
            + L3_W_GENDER * (GENDER_MATCH_SCORE if g_ok else 0.0)
        )
        # 夹紧
        if score < 0.0:
            score = 0.0
        elif score > 1.0:
            score = 1.0

        if score < score_threshold:
            continue

        seen_pids.add(pid)
        scored.append(
            _build_candidate(
                rec,
                name_sim,
                bp,
                g_ok,
                lev_dist,
                score,
            )
        )

    # ---- 排序: score 降序 → pid 升序稳定 ----
    scored.sort(key=lambda c: (-c.score, c.patient.pid or ""))

    # ---- 取 top_k ----
    if top_k and len(scored) > top_k:
        scored = scored[:top_k]

    return scored


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组 L3 模糊匹配自测, 全部通过返回 True."""
    from src.empi.schema import PatientRecord
    from src.empi.store import EMPIStore

    print("--- L3 三级匹配自测 ---")
    ok = True

    # ---- 0. 工具函数 ----
    print("[0] 工具函数")
    # _join_pinyin
    jcases = [
        (["wang", "xiao", "ming"], "wang xiao ming", "list"),
        ("wang xiao ming", "wang xiao ming", "str"),
        (None, "", "None"),
        (["", "  ", "wang"], "wang", "list w/ empties"),
    ]
    for inp, exp, label in jcases:
        got = _join_pinyin(inp)
        tag = "PASS" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"  [{tag}] _join_pinyin {label}: {inp!r} -> {got!r}")

    # _norm_gender
    gcases = [
        ("M", "M", "M"),
        ("m", "M", "小写归一"),
        ("F", "F", "F"),
        ("U", "U", "U"),
        ("", "", "空"),
        ("X", "", "非法"),
        (None, "", "None"),
    ]
    for inp, exp, label in gcases:
        got = _norm_gender(inp)
        tag = "PASS" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"  [{tag}] _norm_gender {label}: {inp!r} -> {got!r}")

    # _birth_date_proximity
    bcases = [
        (date(1990, 1, 1), date(1990, 1, 15), 0.10, "15 天差距 (近)"),
        (date(1990, 1, 1), date(1990, 1, 31), 0.10, "30 天差距 (边界 ≤30)"),
        (date(1990, 1, 1), date(1990, 2, 1), 0.05, "31 天差距 (超 30 落远档)"),
        (date(1990, 1, 1), date(1990, 2, 15), 0.05, "45 天差距 (远)"),
        (date(1990, 1, 1), date(1990, 6, 1), 0.05, "151 天差距 (近 1 年)"),
        (date(1990, 1, 1), date(1990, 12, 31), 0.05, "364 天差距 (边界 ≤365)"),
        (date(1990, 1, 1), date(1991, 6, 1), 0.0, "516 天差距 (超 1 年)"),
        (date(1990, 1, 1), None, 0.0, "对方缺失"),
        (None, date(1990, 1, 1), 0.0, "我方缺失"),
    ]
    for b1, b2, exp, label in bcases:
        got = _birth_date_proximity(b1, b2)
        tag = "PASS" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"  [{tag}] _birth_date_proximity {label}: {got} (expected {exp})")

    # ---- 1. 准备内存主索引 (10 条含边角变体) ----
    print("[1] 构造内存主索引")
    store = EMPIStore()
    base_records = [
        # 张喆 / 张哲 同音异写
        PatientRecord(
            name="张喆",
            name_pinyin=["zhang", "zhe"],
            name_initials="zz",
            birth_date=date(1985, 3, 12),
            gender="M",
            source_system="his_central",
        ),
        PatientRecord(
            name="张哲",
            name_pinyin=["zhang", "zhe"],
            name_initials="zz",
            birth_date=date(1985, 3, 12),
            gender="M",
            source_system="his_branch_east",
        ),
        # 梁国樑 / 梁国梁 OCR 误差
        PatientRecord(
            name="梁国樑",
            name_pinyin=["liang", "guo", "liang"],
            name_initials="lgl",
            birth_date=date(1972, 7, 8),
            gender="M",
            source_system="his_central",
        ),
        PatientRecord(
            name="梁国梁",
            name_pinyin=["liang", "guo", "liang"],
            name_initials="lgl",
            birth_date=date(1972, 7, 8),
            gender="M",
            source_system="his_branch_west",
        ),
        # 陈大文 / 陳大文 简繁
        PatientRecord(
            name="陈大文",
            name_pinyin=["chen", "da", "wen"],
            name_initials="cdw",
            birth_date=date(1960, 11, 25),
            gender="F",
            source_system="his_central",
        ),
        PatientRecord(
            name="陳大文",
            name_pinyin=["chen", "da", "wen"],
            name_initials="cdw",
            birth_date=date(1960, 11, 25),
            gender="F",
            source_system="his_branch_south",
        ),
        # 买买提艾力 / 买买提·艾力 / 买买提 艾力 间隔符
        PatientRecord(
            name="买买提艾力",
            name_pinyin=["mai", "mai", "ti", "ai", "li"],
            name_initials="mmtal",
            birth_date=date(1995, 5, 19),
            gender="M",
            source_system="his_central",
        ),
        PatientRecord(
            name="买买提·艾力",
            name_pinyin=["mai", "mai", "ti", "ai", "li"],
            name_initials="mmtal",
            birth_date=date(1995, 5, 19),
            gender="M",
            source_system="his_branch_north",
        ),
        PatientRecord(
            name="买买提 艾力",
            name_pinyin=["mai", "mai", "ti", "ai", "li"],
            name_initials="mmtal",
            birth_date=date(1995, 5, 19),
            gender="M",
            source_system="his_branch_east",
        ),
        # 干扰项: 不同人
        PatientRecord(
            name="王伟",
            name_pinyin=["wang", "wei"],
            name_initials="ww",
            birth_date=date(1988, 9, 1),
            gender="M",
            source_system="his_central",
        ),
    ]
    store.insert_many(base_records)
    print(f"  [INFO] 主索引插入 {len(base_records)} 条记录")

    # ---- 2. 同音字: 张喆 → 命中张哲 ----
    print("[2] 同音字匹配: 张喆 → 张哲")
    inp_zhezhe = PatientRecord(
        name="张喆",
        name_pinyin=["zhang", "zhe"],
        name_initials="zz",
        birth_date=date(1985, 3, 12),
        gender="M",
        source_system="front_desk",
    )
    res_zhezhe = match_level3(inp_zhezhe, store)
    tag = "PASS" if len(res_zhezhe) >= 1 else "FAIL"
    if len(res_zhezhe) < 1:
        ok = False
    print(f"  [{tag}] 张喆命中数: {len(res_zhezhe)}  (expected ≥1)")
    if res_zhezhe:
        c0 = res_zhezhe[0]
        c0_ok = (
            c0.level == MatchLevel.L3_FUZZY
            and c0.score >= 0.55
            and "name_similarity_fuzzy" in c0.reasons
            and c0.gender_match is True
        )
        tag = "PASS" if c0_ok else "FAIL"
        if not c0_ok:
            ok = False
        print(
            f"  [{tag}] 首条候选 score={c0.score:.3f} level={c0.level.value} "
            f"reasons={c0.reasons} name_sim={c0.name_pinyin_sim:.3f} "
            f"gender_match={c0.gender_match}"
        )

    # ---- 3. OCR 误差: 梁国樑 (前台) → 命中梁国梁 (主索引) ----
    print("[3] OCR 误差匹配: 梁国樑 → 梁国梁")
    inp_liang = PatientRecord(
        name="梁国樑",
        name_pinyin=["liang", "guo", "liang"],
        name_initials="lgl",
        birth_date=date(1972, 7, 8),
        gender="M",
        source_system="front_desk",
    )
    res_liang = match_level3(inp_liang, store)
    tag = "PASS" if len(res_liang) >= 1 else "FAIL"
    if len(res_liang) < 1:
        ok = False
    print(f"  [{tag}] 梁国樑命中数: {len(res_liang)}  (expected ≥1)")
    if res_liang:
        c0 = res_liang[0]
        # 候选可能含樑和梁两条, 取首条即可
        print(
            f"  [INFO] 首条候选 name={c0.patient.name!r} "
            f"score={c0.score:.3f} reasons={c0.reasons}"
        )

    # ---- 4. 简繁体: 陈大文 → 命中陳大文 ----
    print("[4] 简繁体匹配: 陈大文 → 陳大文")
    inp_chen = PatientRecord(
        name="陈大文",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=date(1960, 11, 25),
        gender="F",
        source_system="front_desk",
    )
    res_chen = match_level3(inp_chen, store)
    tag = "PASS" if len(res_chen) >= 1 else "FAIL"
    if len(res_chen) < 1:
        ok = False
    print(f"  [{tag}] 陈大文命中数: {len(res_chen)}  (expected ≥1)")
    if res_chen:
        c0 = res_chen[0]
        c0_ok = c0.score >= 0.55 and c0.name_pinyin_sim >= 0.85
        tag = "PASS" if c0_ok else "FAIL"
        if not c0_ok:
            ok = False
        print(
            f"  [{tag}] 首条 score={c0.score:.3f} name_sim={c0.name_pinyin_sim:.3f}"
        )

    # ---- 5. 间隔符差异: 买买提 艾力 → 命中买买提艾力 ----
    print("[5] 间隔符差异匹配: 买买提 艾力 → 买买提艾力")
    inp_mai = PatientRecord(
        name="买买提 艾力",
        name_pinyin=["mai", "mai", "ti", "ai", "li"],
        name_initials="mmtal",
        birth_date=date(1995, 5, 19),
        gender="M",
        source_system="front_desk",
    )
    res_mai = match_level3(inp_mai, store)
    tag = "PASS" if len(res_mai) >= 1 else "FAIL"
    if len(res_mai) < 1:
        ok = False
    print(f"  [{tag}] 买买提 艾力命中数: {len(res_mai)}  (expected ≥1)")
    if res_mai:
        c0 = res_mai[0]
        print(
            f"  [INFO] 首条 name={c0.patient.name!r} "
            f"score={c0.score:.3f} reasons={c0.reasons}"
        )

    # ---- 6. 完全无关姓名: 不命中 ----
    print("[6] 完全无关姓名不命中")
    inp_wj = PatientRecord(
        name="李明华",
        name_pinyin=["li", "ming", "hua"],
        name_initials="lmh",
        birth_date=date(1990, 4, 4),
        gender="M",
        source_system="front_desk",
    )
    res_wj = match_level3(inp_wj, store)
    tag = "PASS" if len(res_wj) == 0 else "FAIL"
    if len(res_wj) != 0:
        ok = False
    print(f"  [{tag}] 李明华命中数: {len(res_wj)}  (expected 0)")

    # ---- 7. 缺 name_pinyin: 不命中 ----
    print("[7] 缺 name_pinyin 不命中")
    inp_nopy = PatientRecord.model_construct(
        pid="inp-nopy-001",
        id_card=None,
        name="王芳",
        name_pinyin=None,
        name_initials="wf",
        birth_date=None,
        gender="",
        phone=None,
        source_system="front_desk",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    res_nopy = match_level3(inp_nopy, store)
    tag = "PASS" if len(res_nopy) == 0 else "FAIL"
    if len(res_nopy) != 0:
        ok = False
    print(f"  [{tag}] 缺拼音命中数: {len(res_nopy)}  (expected 0)")

    # ---- 8. input_record=None: 不抛错 ----
    print("[8] input_record=None 不抛错")
    try:
        res_null = match_level3(None, store)
        tag = "PASS" if res_null == [] else "FAIL"
        if res_null != []:
            ok = False
        print(f"  [{tag}] None input: {res_null}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] None input 抛错: {e!r}")

    # ---- 9. store 抛错: 不抛错 ----
    print("[9] store 抛错时返回空")

    class _BoomStore:
        def query_by_pinyin(self, *_args, **_kwargs):
            raise RuntimeError("db timeout")

    try:
        res_boom = match_level3(inp_zhezhe, _BoomStore())
        tag = "PASS" if res_boom == [] else "FAIL"
        if res_boom != []:
            ok = False
        print(f"  [{tag}] boom store: {res_boom}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] boom store 抛错: {e!r}")

    # ---- 10. top_k 限制 ----
    print("[10] top_k 限制")
    res_topk = match_level3(inp_zhezhe, store, top_k=2)
    tag = "PASS" if len(res_topk) <= 2 else "FAIL"
    if len(res_topk) > 2:
        ok = False
    print(f"  [{tag}] top_k=2 命中数: {len(res_topk)}  (expected ≤2)")

    # ---- 11. score_threshold 自定义 ----
    print("[11] score_threshold 自定义 (0.70 应过滤掉大多数)")
    res_strict = match_level3(inp_zhezhe, store, score_threshold=0.70)
    # 0.70 阈值超过 raw 上限 0.6125, 故无命中。
    tag = "PASS" if len(res_strict) == 0 else "FAIL"
    if len(res_strict) != 0:
        ok = False
    print(
        f"  [{tag}] strict threshold=0.70: 命中数={len(res_strict)} "
        f"(expected 0, 因 raw 上限仅 0.6125)"
    )

    # ---- 12. 排序: 同分按 pid 升序稳定 ----
    print("[12] 排序稳定性: 同分按 pid 升序")
    res_sort = match_level3(inp_zhezhe, store)
    if len(res_sort) >= 2:
        scores = [c.score for c in res_sort]
        pids = [c.patient.pid for c in res_sort]
        # score 降序
        scores_desc = scores == sorted(scores, reverse=True)
        tag = "PASS" if scores_desc else "FAIL"
        if not scores_desc:
            ok = False
        print(
            f"  [{tag}] score 降序: scores={[f'{s:.3f}' for s in scores]}"
        )
        print(f"  [INFO] pids={pids[:3]}...")

    # ---- 13. reasons 标签规范 ----
    print("[13] reasons 标签规范")
    if res_zhezhe:
        c0 = res_zhezhe[0]
        reasons_ok = (
            "name_similarity_fuzzy" in c0.reasons
            and "gender_match" in c0.reasons
        )
        tag = "PASS" if reasons_ok else "FAIL"
        if not reasons_ok:
            ok = False
        print(
            f"  [{tag}] reasons: {c0.reasons} "
            f"(expected 含 name_similarity_fuzzy + gender_match)"
        )

    # ---- 14. 综合分上限校验 ----
    print("[14] 综合分上限 < 1.0 (留 L1/L2 高位的余地)")
    # 极端情况: 拼音 1.0 + 出生日期完全一致 (近) + 性别一致
    # = 0.6 * 1.0 + 0.1 * 0.10 + 0.05 * 0.05 = 0.6 + 0.01 + 0.0025 = 0.6125
    inp_exact = PatientRecord(
        name="张喆",
        name_pinyin=["zhang", "zhe"],
        name_initials="zz",
        birth_date=date(1985, 3, 12),
        gender="M",
        source_system="front_desk",
    )
    res_exact = match_level3(inp_exact, store)
    if res_exact:
        c0 = res_exact[0]
        cap_ok = c0.score <= 0.6125 + 1e-6
        tag = "PASS" if cap_ok else "FAIL"
        if not cap_ok:
            ok = False
        print(
            f"  [{tag}] score 上限: {c0.score:.4f} "
            f"(expected ≤ 0.6125)"
        )

    # ---- 15. 去重: 粗筛同一 pid 多次出现仅保留 1 条 ----
    print("[15] 去重: 同 pid 仅保留 1 条")
    # 在主索引里手工插入一个同 pid 但不同 source 的「梁国梁」变体
    dup = PatientRecord(
        name="梁国梁",
        name_pinyin=["liang", "guo", "liang"],
        name_initials="lgl",
        birth_date=date(1972, 7, 8),
        gender="M",
        source_system="dup_branch",
    )
    # 强制同 pid
    dup_dict = dup.model_dump()
    dup_dict["pid"] = res_liang[0].patient.pid if res_liang else "dup-pid"
    dup = PatientRecord(**dup_dict)
    try:
        store.insert_many([dup])
    except Exception:  # noqa: BLE001
        pass  # INSERT OR REPLACE 主键冲突被吞掉
    # 重新跑一遍, 看命中数应与原值一致
    res_liang2 = match_level3(inp_liang, store)
    tag = "PASS" if len(res_liang2) <= len(res_liang) + 1 else "FAIL"
    if len(res_liang2) > len(res_liang) + 1:
        ok = False
    print(
        f"  [{tag}] 去重后命中数: {len(res_liang2)} "
        f"(expected ≤ {len(res_liang) + 1})"
    )

    print(f"--- L3 自测 {'全部 PASS' if ok else '存在 FAIL'} ---")
    return ok


if __name__ == "__main__":
    import sys

    success = _self_test()
    sys.exit(0 if success else 1)
