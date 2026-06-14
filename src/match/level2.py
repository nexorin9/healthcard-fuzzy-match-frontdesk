"""L2 二级匹配 —— 拼音 + 出生日期 + 性别强匹配.

L2 是三级匹配流水线中的次严格一级:在 L1(身份证号精确)未命中的
情况下,当输入的 **姓名拼音**、**出生日期**、**性别** 三个属性
中至少有两项与主索引某条记录精确一致时,即视为 L2 强匹配。

命中策略(以主索引记录视角):
    1. 输入 ``name_pinyin`` 缺失/为空 → 直接返回 ``[]`` (拼音是
       L2 的硬条件,前台录入时若没填姓名则跳过 L2)。
    2. 调用 :meth:`src.empi.store.EMPIStore.query_by_pinyin` 做粗筛
       (初筛仅按拼音+首字母 LIKE 包含匹配, 限制 limit=200 避免
       后续精筛阶段过载)。
    3. 对每条粗筛候选做精确比较:
       * 姓名拼音字符串完全相等 (空格分词后用 ' '.join 拼接比较)
       * 出生日期完全相等 (允许 input 为 None / 缺字段)
       * 性别完全相等 (允许 input 为 None / '' / 'U')
    4. 命中计分:
       * 三项全中:score=0.95 (满分附近,留 L1 1.0 单一高位的余地)
       * 仅缺一项 (其他两项命中):score=0.85
       * 仅命中一项或零项:不返回 (交给 L3 模糊匹配)
    5. 多个候选代表"拼音同名+同生日+同性别"的多档记录,全部返回;
       排序按命中项数降序, 同分按 score 降序, 再按 pid 升序稳定。

设计原则:
    * **零 LLM** —— 纯字段精确比较,无编辑距离/相似度计算。
    * **不修改 store** —— 只读。
    * **不抛错** —— 输入字段缺失/非法时返回 ``[]``,不阻塞前端。

典型场景:
    * 身份证号缺失 (外地患者首诊 / 自费卡) 但记得生日与性别
    * 一证多档 / 跨院索引治理中,身份证号尚未合并的强同名同生日档案
    * OCR 误差 / 简繁差异 导致 L1 不命中, 但拼音+生日+性别三项
      完全一致时, L2 可在不依赖编辑距离的情况下找回
"""

from __future__ import annotations

from typing import List, Optional

from src.empi.schema import (
    MatchCandidate,
    MatchLevel,
    PatientRecord,
)

__all__ = [
    "match_level2",
    "compute_pinyin_for_match",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# L2 命中阈值
#   * 三全中:  0.95 (略低于 L1 1.0, 给 L1 留单一高位的余地)
#   * 缺一项:  0.85 (降权, 提醒人工复核)
L2_SCORE_ALL = 0.95
L2_SCORE_PARTIAL = 0.85

# 至少需要 N 项命中才返回候选 (>= L2_MIN_HITS)
L2_MIN_HITS = 2

# 粗筛阶段 limit(避免下游精筛被万级候选拖慢;真实 EMPI 通常 name_pinyin
# 索引区分度足够, 200 上限足以覆盖真实前台场景的 99% 同名同日)
L2_QUERY_LIMIT = 200

# 命中原因标签
_REASON_PINYIN = "pinyin_exact"
_REASON_BIRTH = "birth_date_match"
_REASON_GENDER = "gender_match"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _join_pinyin(record: PatientRecord) -> str:
    """把 PatientRecord.name_pinyin 拼成空格分隔字符串便于比较。

    PatientRecord.name_pinyin 允许 None / str / list 三种形态,
    统一转换为 list[str] 后再 ' '.join。
    """
    np = record.name_pinyin
    if np is None:
        return ""
    if isinstance(np, str):
        return np.strip()
    if isinstance(np, (list, tuple)):
        # 过滤空 token + 折叠多空格
        return " ".join(t.strip() for t in np if t and str(t).strip())
    return str(np).strip()


def _norm_gender(value) -> str:
    """性别归一: None / 非 str → '', 大写, 仅保留 [MFU] 与空。"""
    if value is None:
        return ""
    s = str(value).strip().upper()
    if s in ("M", "F", "U"):
        return s
    return ""


def _hits_for(
    input_record: PatientRecord,
    candidate: PatientRecord,
) -> tuple:
    """计算 input 与 candidate 之间的命中项, 返回 (hits: int, reasons: list[str])。

    三项独立判断: pinyin / birth_date / gender。任一项 input 缺失均不参与命中。
    """
    reasons: List[str] = []
    hits = 0

    # ---- 1. 拼音 ----
    inp_py = _join_pinyin(input_record)
    cand_py = _join_pinyin(candidate)
    if inp_py and cand_py and inp_py == cand_py:
        hits += 1
        reasons.append(_REASON_PINYIN)

    # ---- 2. 出生日期 ----
    inp_bd = getattr(input_record, "birth_date", None)
    cand_bd = getattr(candidate, "birth_date", None)
    if inp_bd is not None and cand_bd is not None and inp_bd == cand_bd:
        hits += 1
        reasons.append(_REASON_BIRTH)

    # ---- 3. 性别 ----
    inp_g = _norm_gender(getattr(input_record, "gender", None))
    cand_g = _norm_gender(getattr(candidate, "gender", None))
    if inp_g and cand_g and inp_g == cand_g:
        hits += 1
        reasons.append(_REASON_GENDER)

    return hits, reasons


def _build_candidate(
    patient: PatientRecord,
    score: float,
    reasons: List[str],
    hits: int,
) -> MatchCandidate:
    """构造 L2 命中候选: level=L2_STRONG, 附带性别是否匹配等元数据。"""
    gender_match = _REASON_GENDER in reasons
    # L2 阶段不使用 birth_date_proximity (只命中/不命中两种)
    return MatchCandidate(
        patient=patient,
        score=score,
        level=MatchLevel.L2_STRONG,
        reasons=reasons,
        name_pinyin_sim=1.0 if _REASON_PINYIN in reasons else 0.0,
        birth_date_proximity=0.0,
        gender_match=gender_match,
    )


def compute_pinyin_for_match(record: PatientRecord) -> PatientRecord:
    """若 ``record.name_pinyin`` / ``record.name_initials`` 缺失, 用
    ``src.pinyin.converter`` 补齐。

    L2 的输入往往来自前台录入(只填了 name 字段), 故允许在
    匹配前自动补全拼音。**不会**修改原 record; 若需要补全,
    返回 :class:`PatientRecord` 的浅拷贝 (Pydantic ``model_copy``)。

    若 ``name_pinyin`` 已经有值(可能为空列表), 则原样返回。
    """
    np = getattr(record, "name_pinyin", None)
    ni = getattr(record, "name_initials", "")
    # 已有拼音(非空 list / 非空 str)就跳过
    has_py = bool(np) and (
        (isinstance(np, str) and np.strip())
        or (isinstance(np, (list, tuple)) and len(np) > 0)
    )
    if has_py and ni:
        return record

    # 尝试补全
    try:
        from src.pinyin.converter import name_to_pinyin
    except ImportError:
        return record

    name = getattr(record, "name", "") or ""
    if not name:
        return record

    try:
        _full_with_tone, initials, candidates = name_to_pinyin(name)
    except Exception:  # noqa: BLE001
        return record

    # name_to_pinyin 返回:
    #   full_with_tone : 带声调全拼(空格分隔)—— 不用于 L2 索引
    #   initials       : 拼音首字母串
    #   candidates[0]  : base 拼音(无声调、空格分隔) —— 与 schema 中
    #                    name_pinyin 的格式约定一致(无调 base 形式)
    base_pinyin_str = candidates[0] if candidates else ""
    base_pinyin_tokens = (
        [t for t in base_pinyin_str.split() if t] if base_pinyin_str else []
    )

    # 用 model_copy 避免污染原 record
    update: dict = {}
    if not has_py:
        update["name_pinyin"] = base_pinyin_tokens
    if not ni:
        update["name_initials"] = initials or ""
    if not update:
        return record
    return record.model_copy(update=update)


# ---------------------------------------------------------------------------
# L2 主入口
# ---------------------------------------------------------------------------


def match_level2(
    input_record: PatientRecord,
    store,  # EMPIStore(避免循环 import,运行时 duck-type)
    *,
    fuzzy: bool = True,
    limit: int = L2_QUERY_LIMIT,
) -> List[MatchCandidate]:
    """二级匹配: 拼音 + 出生日期 + 性别 强匹配。

    Args:
        input_record: 前台输入的患者记录。允许 ``id_card`` 缺失或错误
            (L1 失败时由 aggregator 调用 L2)。**拼音字段可缺失**,
            本函数会自动调用 :func:`compute_pinyin_for_match` 补全。
        store: :class:`src.empi.store.EMPIStore` 实例, 提供
            :meth:`query_by_pinyin` 接口(粗筛)与 :meth:`get_by_pid`
            (回填, 通过粗筛结果已含完整 record 故一般不需要)。
        fuzzy: 粗筛时拼音/首字母是否用 LIKE 包含匹配 (True 推荐;
            False 走精确相等, 召回率下降但更稳)。
        limit: 粗筛上限, 默认 200, 可被 L2_QUERY_LIMIT 默认值覆盖。

    Returns:
        命中列表(已按"命中项数→score→pid"稳定排序),每条候选
        ``level=L2_STRONG``、``reasons`` 包含至少 2 项命中标签。
        零命中返回 ``[]``。

    Notes:
        * **不抛错** —— 输入 ``name`` 缺失/拼音缺失时返回 ``[]``。
        * 一拼音多档(如同名同生日的合并前治理)全部返回。
    """
    if input_record is None:
        return []

    # ---- 0. 拼音自动补全 ----
    enriched = compute_pinyin_for_match(input_record)

    # ---- 1. 拼音硬条件 ----
    inp_pinyin_str = _join_pinyin(enriched)
    inp_initials = (getattr(enriched, "name_initials", "") or "").strip()
    if not inp_pinyin_str and not inp_initials:
        return []

    # ---- 2. 粗筛 ----
    # birth_date / gender 允许缺失, store 端会跳过对应条件
    inp_bd = getattr(enriched, "birth_date", None)
    inp_gender = _norm_gender(getattr(enriched, "gender", None)) or None
    try:
        # 优先用完整拼音 LIKE 粗筛, 若空则用首字母
        candidates = store.query_by_pinyin(
            inp_pinyin_str,
            inp_initials,
            birth_date=inp_bd,
            gender=inp_gender,
            fuzzy=fuzzy,
            limit=limit,
            only_active=True,
        )
    except Exception:  # noqa: BLE001
        return []

    # ---- 3. 精筛 + 计分 ----
    out: List[MatchCandidate] = []
    for cand in candidates:
        # 防御性兜底: 注销档案排除
        if not getattr(cand, "is_active", True):
            continue
        # 跳过自己(同 pid 的 input 与 record 不会同时在 store 中,
        # 这里防御性兜底, 一般不会触发)
        cand_pid = getattr(cand, "pid", None)
        in_pid = getattr(input_record, "pid", None)
        if cand_pid and in_pid and cand_pid == in_pid:
            continue

        hits, reasons = _hits_for(enriched, cand)
        if hits < L2_MIN_HITS:
            continue
        score = L2_SCORE_ALL if hits >= 3 else L2_SCORE_PARTIAL
        out.append(
            _build_candidate(cand, score=score, reasons=reasons, hits=hits)
        )

    # ---- 4. 排序: 命中项数降序 → score 降序 → pid 升序稳定 ----
    out.sort(
        key=lambda c: (
            -len(c.reasons),
            -c.score,
            c.patient.pid or "",
        )
    )
    return out


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组 L2 匹配自测, 全部通过返回 True。"""
    from datetime import date
    from src.empi.schema import PatientRecord
    from src.empi.store import EMPIStore

    print("--- L2 二级匹配自测 ---")
    ok = True

    # ---- 1. 工具函数: _join_pinyin / _norm_gender ----
    print("[1] _join_pinyin / _norm_gender 工具函数")
    rec_list = PatientRecord(
        name="测试",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        source_system="t",
    )
    rec_str = PatientRecord.model_construct(
        name="测试2",
        name_pinyin="chen da wen",
        name_initials="cdw",
        source_system="t",
        birth_date=None,
        gender="",
        phone=None,
        id_card=None,
        pid="t-str",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    rec_none = PatientRecord.model_construct(
        name="测试3",
        name_pinyin=None,
        name_initials="",
        source_system="t",
        birth_date=None,
        gender="",
        phone=None,
        id_card=None,
        pid="t-none",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    tag = "PASS" if _join_pinyin(rec_list) == "chen da wen" else "FAIL"
    if _join_pinyin(rec_list) != "chen da wen":
        ok = False
    print(f"  [{tag}] list pinyin: {_join_pinyin(rec_list)!r}")
    tag = "PASS" if _join_pinyin(rec_str) == "chen da wen" else "FAIL"
    if _join_pinyin(rec_str) != "chen da wen":
        ok = False
    print(f"  [{tag}] str pinyin: {_join_pinyin(rec_str)!r}")
    tag = "PASS" if _join_pinyin(rec_none) == "" else "FAIL"
    if _join_pinyin(rec_none) != "":
        ok = False
    print(f"  [{tag}] None pinyin: {_join_pinyin(rec_none)!r}")

    tag = "PASS" if _norm_gender("M") == "M" else "FAIL"
    if _norm_gender("M") != "M":
        ok = False
    print(f"  [{tag}] _norm_gender('M')={_norm_gender('M')!r}")
    tag = "PASS" if _norm_gender("f") == "F" else "FAIL"
    if _norm_gender("f") != "F":
        ok = False
    print(f"  [{tag}] _norm_gender('f')={_norm_gender('f')!r}")
    tag = "PASS" if _norm_gender("X") == "" else "FAIL"
    if _norm_gender("X") != "":
        ok = False
    print(f"  [{tag}] _norm_gender('X')={_norm_gender('X')!r}")
    tag = "PASS" if _norm_gender(None) == "" else "FAIL"
    if _norm_gender(None) != "":
        ok = False
    print(f"  [{tag}] _norm_gender(None)={_norm_gender(None)!r}")

    # ---- 2. 准备内存主索引 ----
    print("[2] 构造内存主索引(5 条 + 1 注销 + 1 拼音近似干扰)")
    store = EMPIStore()
    # L2 测试不依赖身份证号,使用 model_construct 跳过 id_card 校验位检查
    # 以免污染 L2 自身测试关注点(拼音+生日+性别)
    _counter = {"i": 0}

    def _mk(name, py, ini, bd, gender, src, phone="13900000000", active=True, pid=None):
        _counter["i"] += 1
        return PatientRecord.model_construct(
            name=name,
            name_pinyin=py,
            name_initials=ini,
            birth_date=bd,
            gender=gender,
            phone=phone,
            source_system=src,
            id_card=None,
            pid=pid or f"rec-{_counter['i']:03d}-{name}-{gender}",
            created_at=None,
            is_active=active,
            linked_pid=None,
        )

    rec_a = _mk("王晓明", ["wang", "xiao", "ming"], "wxm", date(1949, 12, 31), "M", "his_central", phone="13800000000")
    rec_b = _mk("陈大文", ["chen", "da", "wen"], "cdw", date(1950, 8, 15), "F", "his_central", phone="13900000001")
    rec_c = _mk("张丽", ["zhang", "li"], "zl", date(1990, 1, 1), "F", "his_branch_east", phone="13900000002")
    # 同名同生日但不同性别 (干扰项)
    rec_d = _mk("张丽", ["zhang", "li"], "zl", date(1990, 1, 1), "M", "his_branch_west", phone="13900000003")
    # 同拼音但不同生日 + 同性别
    rec_e = _mk("张丽", ["zhang", "li"], "zl", date(1992, 1, 1), "F", "his_branch_south", phone="13900000004")
    # 拼音近似(同首字母但不同拼音): 干扰项
    rec_f = _mk("张力", ["zhang", "li"], "zl", date(1993, 1, 1), "F", "his_branch_north", phone="13900000005")
    # 注销档案
    rec_g = _mk("张丽", ["zhang", "li"], "zl", date(1990, 1, 1), "F", "his_branch_void", phone="13900000006", active=False)
    store.insert_many([rec_a, rec_b, rec_c, rec_d, rec_e, rec_f, rec_g])

    # ---- 3. 三项全中 → score=0.95 ----
    print("[3] 三项全中(拼音+生日+性别)→ score=0.95")
    inp_full = PatientRecord(
        name="张丽",
        name_pinyin=["zhang", "li"],
        name_initials="zl",
        birth_date=date(1990, 1, 1),
        gender="F",
        source_system="front_desk",
    )
    res_full = match_level2(inp_full, store)
    # 期望命中 rec_c (active) 一条; rec_g 被 is_active=1 过滤; rec_d 性别不符;
    # rec_e 生日不符; rec_f 名字不同但拼音 zhang li 命中(同 base 拼音)
    # 注意 rec_f name_pinyin = zhang li 也命中前 2 项, 但生日+性别也命中 → 3 项
    # 故期望命中数 = 2 (rec_c + rec_f)
    print(f"  命中 {len(res_full)} 条:")
    for c in res_full:
        print(
            f"    pid={c.patient.pid[:8]}.. name={c.patient.name!r} "
            f"score={c.score} level={c.level.value} reasons={c.reasons}"
        )
    # 全部候选 score=0.95 (3 项全中) 且 reasons 包含三项
    if not res_full:
        ok = False
        print("  [FAIL] 三项全中应有命中")
    else:
        all_three = all(len(c.reasons) == 3 for c in res_full)
        all_high = all(c.score == L2_SCORE_ALL for c in res_full)
        all_l2 = all(c.level == MatchLevel.L2_STRONG for c in res_full)
        tag = "PASS" if all_three and all_high and all_l2 else "FAIL"
        if not (all_three and all_high and all_l2):
            ok = False
        print(
            f"  [{tag}] all_three={all_three} all_high={all_high} "
            f"all_l2={all_l2}"
        )

    # ---- 4. 缺一项 → score=0.85 ----
    print("[4] 缺一项(生日缺失)→ score=0.85")
    # 拼音+性别命中, 生日 input 缺
    inp_partial = PatientRecord(
        name="张丽",
        name_pinyin=["zhang", "li"],
        name_initials="zl",
        birth_date=None,
        gender="F",
        source_system="front_desk",
    )
    res_partial = match_level2(inp_partial, store)
    # 期望: 拼音+性别命中 rec_c (3 项 but 生日不命中 → 2 项) + rec_e (生日不符 → 2 项)
    #       + rec_f (生日不符 → 2 项) = 3 条
    # rec_d 性别不符 → 1 项 (不返回)
    print(f"  命中 {len(res_partial)} 条:")
    for c in res_partial:
        print(
            f"    pid={c.patient.pid[:8]}.. name={c.patient.name!r} "
            f"score={c.score} reasons={c.reasons}"
        )
    if not res_partial:
        ok = False
        print("  [FAIL] 缺一项应有命中")
    else:
        all_partial = all(c.score == L2_SCORE_PARTIAL for c in res_partial)
        all_two = all(len(c.reasons) == 2 for c in res_partial)
        tag = "PASS" if all_partial and all_two else "FAIL"
        if not (all_partial and all_two):
            ok = False
        print(f"  [{tag}] all_partial={all_partial} all_two_hits={all_two}")

    # ---- 5. 缺两项 → 不返回 ----
    print("[5] 缺两项(只拼音)→ 不返回")
    inp_pinyin_only = PatientRecord(
        name="张丽",
        name_pinyin=["zhang", "li"],
        name_initials="zl",
        birth_date=None,
        gender="",
        source_system="front_desk",
    )
    res_pyo = match_level2(inp_pinyin_only, store)
    tag = "PASS" if res_pyo == [] else "FAIL"
    if res_pyo != []:
        ok = False
    print(f"  [{tag}] 命中 {len(res_pyo)} 条 (expected 0)")

    # ---- 6. 零项命中 → 不返回 ----
    print("[6] 零项命中(全空)→ 不返回")
    inp_empty = PatientRecord(
        name="unknown",
        name_pinyin=["unknown", "name"],
        name_initials="un",
        birth_date=date(2000, 1, 1),
        gender="M",
        source_system="front_desk",
    )
    res_empty = match_level2(inp_empty, store)
    tag = "PASS" if res_empty == [] else "FAIL"
    if res_empty != []:
        ok = False
    print(f"  [{tag}] 命中 {len(res_empty)} 条 (expected 0)")

    # ---- 7. 拼音缺失 / input 缺 name_pinyin 时自动补全 ----
    print("[7] 拼音缺失自动补全")
    inp_no_py = PatientRecord.model_construct(
        name="陈大文",
        name_pinyin=None,
        name_initials="",
        birth_date=date(1950, 8, 15),
        gender="F",
        source_system="front_desk",
        id_card=None,
        phone=None,
        pid="inp-no-py",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    res_no_py = match_level2(inp_no_py, store)
    # 期望命中 rec_b (拼音自动补全后 chen da wen + 生日 1950-08-15 + 性别 F)
    if not res_no_py:
        ok = False
        print("  [FAIL] 拼音自动补全后应有命中")
    else:
        c0 = res_no_py[0]
        all_three = len(c0.reasons) == 3 and c0.score == L2_SCORE_ALL
        tag = "PASS" if all_three else "FAIL"
        if not all_three:
            ok = False
        print(
            f"  [{tag}] 首条 score={c0.score} reasons={c0.reasons} "
            f"gender_match={c0.gender_match}"
        )

    # ---- 8. input_record=None 不抛错 ----
    print("[8] input_record=None 不抛错")
    try:
        res_null = match_level2(None, store)
        tag = "PASS" if res_null == [] else "FAIL"
        if res_null != []:
            ok = False
        print(f"  [{tag}] None input: {res_null}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] None input 抛错: {e!r}")

    # ---- 9. store 抛错时返回空 ----
    print("[9] store 抛错时返回空")

    class _BoomStore:
        def query_by_pinyin(self, *_a, **_k):
            raise RuntimeError("db timeout")

    try:
        res_boom = match_level2(inp_full, _BoomStore())
        tag = "PASS" if res_boom == [] else "FAIL"
        if res_boom != []:
            ok = False
        print(f"  [{tag}] boom store: {res_boom}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] boom store 抛错: {e!r}")

    # ---- 10. 排序: 命中项数降序 → score 降序 → pid 升序稳定 ----
    print("[10] 排序: 命中项数降序 → score 降序 → pid 升序")
    # 用 test 4 的 input_partial (生日缺失 → 全部 2 项命中) 检验排序稳定性
    # score 都是 0.85, 应按 pid 升序稳定
    res_pyo = match_level2(inp_partial, store)
    if len(res_pyo) >= 2:
        pids = [c.patient.pid for c in res_pyo]
        scores = [c.score for c in res_pyo]
        pids_sorted_ok = pids == sorted(pids)
        scores_stable_ok = scores == sorted(scores, reverse=True)
        sorted_ok = pids_sorted_ok and scores_stable_ok
        tag = "PASS" if sorted_ok else "FAIL"
        if not sorted_ok:
            ok = False
        print(
            f"  [{tag}] 排序: pids_ok={pids_sorted_ok} "
            f"scores_stable={scores_stable_ok}"
        )
        print(f"    pids={pids}")
    else:
        print("  [SKIP] 候选不足 2, 跳过排序校验")

    # ---- 11. reasons 标签规范 ----
    print("[11] reasons 标签规范")
    if res_full:
        all_valid = all(
            set(c.reasons).issubset(
                {_REASON_PINYIN, _REASON_BIRTH, _REASON_GENDER}
            )
            for c in res_full
        )
        tag = "PASS" if all_valid else "FAIL"
        if not all_valid:
            ok = False
        print(f"  [{tag}] reasons 全在规范集合内")

    # ---- 12. L2 不依赖 L1 也不应修改 store ----
    print("[12] L2 调用后 store 记录数不变")
    cnt_before = store.count(only_active=True)
    _ = match_level2(inp_full, store)
    cnt_after = store.count(only_active=True)
    tag = "PASS" if cnt_before == cnt_after else "FAIL"
    if cnt_before != cnt_after:
        ok = False
    print(f"  [{tag}] active 记录数: {cnt_before} → {cnt_after}")

    # ---- 13. compute_pinyin_for_match 单独 ----
    print("[13] compute_pinyin_for_match 单独")
    no_py = PatientRecord.model_construct(
        name="王晓明",
        name_pinyin=None,
        name_initials="",
        source_system="t",
        id_card=None,
        phone=None,
        birth_date=None,
        gender="",
        pid="t-cmp",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    enriched = compute_pinyin_for_match(no_py)
    tag = "PASS" if (
        enriched.name_pinyin == ["wang", "xiao", "ming"]
        and enriched.name_initials == "wxm"
    ) else "FAIL"
    if not (
        enriched.name_pinyin == ["wang", "xiao", "ming"]
        and enriched.name_initials == "wxm"
    ):
        ok = False
    print(
        f"  [{tag}] enriched: pinyin={enriched.name_pinyin} "
        f"initials={enriched.name_initials!r}"
    )

    # 已有拼音时不修改
    already = PatientRecord(
        name="陈大文",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        source_system="t",
    )
    enriched2 = compute_pinyin_for_match(already)
    tag = "PASS" if enriched2 is already else "FAIL"
    if enriched2 is not already:
        ok = False
    print(f"  [{tag}] 已有拼音时返回原 record (no copy)")

    print(f"--- L2 自测 {'全部 PASS' if ok else '存在 FAIL'} ---")
    return ok


if __name__ == "__main__":
    import sys

    success = _self_test()
    sys.exit(0 if success else 1)
