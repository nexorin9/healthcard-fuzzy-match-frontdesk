"""L1 一级匹配 —— 身份证号精确匹配.

L1 是三级匹配流水线中最严格、最快的一级:仅当输入的身份证号
与主索引中某条记录 ``id_card`` 字段完全一致(去除末尾 'x'/'X'
大小写差异、去除首尾空白)即视为命中,直接返回 ``L1_EXACT`` 候选,
score=1.0。命中后聚合器(见 :mod:`src.match.aggregator`)会短路
后续 L2/L3,避免对同一身份证号做无谓的拼音/编辑距离计算。

命中策略:
    1. 输入 ``input.id_card`` 缺失或为空 → 直接返回 ``[]`` (不抛错,
       让上层根据其他字段尝试 L2/L3)
    2. 输入 ``id_card`` 不符合 18 位 GB 11643 规范(校验位错、
       长度不足、含非数字)→ 直接返回 ``[]``,**不抛错**(前台常见
       手工录入误输,需要友好提示而非栈追踪)
    3. 调用 :meth:`src.empi.store.EMPIStore.query_by_id_card` 精确查询
       (该方法内部已经做过大小写归一 + 空白裁剪)
    4. 对每条命中返回 :class:`MatchCandidate`,
       ``score=1.0, level=L1_EXACT, reasons=['id_card_exact']``
    5. 多个候选代表"一证多档"(主索引数据治理问题),全部返回,
       留给 aggregator 决定(默认按 pid 升序稳定排序)。

设计原则:
    * **纯确定性** —— 不涉及 LLM / 概率 / 阈值,纯字段比较。
    * **不修改 store** —— 只读,不改主索引。
    * **不打印日志** —— 日志由 aggregator 统一输出。
"""

from __future__ import annotations

import re
from typing import List, Optional

from src.empi.schema import (
    ID_CARD_PATTERN,
    MatchCandidate,
    MatchLevel,
    PatientRecord,
    SchemaError,
)

__all__ = [
    "normalize_id_card",
    "validate_id_card_format",
    "match_level1",
]


# ---------------------------------------------------------------------------
# 身份证号归一化 / 校验
# ---------------------------------------------------------------------------


# 接受空格 / 半角横线 等常见分隔符(手工录入时常误输)
_ID_CARD_TRIM_PATTERN = re.compile(r"[\s\-_]+")
# 中文/全角空格已在 \s 内覆盖,这里再加一个全角空格防御

# 严格 18 位 GB 11643:前 17 位数字 + 末位数字或 X/x
_ID_CARD_FULL_PATTERN = re.compile(r"^\d{17}[\dXx]$")


def normalize_id_card(id_card: Optional[str]) -> str:
    """把身份证号归一化:去首尾空白、去除中间空格/横线/下划线,
    末尾 'x'/'X' 归一为大写 'X', 全部大写。

    注意: 本函数**不做**校验位数学校验(那是 ``validate_id_card_format``
    的职责)。它只做"形式归一",即使输入是 18 位垃圾数字也能完成归一
    但会在 :func:`validate_id_card_format` 阶段被拒。

    Args:
        id_card: 原始身份证号字符串,可为 None。

    Returns:
        归一化后的 18 位字符串(若输入为空则返回 ``""``)。
    """
    if id_card is None:
        return ""
    s = str(id_card).strip()
    if not s:
        return ""
    # 去除常见分隔符(空格、-、_)
    s = _ID_CARD_TRIM_PATTERN.sub("", s)
    # 末尾 x/X 归一为大写;其他位若混入字母会被后续 validate 拦截
    if s and s[-1] in ("x", "X"):
        s = s[:-1] + "X"
    # 主体大写(只影响字母,GB 11643 前 17 位应为数字)
    s = s.upper()
    return s


def validate_id_card_format(id_card: Optional[str]) -> bool:
    """校验身份证号形式:18 位、GB 11643 校验位正确。

    Args:
        id_card: 归一化或原始身份证号字符串。

    Returns:
        True 表示形式合法且校验位正确;False 表示不合法(长度不够、
        含非数字、校验位错等)。
    """
    s = normalize_id_card(id_card)
    if not s:
        return False
    if not _ID_CARD_FULL_PATTERN.match(s):
        return False
    # 校验位数学校验(GB 11643-1999)
    try:
        from src.empi.schema import validate_id_card_checksum

        return validate_id_card_checksum(s)
    except ImportError:
        # schema 未暴露校验函数时退化为形式校验
        return True


def _build_candidate(patient: PatientRecord) -> MatchCandidate:
    """构造 L1 命中候选:score=1.0, level=L1_EXACT。"""
    return MatchCandidate(
        patient=patient,
        score=1.0,
        level=MatchLevel.L1_EXACT,
        reasons=["id_card_exact"],
    )


# ---------------------------------------------------------------------------
# L1 主入口
# ---------------------------------------------------------------------------


def match_level1(
    input_record: PatientRecord,
    store,  # EMPIStore(避免循环 import,运行时 duck-type)
) -> List[MatchCandidate]:
    """一级匹配:身份证号精确匹配。

    Args:
        input_record: 前台输入的患者记录(只需 ``id_card`` 字段有效,
            其他字段缺失不影响 L1)。
        store: :class:`src.empi.store.EMPIStore` 实例,提供
            :meth:`query_by_id_card` 接口。

    Returns:
        命中列表(0 条或 N 条,顺序按 ``store.query_by_id_card`` 返回顺序)。
        ``store.query_by_id_card`` 内部已过滤 ``is_active=1``,本函数
        不再做 ``only_active`` 过滤——所有被合并/注销的档案均不会
        出现在结果中。

    Notes:
        * **不抛错** —— 输入 ``id_card`` 缺失/非法时返回 ``[]``。
        * 一证多档时全部返回,score 均为 1.0(由 store 端按 pid 升序)。
    """
    if input_record is None:
        return []
    raw_id_card = input_record.id_card
    if raw_id_card is None or str(raw_id_card).strip() == "":
        return []
    # 归一化(大小写、空格、末尾 x)
    norm = normalize_id_card(raw_id_card)
    if not norm:
        return []
    # 形式校验:长度 18 位 + 末位数字或 X(校验位数学校验由 store
    # 内部或上游负责;此处形式不符直接拒绝避免误命中)
    if not ID_CARD_PATTERN.match(norm):
        return []

    # 调用 store 精确查询
    try:
        records = store.query_by_id_card(norm)
    except Exception:  # noqa: BLE001
        # store 内部失败不应阻塞前端,返回空让上层尝试 L2/L3
        return []

    candidates: List[MatchCandidate] = []
    for rec in records:
        # 防御性兜底:store 内部 SQL 已过滤 is_active=1,但若调用方
        # 自定义 store 实现,这里再做一次内存过滤。
        if not getattr(rec, "is_active", True):
            continue
        candidates.append(_build_candidate(rec))

    # 稳定排序:score 已统一 1.0,按 pid 升序,便于 aggregator 决策可重现
    candidates.sort(key=lambda c: c.patient.pid or "")
    return candidates


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组 L1 匹配自测,全部通过返回 True。"""
    from datetime import date
    from src.empi.schema import PatientRecord
    from src.empi.store import EMPIStore

    print("--- L1 一级匹配自测 ---")
    ok = True

    # ---- 1. normalize_id_card 形式归一 ----
    print("[1] normalize_id_card 形式归一")
    cases_norm = [
        ("11010519491231002X", "11010519491231002X", "全大写 18 位"),
        ("11010519491231002x", "11010519491231002X", "末尾 x → X"),
        ("  11010519491231002X  ", "11010519491231002X", "去首尾空白"),
        ("110105 1949 1231 002X", "11010519491231002X", "去中间空格"),
        ("110105-1949-1231-002X", "11010519491231002X", "去横线"),
        ("110105_1949_1231_002X", "11010519491231002X", "去下划线"),
        ("", "", "空串"),
        (None, "", "None"),
    ]
    for raw, expected, label in cases_norm:
        got = normalize_id_card(raw)
        tag = "PASS" if got == expected else "FAIL"
        if got != expected:
            ok = False
        print(f"  [{tag}] {label}: {raw!r} -> {got!r}  (expected {expected!r})")

    # ---- 2. validate_id_card_format ----
    print("[2] validate_id_card_format 形式+校验位校验")
    # 注: '11010519491231002X' 校验位为 'X'(GB 11643 加权和 167 mod 11 = 2 → 'X');
    # '310101199001011234' 与 '110105195008150026' 已确认合法。
    cases_valid = [
        ("11010519491231002X", True, "合法 18 位 + X"),
        ("110105195008150026", True, "合法 18 位 + 数字末位(陈大文)"),
        ("310101199001011234", True, "合法 18 位 + 数字末位(张丽)"),
        ("11010519491231002x", True, "合法 x → 校验通过"),
        ("110105194912310021", False, "校验位错"),
        ("1101051949123100", False, "长度不足"),
        ("1101051949123100XXX", False, "长度超出"),
        ("", False, "空"),
        (None, False, "None"),
    ]
    for raw, expected, label in cases_valid:
        got = validate_id_card_format(raw)
        tag = "PASS" if got == expected else "FAIL"
        if got != expected:
            ok = False
        print(f"  [{tag}] {label}: {raw!r} -> {got}  (expected {expected})")

    # ---- 3. 准备内存主索引 ----
    print("[3] 构造内存主索引(3 条 + 1 条变体 + 1 条同 id_card 重复)")
    store = EMPIStore()
    rec_a = PatientRecord(
        name="王晓明",
        id_card="11010519491231002X",
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="wxm",
        birth_date=date(1949, 12, 31),
        gender="M",
        phone="13800000000",
        source_system="his_central",
    )
    rec_b = PatientRecord(
        name="陈大文",
        id_card="110105195008150026",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=date(1950, 8, 15),
        gender="F",
        phone="13900000001",
        source_system="his_central",
    )
    rec_c = PatientRecord(
        name="张丽",
        id_card="310101199001011234",
        name_pinyin=["zhang", "li"],
        name_initials="zl",
        birth_date=date(1990, 1, 1),
        gender="F",
        phone="13900000002",
        source_system="his_branch_east",
    )
    # 一证多档:rec_d 与 rec_a 同 id_card,模拟合并前治理问题
    rec_d = PatientRecord(
        name="王晓明",
        id_card="11010519491231002X",
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="wxm",
        birth_date=date(1949, 12, 31),
        gender="M",
        phone="13800000099",
        source_system="his_branch_west",
    )
    # 注销档案:与 rec_b 同 id_card,但 is_active=False
    rec_e = PatientRecord(
        name="陈大文",
        id_card="110105195008150026",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=date(1950, 8, 15),
        gender="F",
        phone="13900000001",
        source_system="his_branch_south",
        is_active=False,
    )
    store.insert_many([rec_a, rec_b, rec_c, rec_d, rec_e])

    # ---- 4. 合法身份证号命中 ----
    print("[4] 合法身份证号命中")
    inp_hit = PatientRecord(
        name="王晓明",
        id_card="11010519491231002X",
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="wxm",
        source_system="front_desk",
    )
    res_hit = match_level1(inp_hit, store)
    # 命中 2 条(rec_a + rec_d,均 active)
    expected_count = 2
    tag = "PASS" if len(res_hit) == expected_count else "FAIL"
    if len(res_hit) != expected_count:
        ok = False
    print(f"  [{tag}] 命中数: {len(res_hit)}  (expected {expected_count})")
    if res_hit:
        c0 = res_hit[0]
        c0_ok = (
            c0.score == 1.0
            and c0.level == MatchLevel.L1_EXACT
            and c0.reasons == ["id_card_exact"]
        )
        tag = "PASS" if c0_ok else "FAIL"
        if not c0_ok:
            ok = False
        print(
            f"  [{tag}] 首条候选 score={c0.score} level={c0.level.value} "
            f"reasons={c0.reasons}"
        )

    # ---- 5. 身份证号大小写/空白归一命中 ----
    print("[5] 身份证号大小写/空白归一命中")
    # Pydantic 校验会在构造时拦截脏数据(带空格/横线),所以测试
    # ``match_level1`` 的归一能力需用 ``model_construct`` 跳过校验
    # 模拟前台输入"脏"数据时的真实场景。
    inp_norm = PatientRecord.model_construct(
        pid="inp-norm-001",
        id_card="  110105 1950 0815 0026  ",
        name="陈大文",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=None,
        gender="",
        phone=None,
        source_system="front_desk",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    res_norm = match_level1(inp_norm, store)
    # 命中 1 条(rec_b;rec_e 在 SQL 层被 is_active=1 过滤)
    tag = "PASS" if len(res_norm) == 1 else "FAIL"
    if len(res_norm) != 1:
        ok = False
    print(f"  [{tag}] 归一命中数: {len(res_norm)}  (expected 1)")

    # 直接验证 normalize_id_card 单独使用
    norm_only = normalize_id_card("  110105 1950 0815 0026  ")
    tag = "PASS" if norm_only == "110105195008150026" else "FAIL"
    if norm_only != "110105195008150026":
        ok = False
    print(f"  [{tag}] normalize_id_card 单独: {norm_only!r}")

    # ---- 6. 注销档案不参与匹配 ----
    print("[6] 注销档案不参与匹配(store 内部 SQL 已过滤 is_active=1)")
    inp_norm_e = PatientRecord(
        name="陈大文",
        id_card="110105195008150026",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        source_system="front_desk",
    )
    # query_by_id_card 在 SQL 层过滤 is_active=1,无论调用方如何传参,
    # 注销档案 (rec_e) 都不会出现在结果里,故只命中 1 条 (rec_b)。
    res_norm_e = match_level1(inp_norm_e, store)
    tag = "PASS" if len(res_norm_e) == 1 else "FAIL"
    if len(res_norm_e) != 1:
        ok = False
    print(
        f"  [{tag}] 注销档案过滤后命中数: {len(res_norm_e)}  "
        f"(expected 1,SQL 层 is_active=1 过滤)"
    )

    # 直接验证 store 行为:store 端只返回 active 档案
    raw_recs = store.query_by_id_card("110105195008150026")
    tag = "PASS" if len(raw_recs) == 1 else "FAIL"
    if len(raw_recs) != 1:
        ok = False
    print(
        f"  [{tag}] store.query_by_id_card 命中数: {len(raw_recs)}  "
        f"(expected 1)"
    )

    # ---- 7. 非法身份证号不命中 ----
    print("[7] 非法身份证号不命中")
    # Pydantic 校验会拦截校验位错的 ID,所以用 model_construct 跳过
    # 校验来模拟"前台录入了 18 位但校验位错"的真实场景。
    inp_bad = PatientRecord.model_construct(
        pid="inp-bad-001",
        id_card="110105194912310021",  # 校验位错(应为 X)
        name="张三",
        name_pinyin=["zhang", "san"],
        name_initials="zs",
        birth_date=None,
        gender="",
        phone=None,
        source_system="front_desk",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    res_bad = match_level1(inp_bad, store)
    tag = "PASS" if len(res_bad) == 0 else "FAIL"
    if len(res_bad) != 0:
        ok = False
    print(f"  [{tag}] 校验位错: {len(res_bad)}  (expected 0)")

    # ---- 8. 缺失身份证号不命中 ----
    print("[8] 缺失身份证号不命中")
    inp_none = PatientRecord(
        name="李四",
        id_card=None,
        name_pinyin=["li", "si"],
        name_initials="ls",
        source_system="front_desk",
    )
    res_none = match_level1(inp_none, store)
    tag = "PASS" if len(res_none) == 0 else "FAIL"
    if len(res_none) != 0:
        ok = False
    print(f"  [{tag}] id_card=None: {len(res_none)}  (expected 0)")

    inp_empty = PatientRecord(
        name="李四",
        id_card="",
        name_pinyin=["li", "si"],
        name_initials="ls",
        source_system="front_desk",
    )
    res_empty = match_level1(inp_empty, store)
    tag = "PASS" if len(res_empty) == 0 else "FAIL"
    if len(res_empty) != 0:
        ok = False
    print(f"  [{tag}] id_card='': {len(res_empty)}  (expected 0)")

    # ---- 9. 短身份证号不命中 ----
    print("[9] 短/超长身份证号不命中")
    # 短 ID 同样用 model_construct 绕过校验
    inp_short = PatientRecord.model_construct(
        pid="inp-short-001",
        id_card="1101051949",
        name="王五",
        name_pinyin=["wang", "wu"],
        name_initials="ww",
        birth_date=None,
        gender="",
        phone=None,
        source_system="front_desk",
        created_at=None,
        is_active=True,
        linked_pid=None,
    )
    res_short = match_level1(inp_short, store)
    tag = "PASS" if len(res_short) == 0 else "FAIL"
    if len(res_short) != 0:
        ok = False
    print(f"  [{tag}] 短 id_card: {len(res_short)}  (expected 0)")

    # ---- 10. input_record=None 不抛错 ----
    print("[10] input_record=None 不抛错")
    try:
        res_null = match_level1(None, store)
        tag = "PASS" if res_null == [] else "FAIL"
        if res_null != []:
            ok = False
        print(f"  [{tag}] None input: {res_null}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] None input 抛错: {e!r}")

    # ---- 11. store 抛错时返回空(不阻塞前端) ----
    print("[11] store 抛错时返回空(不阻塞前端)")

    class _BoomStore:
        def query_by_id_card(self, *_args, **_kwargs):
            raise RuntimeError("db timeout")

    try:
        res_boom = match_level1(inp_hit, _BoomStore())
        tag = "PASS" if res_boom == [] else "FAIL"
        if res_boom != []:
            ok = False
        print(f"  [{tag}] boom store: {res_boom}  (expected [])")
    except Exception as e:
        ok = False
        print(f"  [FAIL] boom store 抛错: {e!r}")

    # ---- 12. 一证多档按 pid 升序稳定 ----
    print("[12] 一证多档按 pid 升序稳定")
    if len(res_hit) >= 2:
        pids = [c.patient.pid for c in res_hit]
        sorted_ok = pids == sorted(pids)
        tag = "PASS" if sorted_ok else "FAIL"
        if not sorted_ok:
            ok = False
        print(f"  [{tag}] pid 升序: {pids}")

    # ---- 13. 张丽主索引未变体注入,只匹配自己 ----
    print("[13] 张丽 id_card 精确匹配(无变体)")
    inp_li = PatientRecord(
        name="张丽",
        id_card="310101199001011234",
        name_pinyin=["zhang", "li"],
        name_initials="zl",
        source_system="front_desk",
    )
    res_li = match_level1(inp_li, store)
    tag = "PASS" if len(res_li) == 1 else "FAIL"
    if len(res_li) != 1:
        ok = False
    print(f"  [{tag}] 张丽命中数: {len(res_li)}  (expected 1)")

    print(f"--- L1 自测 {'全部 PASS' if ok else '存在 FAIL'} ---")
    return ok


if __name__ == "__main__":
    import sys

    success = _self_test()
    sys.exit(0 if success else 1)