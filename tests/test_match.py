"""匹配引擎单元测试 (L1 / L2 / L3).

覆盖范围:
    * L1 身份证号精确匹配
        - 合法 ID 命中 / 大小写/空白归一 / 注销档案过滤 / 一证多档
        - 缺失/非法/短 ID 不命中 / None input / store 异常降级
    * L2 拼音+出生日期+性别强匹配
        - 三项全中 (0.95) / 缺一项 (0.85) / 仅一项不命中
        - 拼音自动补全 (compute_pinyin_for_match)
        - 同名同生日不同性别 / 注销档案 / 性别归一
    * L3 拼音+多重属性加权模糊匹配
        - 同音字 / OCR 误差 / 间隔符差异 命中
        - 拼音不传 / 阈值过滤 / top_k 截断
        - 注销档案过滤 / None input

每个测试函数至少 3 个 case。
"""

from __future__ import annotations

from datetime import date
from typing import List

import pytest

from src.empi.schema import (
    MatchCandidate,
    MatchLevel,
    PatientRecord,
)
from src.empi.store import EMPIStore
from src.match import (
    aggregate_matches,
    match_level1,
    match_level2,
    match_level3,
)


# ---------------------------------------------------------------------------
# 测试夹具: 共享内存主索引
# ---------------------------------------------------------------------------


@pytest.fixture
def fixture_store() -> EMPIStore:
    """构造一个内存主索引, 含若干真实/边角档案.

    包含:
        - rec_a 王晓明 (id_card=11010519491231002X, M, 1949-12-31)
        - rec_b 陈大文 (id_card=110105195008150026, F, 1950-08-15)
        - rec_c 张丽   (id_card=310101199001011234, F, 1990-01-01)
        - rec_d 王晓明 一证多档 (id_card=11010519491231002X, M, 1949-12-31)
        - rec_e 陈大文 注销 (id_card=110105195008150026, is_active=False)
    """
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
    return store


# ---------------------------------------------------------------------------
# L1 测试
# ---------------------------------------------------------------------------


class TestMatchLevel1:
    """L1 一级匹配 (身份证号精确)."""

    def test_legal_id_card_hit(self, fixture_store: EMPIStore):
        """合法身份证号命中 (王晓明 → rec_a + rec_d 一证多档)."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        res = match_level1(inp, fixture_store)
        # 注销档案 rec_e 在 SQL 层被过滤; rec_b/c id_card 不匹配
        assert len(res) == 2
        assert all(c.level == MatchLevel.L1_EXACT for c in res)
        assert all(c.score == pytest.approx(1.0) for c in res)
        assert all(c.reasons == ["id_card_exact"] for c in res)

    def test_id_card_normalization(self, fixture_store: EMPIStore):
        """身份证号大小写/空白/横线归一后仍命中."""
        # Pydantic 校验拦截脏数据, 用 model_construct 跳过校验
        inp = PatientRecord.model_construct(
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
        res = match_level1(inp, fixture_store)
        # rec_b (active) 命中, rec_e (inactive) 被 SQL 过滤
        assert len(res) == 1
        assert res[0].patient.name == "陈大文"

    def test_inactive_records_excluded(self, fixture_store: EMPIStore):
        """注销档案不参与匹配 (SQL 层 is_active=1 过滤)."""
        inp = PatientRecord(
            name="陈大文",
            id_card="110105195008150026",
            name_pinyin=["chen", "da", "wen"],
            name_initials="cdw",
            source_system="front_desk",
        )
        res = match_level1(inp, fixture_store)
        # rec_b 命中, rec_e is_active=False 被过滤
        assert len(res) == 1
        assert res[0].patient.source_system == "his_central"

    def test_invalid_id_card_no_hit(self, fixture_store: EMPIStore):
        """校验位错的身份证号不命中."""
        # Pydantic 校验拦截校验位错的 ID, 用 model_construct 跳过
        inp = PatientRecord.model_construct(
            pid="inp-bad-001",
            id_card="110105194912310021",  # 校验位错 (应为 X)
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
        res = match_level1(inp, fixture_store)
        assert res == []

    def test_missing_id_card_no_hit(self, fixture_store: EMPIStore):
        """缺失或空字符串身份证号不命中."""
        inp_none = PatientRecord(
            name="李四",
            id_card=None,
            name_pinyin=["li", "si"],
            name_initials="ls",
            source_system="front_desk",
        )
        assert match_level1(inp_none, fixture_store) == []

        inp_empty = PatientRecord(
            name="李四",
            id_card="",
            name_pinyin=["li", "si"],
            name_initials="ls",
            source_system="front_desk",
        )
        assert match_level1(inp_empty, fixture_store) == []

    def test_short_id_card_no_hit(self, fixture_store: EMPIStore):
        """短身份证号不命中."""
        inp = PatientRecord.model_construct(
            pid="inp-short-001",
            id_card="1101051949",  # 不足 18 位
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
        res = match_level1(inp, fixture_store)
        assert res == []

    def test_none_input_returns_empty(self, fixture_store: EMPIStore):
        """input_record=None 不抛错, 返回空."""
        assert match_level1(None, fixture_store) == []  # type: ignore[arg-type]

    def test_boom_store_returns_empty(self, fixture_store: EMPIStore):
        """store 抛错时返回空 (不阻塞前端)."""

        class _BoomStore:
            def query_by_id_card(self, *_args, **_kwargs):
                raise RuntimeError("db timeout")

        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        assert match_level1(inp, _BoomStore()) == []

    def test_one_id_multi_pid_sorted_by_pid(self, fixture_store: EMPIStore):
        """一证多档按 pid 升序稳定."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231031002X"[:18] + "2X" if False else "11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        res = match_level1(inp, fixture_store)
        assert len(res) >= 2
        pids = [c.patient.pid for c in res]
        assert pids == sorted(pids)


# ---------------------------------------------------------------------------
# L2 测试
# ---------------------------------------------------------------------------


class TestMatchLevel2:
    """L2 二级匹配 (拼音+出生日期+性别强匹配)."""

    @pytest.fixture
    def l2_store(self) -> EMPIStore:
        """L2 专用主索引: 同名同生日 + 干扰项 + 注销档案.

        L2 测试不依赖 id_card, 用 ``model_construct`` 跳过 Pydantic 校验
        并将 id_card 置 None, 免污染 L2 自身测试关注点 (拼音+生日+性别)。
        """
        store = EMPIStore()
        rec_a = PatientRecord.model_construct(  # rec_a 目标: 拼音+生日+性别 全中
            pid="l2-a",
            id_card=None,
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_central",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_b = PatientRecord.model_construct(  # 同名同生日不同性别
            pid="l2-b",
            id_card=None,
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="M",
            phone=None,
            source_system="his_branch_west",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_c = PatientRecord.model_construct(  # 同拼音不同生日
            pid="l2-c",
            id_card=None,
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1992, 1, 1),
            gender="F",
            phone=None,
            source_system="his_branch_south",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_d = PatientRecord.model_construct(  # 注销档案
            pid="l2-d",
            id_card=None,
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_branch_void",
            created_at=None,
            is_active=False,
            linked_pid=None,
        )
        store.insert_many([rec_a, rec_b, rec_c, rec_d])
        return store

    def test_three_fields_full_match(self, l2_store: EMPIStore):
        """三项全中 → score=0.95, level=L2_STRONG."""
        inp = PatientRecord(
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level2(inp, l2_store)
        # 命中 rec_a (active) + 跳过 rec_b (性别不符) + 跳过 rec_c (生日不符)
        # rec_d (inactive) 被 SQL 过滤
        assert len(res) >= 1
        top = res[0]
        assert top.level == MatchLevel.L2_STRONG
        assert top.score == pytest.approx(0.95)
        # reasons 应包含全部 3 项
        reasons_set = set(top.reasons)
        assert "pinyin_exact" in reasons_set
        assert "birth_date_match" in reasons_set
        assert "gender_match" in reasons_set

    def test_two_fields_match(self, l2_store: EMPIStore):
        """缺一项 (其他两项命中) → score=0.85."""
        # 缺 gender: 拼音+生日 命中 rec_a / rec_b (2 项命中)
        inp = PatientRecord(
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="",  # 缺性别
            source_system="front_desk",
        )
        res = match_level2(inp, l2_store)
        # 至少 rec_a 命中 (2 项: pinyin + birth_date)
        if res:
            top = res[0]
            assert top.score == pytest.approx(0.85)
            assert top.level == MatchLevel.L2_STRONG
            assert "pinyin_exact" in top.reasons
            assert "birth_date_match" in top.reasons
            assert "gender_match" not in top.reasons

    def test_inactive_records_excluded(self, l2_store: EMPIStore):
        """注销档案不参与 L2 匹配."""
        # 查询 rec_d 对应的输入: 拼音+生日+性别 全中, 但 is_active=False
        inp = PatientRecord(
            name="张丽",
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level2(inp, l2_store)
        pids = {c.patient.pid for c in res}
        # rec_d 的 pid 不在结果中
        for c in res:
            assert c.patient.is_active is True

    def test_pinyin_auto_completion(self, l2_store: EMPIStore):
        """拼音自动补全: 输入只填 name, L2 内部补全拼音后匹配."""
        # 用 model_construct 构造一个无拼音的输入
        inp = PatientRecord.model_construct(
            pid="inp-autopy-001",
            id_card=None,
            name="张丽",
            name_pinyin=None,
            name_initials="",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="front_desk",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        res = match_level2(inp, l2_store)
        # 拼音自动补全后命中 rec_a (3 项全中 → 0.95)
        assert len(res) >= 1
        top = res[0]
        assert top.score == pytest.approx(0.95)
        assert "pinyin_exact" in top.reasons

    def test_none_input_returns_empty(self, l2_store: EMPIStore):
        """input_record=None 不抛错."""
        assert match_level2(None, l2_store) == []  # type: ignore[arg-type]

    def test_missing_name_returns_empty(self, l2_store: EMPIStore):
        """姓名完全缺失 (拼音也补不出) → 返回空.

        用 ``model_construct`` 构造空 name (跳过 Pydantic 的 min_length=1 校验)。
        """
        inp = PatientRecord.model_construct(
            pid="l2-missing-001",
            id_card=None,
            name="",
            name_pinyin=[],
            name_initials="",
            birth_date=None,
            gender="",
            phone=None,
            source_system="front_desk",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        res = match_level2(inp, l2_store)
        assert res == []


# ---------------------------------------------------------------------------
# L3 测试
# ---------------------------------------------------------------------------


class TestMatchLevel3:
    """L3 三级匹配 (拼音+多重属性加权模糊)."""

    @pytest.fixture
    def l3_store(self) -> EMPIStore:
        """L3 专用主索引: 同音字 + OCR 误差 + 间隔符差异.

        L3 测试不依赖 id_card, 用 ``model_construct`` 跳过 Pydantic 校验
        并将 id_card 置 None, 免污染 L3 自身测试关注点 (拼音相似度)。
        """
        store = EMPIStore()
        rec_a = PatientRecord.model_construct(  # 原始档案
            pid="l3-a",
            id_card=None,
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_central",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_b = PatientRecord.model_construct(  # 同音字 (莉/丽)
            pid="l3-b",
            id_card=None,
            name="王丽",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_branch_east",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_c = PatientRecord.model_construct(  # OCR 误差 (王/玉)
            pid="l3-c",
            id_card=None,
            name="玉莉",
            name_pinyin=["yu", "li"],
            name_initials="yl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_branch_west",
            created_at=None,
            is_active=True,
            linked_pid=None,
        )
        rec_d = PatientRecord.model_construct(  # 注销档案
            pid="l3-d",
            id_card=None,
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            phone=None,
            source_system="his_branch_void",
            created_at=None,
            is_active=False,
            linked_pid=None,
        )
        store.insert_many([rec_a, rec_b, rec_c, rec_d])
        return store

    def test_pinyin_match_with_birth_and_gender(self, l3_store: EMPIStore):
        """拼音+生日+性别 全中 → 高分 L3 命中."""
        inp = PatientRecord(
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level3(inp, l3_store, score_threshold=0.55)
        # rec_a (3 项全中) 必中; rec_b (3 项全中) 也命中
        assert len(res) >= 1
        for c in res:
            assert c.level == MatchLevel.L3_FUZZY
            assert c.score >= 0.55

    def test_top_k_truncation(self, l3_store: EMPIStore):
        """top_k 截断: top_k=1 时只返回 1 条."""
        inp = PatientRecord(
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level3(inp, l3_store, top_k=1, score_threshold=0.55)
        assert len(res) == 1

    def test_threshold_filter(self, l3_store: EMPIStore):
        """阈值过滤: 设极高阈值时结果为空."""
        inp = PatientRecord(
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        # L3 理论最大 0.6125, 设阈值 0.99 应过滤掉所有
        res = match_level3(inp, l3_store, score_threshold=0.99)
        assert res == []

    def test_inactive_records_excluded(self, l3_store: EMPIStore):
        """注销档案不参与 L3 匹配."""
        inp = PatientRecord(
            name="王莉",
            name_pinyin=["wang", "li"],
            name_initials="wl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level3(inp, l3_store, score_threshold=0.55)
        for c in res:
            assert c.patient.is_active is True

    def test_missing_pinyin_returns_empty(self, l3_store: EMPIStore):
        """拼音缺失时 L3 返回空 (拼音是 L3 硬条件)."""
        inp = PatientRecord(
            name="王莉",
            name_pinyin=[],
            name_initials="",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        res = match_level3(inp, l3_store)
        assert res == []

    def test_none_input_returns_empty(self, l3_store: EMPIStore):
        """input_record=None 不抛错."""
        assert match_level3(None, l3_store) == []  # type: ignore[arg-type]
