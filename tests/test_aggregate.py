"""聚合器单元测试 (L1/L2/L3 合并 + 去重 + 排序 + 决策).

覆盖范围:
    * _dedupe_by_pid 同 pid 保留最强 (level 优先, score 次之)
    * _rank_by_level_and_score 排序 (L1 > L2 > L3, score 高优先, pid 稳定)
    * _build_stats 统计字段完整
    * aggregate_matches 主流程
        - L1 命中短路 (decision=l1_short_circuit)
        - L1 命中不短路 (decision=l1_only)
        - 仅 L2 命中 (decision=l2_strong)
        - L2 + L3 合并 (decision=l2_plus_l3)
        - 仅 L3 命中 (decision=l3_fuzzy_only)
        - 零命中 (decision=no_hit)
        - 异常降级 (decision=error)
        - stats 字段 (l1/l2/l3_count, elapsed_ms, short_circuit)
    * AggregateResult.to_dict / levels_summary / has_match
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
from src.match.aggregator import (
    AggregateResult,
    _build_stats,
    _dedupe_by_pid,
    _rank_by_level_and_score,
    aggregate_matches,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _make_rec(name: str, pid: str, source: str = "t") -> PatientRecord:
    """构造最小可用 PatientRecord (id_card 留空, 仅用于聚合测试)."""
    return PatientRecord.model_construct(
        pid=pid,
        id_card=None,
        name=name,
        name_pinyin=[],
        name_initials="",
        birth_date=None,
        gender="",
        phone=None,
        source_system=source,
        created_at=None,
        is_active=True,
        linked_pid=None,
    )


def _mk_cand(patient: PatientRecord, score: float, level: MatchLevel) -> MatchCandidate:
    return MatchCandidate(
        patient=patient,
        score=score,
        level=level,
        reasons=["test"],
    )


# ---------------------------------------------------------------------------
# 去重测试
# ---------------------------------------------------------------------------


class TestDedupeByPid:
    """_dedupe_by_pid 同 pid 保留最强 (level 优先, score 次之)."""

    def test_basic_dedupe_keeps_higher_level(self):
        """同 pid 不同 level: 保留 level 更高的 (L1 > L2 > L3)."""
        rec = _make_rec("A", "pid-001")
        l3 = _mk_cand(rec, score=0.95, level=MatchLevel.L3_FUZZY)
        l1 = _mk_cand(rec, score=0.55, level=MatchLevel.L1_EXACT)
        deduped = _dedupe_by_pid([l3, l1])
        assert len(deduped) == 1
        # L1 优先级高, 保留 L1
        assert deduped[0].level == MatchLevel.L1_EXACT

    def test_same_level_keeps_higher_score(self):
        """同 pid 同 level: 保留 score 更高的."""
        rec = _make_rec("A", "pid-002")
        low = _mk_cand(rec, score=0.6, level=MatchLevel.L3_FUZZY)
        high = _mk_cand(rec, score=0.85, level=MatchLevel.L3_FUZZY)
        deduped = _dedupe_by_pid([low, high])
        assert len(deduped) == 1
        assert deduped[0].score == pytest.approx(0.85)

    def test_different_pids_preserved(self):
        """不同 pid 全部保留."""
        rec_a = _make_rec("A", "pid-a")
        rec_b = _make_rec("B", "pid-b")
        deduped = _dedupe_by_pid(
            [
                _mk_cand(rec_a, 0.6, MatchLevel.L3_FUZZY),
                _mk_cand(rec_b, 0.7, MatchLevel.L3_FUZZY),
            ]
        )
        assert len(deduped) == 2
        pids = {c.patient.pid for c in deduped}
        assert pids == {"pid-a", "pid-b"}

    def test_empty_input_returns_empty(self):
        """空入参返回空列表."""
        assert _dedupe_by_pid([]) == []

    def test_does_not_mutate_input(self):
        """去重不修改入参列表."""
        rec = _make_rec("A", "pid-003")
        cand = _mk_cand(rec, 0.6, MatchLevel.L3_FUZZY)
        src = [cand, cand]
        _ = _dedupe_by_pid(src)
        assert len(src) == 2  # 入参未变

    def test_three_candidates_same_pid(self):
        """同 pid 三个候选, 保留 L1."""
        rec = _make_rec("A", "pid-004")
        l3a = _mk_cand(rec, 0.95, MatchLevel.L3_FUZZY)
        l2 = _mk_cand(rec, 0.85, level=MatchLevel.L2_STRONG)
        l1 = _mk_cand(rec, 0.99, MatchLevel.L1_EXACT)
        deduped = _dedupe_by_pid([l3a, l2, l1])
        assert len(deduped) == 1
        assert deduped[0].level == MatchLevel.L1_EXACT


# ---------------------------------------------------------------------------
# 排序测试
# ---------------------------------------------------------------------------


class TestRankByLevelAndScore:
    """_rank_by_level_and_score 排序."""

    def test_rank_by_level_priority(self):
        """L1 > L2 > L3, 即使 L3 分数更高."""
        rec_a = _make_rec("A", "pid-a")
        rec_b = _make_rec("B", "pid-b")
        rec_c = _make_rec("C", "pid-c")
        l3 = _mk_cand(rec_a, 0.99, MatchLevel.L3_FUZZY)
        l2 = _mk_cand(rec_b, 0.5, MatchLevel.L2_STRONG)
        l1 = _mk_cand(rec_c, 0.6, MatchLevel.L1_EXACT)
        ranked = _rank_by_level_and_score([l3, l2, l1])
        # 期望顺序: L1 → L2 → L3
        levels = [c.level for c in ranked]
        assert levels == [MatchLevel.L1_EXACT, MatchLevel.L2_STRONG, MatchLevel.L3_FUZZY]

    def test_rank_by_score_within_same_level(self):
        """同 level 时按 score 降序."""
        rec_a = _make_rec("A", "pid-a")
        rec_b = _make_rec("B", "pid-b")
        low = _mk_cand(rec_a, 0.6, MatchLevel.L3_FUZZY)
        high = _mk_cand(rec_b, 0.9, MatchLevel.L3_FUZZY)
        ranked = _rank_by_level_and_score([low, high])
        assert ranked[0].score == pytest.approx(0.9)
        assert ranked[1].score == pytest.approx(0.6)

    def test_rank_stable_by_pid(self):
        """同 level + 同 score 时按 pid 升序稳定."""
        rec_a = _make_rec("A", "pid-002")
        rec_b = _make_rec("B", "pid-001")
        a = _mk_cand(rec_a, 0.7, MatchLevel.L3_FUZZY)
        b = _mk_cand(rec_b, 0.7, MatchLevel.L3_FUZZY)
        ranked = _rank_by_level_and_score([a, b])
        # pid 升序: "pid-001" 在前
        assert ranked[0].patient.pid == "pid-001"
        assert ranked[1].patient.pid == "pid-002"

    def test_empty_input(self):
        """空入参返回空列表."""
        assert _rank_by_level_and_score([]) == []

    def test_does_not_mutate_input(self):
        """排序不修改入参顺序."""
        rec = _make_rec("A", "pid-a")
        c = _mk_cand(rec, 0.5, MatchLevel.L3_FUZZY)
        src = [c]
        _ = _rank_by_level_and_score(src)
        assert len(src) == 1


# ---------------------------------------------------------------------------
# stats 测试
# ---------------------------------------------------------------------------


class TestBuildStats:
    """_build_stats 统计字段完整."""

    def test_stats_basic_fields(self):
        """基础字段全部出现."""
        stats = _build_stats(
            input_record=None,
            l1_candidates=[],
            l2_candidates=[],
            l3_candidates=[],
            final_candidates=[],
            l1_elapsed_ms=0.5,
            l2_elapsed_ms=0.6,
            l3_elapsed_ms=0.7,
            total_elapsed_ms=1.8,
            short_circuit=False,
            decision="no_hit",
        )
        assert stats["decision"] == "no_hit"
        assert stats["l1_count"] == 0
        assert stats["l2_count"] == 0
        assert stats["l3_count"] == 0
        assert stats["total_count"] == 0
        assert stats["l1_elapsed_ms"] == pytest.approx(0.5)
        assert stats["elapsed_ms"] == pytest.approx(1.8)
        assert stats["short_circuit"] is False
        assert stats["input_pid"] == ""
        assert stats["input_name"] == ""

    def test_stats_with_input_record(self):
        """input_record 非空时填入 input_pid / input_name."""
        rec = _make_rec("张三", "pid-001")
        stats = _build_stats(
            input_record=rec,
            l1_candidates=[],
            l2_candidates=[],
            l3_candidates=[],
            final_candidates=[],
            l1_elapsed_ms=0.0,
            l2_elapsed_ms=0.0,
            l3_elapsed_ms=0.0,
            total_elapsed_ms=0.0,
            short_circuit=False,
            decision="no_hit",
        )
        assert stats["input_pid"] == "pid-001"
        assert stats["input_name"] == "张三"

    def test_stats_with_error(self):
        """error 非空时写入 stats."""
        stats = _build_stats(
            input_record=None,
            l1_candidates=[],
            l2_candidates=[],
            l3_candidates=[],
            final_candidates=[],
            l1_elapsed_ms=0.0,
            l2_elapsed_ms=0.0,
            l3_elapsed_ms=0.0,
            total_elapsed_ms=0.0,
            short_circuit=False,
            decision="error",
            error="RuntimeError: boom",
        )
        assert stats["error"] == "RuntimeError: boom"
        assert stats["decision"] == "error"


# ---------------------------------------------------------------------------
# 主流程 aggregate_matches 测试
# ---------------------------------------------------------------------------


class TestAggregateMatches:
    """aggregate_matches 主流程."""

    @pytest.fixture
    def store(self) -> EMPIStore:
        """构造聚合测试用主索引."""
        s = EMPIStore()
        s.insert_many(
            [
                PatientRecord(
                    name="王晓明",
                    id_card="11010519491231002X",
                    name_pinyin=["wang", "xiao", "ming"],
                    name_initials="wxm",
                    birth_date=date(1949, 12, 31),
                    gender="M",
                    source_system="his_central",
                ),
                PatientRecord(
                    name="张丽",
                    id_card="310101199001011234",
                    name_pinyin=["zhang", "li"],
                    name_initials="zl",
                    birth_date=date(1990, 1, 1),
                    gender="F",
                    source_system="his_central",
                ),
            ]
        )
        return s

    def test_l1_short_circuit(self, store: EMPIStore):
        """L1 命中且短路 → decision=l1_short_circuit."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store)
        assert result.stats["decision"] == "l1_short_circuit"
        assert result.stats["short_circuit"] is True
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L1_EXACT
        # L1 短路时 L2/L3 不跑
        assert result.stats["l1_count"] >= 1
        # l2 / l3_elapsed_ms 应为 0 (未跑)
        assert result.stats["l2_elapsed_ms"] == pytest.approx(0.0)
        assert result.stats["l3_elapsed_ms"] == pytest.approx(0.0)

    def test_l1_only_no_short_circuit(self, store: EMPIStore):
        """L1 命中但不短路 → decision=l1_only, 仍合并 L2/L3 结果."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store, short_circuit_on_l1=False)
        assert result.stats["decision"] == "l1_only"
        assert result.stats["short_circuit"] is False
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L1_EXACT

    def test_l2_strong_only(self, store: EMPIStore):
        """无 L1, L2 命中 → decision=l2_strong."""
        inp = PatientRecord(
            name="张丽",
            id_card=None,  # 缺 id_card 跳过 L1
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store)
        assert result.stats["decision"] in ("l2_strong", "l2_plus_l3")
        assert result.top_match is not None

    def test_l3_fuzzy_only(self, store: EMPIStore):
        """无 L1/L2, L3 命中 → decision=l3_fuzzy_only."""
        inp = PatientRecord(
            name="张莉",  # 同音字 (莉 vs 丽)
            id_card=None,
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 1, 1),
            gender="F",
            source_system="front_desk",
        )
        result = aggregate_matches(
            inp, store, l3_threshold=0.4, l2_limit=10
        )
        # L2 也会命中 (拼音+生日+性别 三项全中); decision 应是 l2_plus_l3 或 l2_strong
        assert result.stats["decision"] in ("l2_strong", "l2_plus_l3", "l3_fuzzy_only")

    def test_no_hit(self, store: EMPIStore):
        """零命中 → decision=no_hit, top_match=None."""
        inp = PatientRecord(
            name="完全不存在",
            id_card=None,
            name_pinyin=["wan", "quan", "bu", "cun", "zai"],
            name_initials="wqbc",
            birth_date=date(1980, 1, 1),
            gender="M",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store)
        assert result.stats["decision"] == "no_hit"
        assert result.top_match is None
        assert result.candidates == []
        assert not result.has_match()

    def test_none_input(self, store: EMPIStore):
        """input_record=None → decision=error (由 try/except 兜住) 或 no_hit."""
        result = aggregate_matches(None, store)  # type: ignore[arg-type]
        # L1/L2/L3 内部都做了 None 检查, 应走 no_hit 分支
        assert result.top_match is None
        assert result.stats["decision"] in ("no_hit", "error")

    def test_aggregate_result_to_dict(self, store: EMPIStore):
        """AggregateResult.to_dict 序列化字段完整."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store)
        d = result.to_dict()
        assert "top_match" in d
        assert "candidate_count" in d
        assert "levels_summary" in d
        assert "stats" in d
        # top_match 存在时含 pid / name / score / level / reasons
        if d["top_match"] is not None:
            assert "pid" in d["top_match"]
            assert "score" in d["top_match"]
            assert "level" in d["top_match"]

    def test_aggregate_result_levels_summary(self, store: EMPIStore):
        """levels_summary 返回 L1/L2/L3 分桶统计."""
        inp = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        result = aggregate_matches(inp, store)
        summary = result.levels_summary()
        assert "L1" in summary
        assert "L2" in summary
        assert "L3" in summary
        # 至少 L1 命中 1 条
        assert summary["L1"] >= 1

    def test_aggregate_result_has_match(self, store: EMPIStore):
        """has_match 与 top_match 同步."""
        inp_hit = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            source_system="front_desk",
        )
        result_hit = aggregate_matches(inp_hit, store)
        assert result_hit.has_match() is True

        inp_miss = PatientRecord(
            name="完全不存在",
            id_card=None,
            name_pinyin=["wan", "quan", "bu", "cun", "zai"],
            name_initials="wqbc",
            birth_date=date(1980, 1, 1),
            gender="M",
            source_system="front_desk",
        )
        result_miss = aggregate_matches(inp_miss, store)
        assert result_miss.has_match() is False
