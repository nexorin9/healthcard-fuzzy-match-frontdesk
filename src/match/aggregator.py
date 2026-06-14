"""匹配结果合并/排序/置信度分级.

按 L1 → L2 → L3 顺序调用各级匹配器,合并去重(同 pid 仅保留最高分),
按等级+分数排序并选取 top_match;若 L1 命中则短路(不再走 L2/L3),
用于前台/自助机端的『主索引边角化解』实时决策。

设计原则
--------
1. **L1 短路**  身份证号精确匹配 (score=1.0) 是最强信号;
   一旦命中直接返回,避免 L2/L3 的低分候选污染『已建档』决策。
2. **去重优先**  同一 pid 在多级都可能命中(尤其 L3 召回面广),
   去重时按 (level 优先, score 次之) 取最强候选,避免 L3 弱候选
   覆盖 L2 强候选。
3. **决策透明**  每次返回都附带 stats_dict (各 level 命中数、耗时、
   决策分支、short_circuit 等),便于后续 audit / report 模块做台账
   与整改清单,符合『中式台账』习惯。
4. **零 LLM 主路径**  本模块纯规则 + 列表/字典,适合前台毫秒级响应。

公开 API
--------
- :func:`aggregate_matches`        主入口
- :class:`AggregateResult`         结果封装 (top_match / candidates / stats)
- :func:`_dedupe_by_pid`            内部:同 pid 去重 (暴露便于测试)
- :func:`_rank_by_level_and_score`  内部:排序 (暴露便于测试)
- :func:`_build_stats`              内部:统计 (暴露便于测试)

使用样例
--------
>>> from src.empi.schema import PatientRecord
>>> from src.empi.store import EMPIStore
>>> from src.match.aggregator import aggregate_matches
>>> store = EMPIStore(); store.insert_many([...])
>>> result = aggregate_matches(input_record, store)
>>> result.top_match.level        # MatchLevel.L1_EXACT
>>> result.candidates[0].score    # 1.0
>>> result.stats["decision"]      # 'l1_short_circuit'
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .level1 import match_level1
from .level2 import match_level2
from .level3 import match_level3
from src.empi.schema import (
    MatchCandidate,
    MatchLevel,
)


# ---- 等级优先级:数值越小越强 ---------------------------------------------
# L1(身份证号精确) > L2(拼音+日期+性别强匹配) > L3(模糊加权)
# 用于排序与『同 pid 取最强候选』
_LEVEL_PRIORITY: Dict[MatchLevel, int] = {
    MatchLevel.L1_EXACT: 1,
    MatchLevel.L2_STRONG: 2,
    MatchLevel.L3_FUZZY: 3,
}


@dataclass
class AggregateResult:
    """聚合匹配结果。

    Attributes:
        top_match:    评分最高且等级最高者;若全无命中则为 None。
        candidates:   去重 + 排序后的所有候选(可能含 L2/L3 弱候选,
                      供前台『找到 X 个相近档案,请人工二次确认』展示)。
        stats:        决策统计 dict,含:
                      - decision:    l1_short_circuit / l2_only / l3_only /
                                     no_hit / error
                      - l1_count / l2_count / l3_count: 各级命中数(去重前)
                      - total_count:                   去重后总数
                      - elapsed_ms:                    总耗时(毫秒)
                      - l1_elapsed_ms / l2_elapsed_ms / l3_elapsed_ms
                      - input_pid:                     输入记录 pid
                      - input_name:                    输入姓名(便于审计)
                      - short_circuit:                 bool, 是否 L1 短路
    """

    top_match: Optional[MatchCandidate]
    candidates: List[MatchCandidate]
    stats: Dict[str, Any] = field(default_factory=dict)

    def has_match(self) -> bool:
        """是否有任何命中(top_match 不为空)。"""
        return self.top_match is not None

    def levels_summary(self) -> Dict[str, int]:
        """返回各级命中数(top_match 命中等级 → 1,其余候选按等级分桶)。"""
        out: Dict[str, int] = {"L1": 0, "L2": 0, "L3": 0}
        for c in self.candidates:
            key = c.level.value if isinstance(c.level, MatchLevel) else str(c.level)
            if key not in out:
                out[key] = 0
            out[key] += 1
        return out

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict(便于 JSON 落盘/报告输出)。"""
        return {
            "top_match": None
            if self.top_match is None
            else {
                "pid": self.top_match.patient.pid,
                "name": self.top_match.patient.name,
                "score": round(self.top_match.score, 4),
                "level": (
                    self.top_match.level.value
                    if isinstance(self.top_match.level, MatchLevel)
                    else str(self.top_match.level)
                ),
                "reasons": list(self.top_match.reasons),
            },
            "candidate_count": len(self.candidates),
            "levels_summary": self.levels_summary(),
            "stats": dict(self.stats),
        }


# ---- 内部工具函数 ----------------------------------------------------------
def _candidate_sort_key(c: MatchCandidate):
    """统一排序 key: (level 优先级升序, score 降序, pid 升序)。

    - level 优先级: L1=1 < L2=2 < L3=3(越小越靠前)
    - score 高优先
    - pid 作为兜底稳定排序,避免同分抖动
    """
    level_pri = _LEVEL_PRIORITY.get(c.level, 99)
    pid_sort = str(c.patient.pid)
    return (level_pri, -float(c.score), pid_sort)


def _dedupe_by_pid(candidates: List[MatchCandidate]) -> List[MatchCandidate]:
    """同 pid 去重,保留等级最高+分数最高者。

    实现要点:
    - 用 dict 累积每个 pid 的『当前最佳候选』。
    - 比较时先看 level 优先级,再看 score;score 差值极小(<=1e-9)
      时不做替换以避免浮点漂移导致替换。
    - 返回新列表,不修改入参。
    """
    best_by_pid: Dict[str, MatchCandidate] = {}
    for c in candidates:
        pid = str(c.patient.pid)
        cur = best_by_pid.get(pid)
        if cur is None:
            best_by_pid[pid] = c
            continue
        # 比较:level 优先级小者更优;同 level 时 score 高者更优
        cur_pri = _LEVEL_PRIORITY.get(cur.level, 99)
        new_pri = _LEVEL_PRIORITY.get(c.level, 99)
        if new_pri < cur_pri:
            best_by_pid[pid] = c
        elif new_pri == cur_pri and c.score > cur.score + 1e-9:
            best_by_pid[pid] = c
    return list(best_by_pid.values())


def _rank_by_level_and_score(
    candidates: List[MatchCandidate],
) -> List[MatchCandidate]:
    """按 (level 优先级升序, score 降序, pid 升序) 排序。

    返回新列表;入参保持不变。
    """
    return sorted(candidates, key=_candidate_sort_key)


def _build_stats(
    *,
    input_record,
    l1_candidates: List[MatchCandidate],
    l2_candidates: List[MatchCandidate],
    l3_candidates: List[MatchCandidate],
    final_candidates: List[MatchCandidate],
    l1_elapsed_ms: float,
    l2_elapsed_ms: float,
    l3_elapsed_ms: float,
    total_elapsed_ms: float,
    short_circuit: bool,
    decision: str,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """构造聚合结果 stats_dict。"""
    input_pid = ""
    input_name = ""
    try:
        if input_record is not None:
            input_pid = str(getattr(input_record, "pid", "") or "")
            input_name = str(getattr(input_record, "name", "") or "")
    except Exception:  # noqa: BLE001 - 防御性兜底,不让 stats 构造炸流程
        pass
    stats: Dict[str, Any] = {
        "decision": decision,
        "l1_count": len(l1_candidates),
        "l2_count": len(l2_candidates),
        "l3_count": len(l3_candidates),
        "total_count": len(final_candidates),
        "l1_elapsed_ms": round(l1_elapsed_ms, 3),
        "l2_elapsed_ms": round(l2_elapsed_ms, 3),
        "l3_elapsed_ms": round(l3_elapsed_ms, 3),
        "elapsed_ms": round(total_elapsed_ms, 3),
        "short_circuit": bool(short_circuit),
        "input_pid": input_pid,
        "input_name": input_name,
    }
    if error is not None:
        stats["error"] = error
    return stats


# ---- 主入口 ----------------------------------------------------------------
def aggregate_matches(
    input_record,
    store,
    *,
    run_l1: bool = True,
    run_l2: bool = True,
    run_l3: bool = True,
    l2_fuzzy: bool = True,
    l2_limit: int = 200,
    l3_top_k: int = 5,
    l3_threshold: float = 0.55,
    l3_limit: int = 500,
    short_circuit_on_l1: bool = True,
) -> AggregateResult:
    """聚合 L1/L2/L3 匹配结果。

    Args:
        input_record:         待匹配的患者记录 (:class:`PatientRecord`)。
                              None/非法时返回零命中结果,不抛错。
        store:                :class:`EMPIStore` 实例或同等接口
                              (需有 ``query_by_id_card`` / ``query_by_pinyin``)。
        run_l1/run_l2/run_l3: 是否启用各级匹配(默认全开)。
        l2_fuzzy:             L2 粗筛是否模糊匹配(传给 ``match_level2``)。
        l2_limit:             L2 粗筛候选上限。
        l3_top_k:             L3 返回候选上限(单 level 内)。
        l3_threshold:         L3 分数阈值。
        l3_limit:             L3 粗筛候选上限。
        short_circuit_on_l1:  L1 命中时是否直接返回(跳过 L2/L3)。

    Returns:
        :class:`AggregateResult`,含 ``top_match`` / ``candidates`` / ``stats``。

    决策分支(写入 stats["decision"]):
        - ``l1_short_circuit``   L1 命中且启用短路
        - ``l1_only``            L1 命中但未启用短路(仍合并后续级)
        - ``l2_strong``          仅 L2 命中(无 L1,有 L2)
        - ``l2_plus_l3``         L2 + L3 合并命中(无 L1)
        - ``l3_fuzzy_only``      仅 L3 命中
        - ``no_hit``             全部无命中
        - ``error``              调用过程抛错被吞掉(见 stats["error"])
    """
    started = time.perf_counter()
    l1_cands: List[MatchCandidate] = []
    l2_cands: List[MatchCandidate] = []
    l3_cands: List[MatchCandidate] = []
    short_circuit = False
    decision = "no_hit"
    error_msg: Optional[str] = None

    l1_elapsed = 0.0
    l2_elapsed = 0.0
    l3_elapsed = 0.0

    try:
        # L1
        if run_l1:
            t0 = time.perf_counter()
            l1_cands = match_level1(input_record, store)
            l1_elapsed = (time.perf_counter() - t0) * 1000.0
            if l1_cands and short_circuit_on_l1:
                short_circuit = True
                decision = "l1_short_circuit"

        # L2(除非 L1 短路)
        if run_l2 and not short_circuit:
            t0 = time.perf_counter()
            l2_cands = match_level2(
                input_record, store, fuzzy=l2_fuzzy, limit=l2_limit
            )
            l2_elapsed = (time.perf_counter() - t0) * 1000.0

        # L3(除非 L1 短路)
        if run_l3 and not short_circuit:
            t0 = time.perf_counter()
            l3_cands = match_level3(
                input_record,
                store,
                top_k=l3_top_k,
                score_threshold=l3_threshold,
                limit=l3_limit,
            )
            l3_elapsed = (time.perf_counter() - t0) * 1000.0

        # 合并去重 + 排序
        merged = list(l1_cands) + list(l2_cands) + list(l3_cands)
        deduped = _dedupe_by_pid(merged)
        ranked = _rank_by_level_and_score(deduped)

        # top_match = 排序后第一条(若非空)
        top = ranked[0] if ranked else None

        # 决策分支
        if short_circuit:
            decision = "l1_short_circuit"
        elif l1_cands and not short_circuit:
            decision = "l1_only"
        elif l2_cands and l3_cands:
            decision = "l2_plus_l3"
        elif l2_cands:
            decision = "l2_strong"
        elif l3_cands:
            decision = "l3_fuzzy_only"
        else:
            decision = "no_hit"
    except Exception as exc:  # noqa: BLE001 - 任何抛错都吞掉,转 stats
        error_msg = f"{type(exc).__name__}: {exc}"
        decision = "error"
        ranked = []
        top = None

    total_elapsed = (time.perf_counter() - started) * 1000.0
    stats = _build_stats(
        input_record=input_record,
        l1_candidates=l1_cands,
        l2_candidates=l2_cands,
        l3_candidates=l3_cands,
        final_candidates=ranked,
        l1_elapsed_ms=l1_elapsed,
        l2_elapsed_ms=l2_elapsed,
        l3_elapsed_ms=l3_elapsed,
        total_elapsed_ms=total_elapsed,
        short_circuit=short_circuit,
        decision=decision,
        error=error_msg,
    )
    return AggregateResult(top_match=top, candidates=ranked, stats=stats)


# ---- 自测 ------------------------------------------------------------------
def _self_test() -> int:
    """运行自测,返回通过 case 数(用于进度记录)。"""
    import uuid
    from datetime import date, datetime, timezone
    from src.empi.schema import PatientRecord
    from src.empi.store import EMPIStore

    passed = 0
    total = 0

    def _record(name: str, id_card: str, birth: date, gender: str,
                pinyin=None, initials=None, source="test_hospital",
                linked_pid=None, is_active=True) -> PatientRecord:
        return PatientRecord(
            pid=str(uuid.uuid4()),
            id_card=id_card,
            name=name,
            name_pinyin=pinyin or [],
            name_initials=initials or "",
            birth_date=birth,
            gender=gender,
            phone=None,
            source_system=source,
            created_at=datetime.now(tz=timezone.utc),
            is_active=is_active,
            linked_pid=linked_pid,
        )

    # ---- 工具函数纯测 --------------------------------------------------------
    total += 1
    try:
        a = MatchCandidate(patient=_record("A", "110105199001011232",
                                            date(1990, 1, 1), "M"),
                           score=0.55, level=MatchLevel.L3_FUZZY,
                           reasons=["x"])
        b = MatchCandidate(patient=a.patient, score=0.95,
                           level=MatchLevel.L2_STRONG, reasons=["y"])
        dedup = _dedupe_by_pid([a, b])
        assert len(dedup) == 1
        assert dedup[0].level == MatchLevel.L2_STRONG
        assert dedup[0].score == 0.95
        passed += 1
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] _dedupe_by_pid 基本去重: {e}")

    total += 1
    try:
        a = MatchCandidate(patient=_record("A", "110105199001011232",
                                            date(1990, 1, 1), "M"),
                           score=0.61, level=MatchLevel.L3_FUZZY,
                           reasons=["x"])
        b = MatchCandidate(patient=a.patient, score=1.0,
                           level=MatchLevel.L1_EXACT, reasons=["y"])
        rank = _rank_by_level_and_score([a, b])
        assert rank[0].level == MatchLevel.L1_EXACT
        passed += 1
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] _rank_by_level_and_score L1>L3: {e}")

    total += 1
    try:
        # 同 L3,分数高者优先
        a = MatchCandidate(patient=_record("A", "110105199001011232",
                                            date(1990, 1, 1), "M"),
                           score=0.50, level=MatchLevel.L3_FUZZY,
                           reasons=["x"])
        b = MatchCandidate(patient=_record("B", "110105199101011248",
                                            date(1991, 1, 1), "F"),
                           score=0.60, level=MatchLevel.L3_FUZZY,
                           reasons=["y"])
        rank = _rank_by_level_and_score([a, b])
        assert rank[0].score == 0.60
        passed += 1
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] _rank_by_level_and_score score desc: {e}")

    # ---- 端到端:用 EMPIStore 真表跑场景 ---------------------------------------
    # 场景 1: L1 命中 → 短路
    total += 1
    try:
        store = EMPIStore()
        rec_a = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                        pinyin=["wang", "xiao", "ming"], initials="wxm")
        rec_b = _record("王小明", "110105199001011240", date(1991, 5, 5), "F",
                        pinyin=["wang", "xiao", "ming"], initials="wxm")
        rec_c = _record("张三", "110105198501011234", date(1985, 1, 1), "M",
                        pinyin=["zhang", "san"], initials="zs")
        store.insert_many([rec_a, rec_b, rec_c])
        inp = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        result = aggregate_matches(inp, store)
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L1_EXACT
        assert result.top_match.score == 1.0
        assert result.stats["decision"] == "l1_short_circuit"
        assert result.stats["short_circuit"] is True
        assert result.stats["l2_count"] == 0  # 短路不应调 L2
        assert result.stats["l3_count"] == 0
        assert len(result.candidates) == 1
        passed += 1
        print("[OK]   场景1 L1 命中短路")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景1 L1 命中短路: {e}")

    # 场景 2: 仅 L2 命中(拼音+生日+性别全中)
    total += 1
    try:
        store = EMPIStore()
        rec = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        store.insert_many([rec])
        # 身份证号故意缺失 + 姓名拼音相同 + 生日性别相同
        inp = _record("王小明", None, date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        result = aggregate_matches(inp, store)
        assert result.stats["decision"] in ("l2_strong", "l2_plus_l3")
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L2_STRONG
        assert result.top_match.score >= 0.85
        # L1 因 id_card 缺失应跳过
        assert result.stats["l1_count"] == 0
        passed += 1
        print(f"[OK]   场景2 L2 命中(decision={result.stats['decision']})")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景2 L2 命中: {e}")

    # 场景 3: 仅 L3 命中(姓名同音不同字,生日性别都缺)
    total += 1
    try:
        store = EMPIStore()
        rec = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        store.insert_many([rec])
        # 身份证缺失 + 拼音同音异写(王晓铭)+ 生日性别都缺失
        inp = _record("王晓铭", None, None, "",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        result = aggregate_matches(inp, store)
        # L3 应召回
        assert result.stats["l3_count"] >= 1, (
            f"L3 未召回(decision={result.stats['decision']})"
        )
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L3_FUZZY
        passed += 1
        print(f"[OK]   场景3 L3 命中(decision={result.stats['decision']})")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景3 L3 命中: {e}")

    # 场景 4: 零命中(姓名完全无关 + 身份证缺失)
    total += 1
    try:
        store = EMPIStore()
        rec = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        store.insert_many([rec])
        inp = _record("李华", None, date(1995, 6, 6), "F",
                      pinyin=["li", "hua"], initials="lh")
        result = aggregate_matches(inp, store)
        assert result.top_match is None
        assert len(result.candidates) == 0
        assert result.stats["decision"] == "no_hit"
        passed += 1
        print("[OK]   场景4 零命中")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景4 零命中: {e}")

    # 场景 5: L1 + L2 合并(同 pid 多级命中,去重保留最强)
    total += 1
    try:
        store = EMPIStore()
        rec = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        store.insert_many([rec])
        # 短电路关闭,应让 L1+L2/L3 都跑(但实际只有 L1 命中)
        inp = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        result = aggregate_matches(inp, store, short_circuit_on_l1=False)
        assert result.top_match is not None
        assert result.top_match.level == MatchLevel.L1_EXACT
        assert result.stats["short_circuit"] is False
        # 即使 L2/L3 也跑,合并去重后总数应==1
        assert len(result.candidates) == 1
        assert result.stats["decision"] == "l1_only"
        passed += 1
        print("[OK]   场景5 L1+L2 合并去重")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景5 L1+L2 合并去重: {e}")

    # 场景 6: 输入 None / 抛错容错
    total += 1
    try:
        store = EMPIStore()
        result = aggregate_matches(None, store)
        assert result.top_match is None
        assert result.stats["decision"] == "no_hit"
        passed += 1
        print("[OK]   场景6 输入 None 容错")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景6 输入 None 容错: {e}")

    # 场景 7: store 抛错 → 各级 match_* 自己 try/except 兜底,
    # aggregator 看到全空结果 → decision=no_hit;不抛错,不阻塞前台
    total += 1
    try:

        class _BoomStore:
            def query_by_id_card(self, *_a, **_kw):
                raise RuntimeError("boom")

            def query_by_pinyin(self, *_a, **_kw):
                raise RuntimeError("boom")

        result = aggregate_matches(
            _record("王小明", "110105199001011232",
                    date(1990, 1, 1), "M",
                    pinyin=["wang", "xiao", "ming"], initials="wxm"),
            _BoomStore(),
        )
        assert result.top_match is None
        assert result.candidates == []
        # 各级 match_* 自己 catch 抛错, aggregator 看不到 error
        assert result.stats["decision"] == "no_hit"
        assert result.stats.get("error") is None
        # 各 level count 应保持 0
        assert result.stats["l1_count"] == 0
        assert result.stats["l2_count"] == 0
        assert result.stats["l3_count"] == 0
        passed += 1
        print("[OK]   场景7 store 抛错 → 不阻塞前台(decision=no_hit)")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景7 store 抛错: {e}")

    # 场景 8: AggregateResult.to_dict / levels_summary / has_match
    total += 1
    try:
        rec = _record("王小明", "110105199001011232", date(1990, 1, 1), "M",
                      pinyin=["wang", "xiao", "ming"], initials="wxm")
        c1 = MatchCandidate(patient=rec, score=1.0,
                            level=MatchLevel.L1_EXACT, reasons=["x"])
        c2 = MatchCandidate(patient=rec, score=0.85,
                            level=MatchLevel.L2_STRONG, reasons=["y"])
        ar = AggregateResult(top_match=c1, candidates=[c1, c2],
                             stats={"decision": "l1_only"})
        assert ar.has_match() is True
        assert ar.levels_summary() == {"L1": 1, "L2": 1, "L3": 0}
        d = ar.to_dict()
        assert d["candidate_count"] == 2
        assert d["stats"]["decision"] == "l1_only"
        assert d["top_match"]["level"] == "L1"
        # 无 hit 的边界
        ar2 = AggregateResult(top_match=None, candidates=[], stats={})
        assert ar2.has_match() is False
        assert ar2.levels_summary() == {"L1": 0, "L2": 0, "L3": 0}
        passed += 1
        print("[OK]   场景8 AggregateResult 封装与序列化")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 场景8 AggregateResult: {e}")

    print(f"\n[aggregator self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    _self_test()
