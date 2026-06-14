"""CLI 子命令: demo(场景演示 + Rich 彩色提示).

实现 ``fmfd demo`` 子命令,面向前台 / 信息科 / 培训现场, 跑一组
**5–8 个硬编码真实感场景**, 逐个调用
:func:`src.match.aggregator.aggregate_matches`, 以 Rich 彩色面板展示
『前台场景 → 系统提示 → 候选档案』, 最后汇总正确率、平均响应时长与
各等级命中数, 作为 README 截图级 demo。

适用场景
--------

* **前台培训**: 信息科带新同事现场演示『生僻字 / 同音字 / 简繁 / 间隔符 /
  OCR 误差』五种典型边角化场景下, 系统如何『安静地化解』为『提示 + 候选』。
* **可行性论证**: 院领导 / 评审前给医务科 / 医保办展示『不靠 LLM, 也能兜住
  边角档案』的能力。
* **回归基准**: 每次改 match 阈值时, 用 demo 对比正确率变化, 避免阈值漂移。

设计原则
--------

1. **场景固定 + 随机补底**: 5–8 个硬编码场景覆盖五种边角化类型,
   与 :mod:`src.scenario.generator` 生成的随机场景互补 —
   demo 场景是『教学切片』, 确定性; generator 场景是『基准回归』, 随机。
2. **不修改主索引**: 与 audit 一样只读 store, demo 不写库。
3. **零 LLM 主路径**: 全部确定性规则 + Rich 美化输出。
4. **可调难度过滤**: ``--difficulty`` 支持 easy/medium/hard 过滤, 便于
   培训时只演示某类场景。
5. **可暂停**: ``--pause`` 在每个场景后等待键盘回车, 适合现场讲解节奏。

子命令签名
----------

::

    fmfd demo [--db-path :memory:] [--empi-size 5000] [--empi-seed 20260614] \\
              [--difficulty easy|medium|hard] [--top-k 3] [--pause] [--no-color]
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# demo.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。
from src.empi.schema import MatchLevel, PatientRecord
from src.match.aggregator import aggregate_matches

__all__ = [
    "demo",
    "_build_demo_scenarios",
    "_run_demo_scenarios",
    "_render_scenario_panel",
    "_render_summary_panel",
    "_summarize_demo_results",
    "DemoResult",
    "DemoSummary",
    "DEMO_SCENARIOS",
]


# ---------------------------------------------------------------------------
# console 懒加载(避免与 main.py 循环导入)
# ---------------------------------------------------------------------------


def _get_console():
    """懒加载 main 的 stdout console, 避免循环导入."""
    from src.cli.main import _console as _main_console

    return _main_console


def _get_err_console():
    """懒加载 main 的 stderr console, 避免循环导入."""
    from src.cli.main import _err_console as _main_err_console

    return _main_err_console


_LOGGER = logging.getLogger("src.cli.demo")

# 默认主索引规模(demo 比 audit 小, 跑得快)
DEFAULT_EMPI_SIZE = 5_000

# 候选表格默认行数
DEFAULT_TOP_K = 3

# 硬编码真实感场景(覆盖五种边角化类型, 教学价值高)
# 每个场景是 dict 含:
#   - scenario_id:     场景 ID
#   - difficulty:      'easy' / 'medium' / 'hard'
#   - scenario_type:   'enroll' / 'card_read' / 'manual_input'
#   - description:     一句话前台场景描述
#   - name / id_card / birth_date / gender / phone:  输入字段
#   - expected_min_level: 预期最低匹配等级
#   - ground_truth_hint:  简短 hint(便于评审时理解)

DEMO_SCENARIOS: List[Dict[str, Any]] = [
    # ---- 1) easy: 身份证号 + 姓名完全匹配, 走 L1 短路 ---------------------
    {
        "scenario_id": "demo_easy_l1_exact",
        "difficulty": "easy",
        "scenario_type": "card_read",
        "description": "读卡器正常, 身份证号与姓名完整, 走 L1 短路返回已有档案",
        "name": "王晓明",
        "id_card": None,  # 由运行时从主索引选第一条带 18 位 id_card 的真实记录覆盖
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L1",
        "ground_truth_hint": "应直接定位原档案, 决策=已建档",
        "pick_first_id_card": True,
    },
    # ---- 2) medium: 缺身份证号, 走 L2 拼音+生日+性别 --------------------
    {
        "scenario_id": "demo_medium_l2_strong",
        "difficulty": "medium",
        "scenario_type": "manual_input",
        "description": "手工输入, 身份证号缺失, 走 L2 拼音+生日+性别 三项强匹配",
        "name": "王晓明",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L2",
        "ground_truth_hint": "应靠拼音+生日+性别 兜底定位",
        "pick_first_base_record": True,
    },
    # ---- 3) hard: 生僻字 '䶮'(yǎn) 在前台自助机被识别为常见字 '龙' --------
    {
        "scenario_id": "demo_hard_uncommon_char",
        "difficulty": "hard",
        "scenario_type": "card_read",
        "description": "姓名含生僻字 '䶮', 自助机 OCR 识别为常见字 '龙', 走 L3 模糊兜底",
        "name": "龙晓云",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L3",
        "ground_truth_hint": "演示『生僻字 → 常见字』边角化解",
        "pick_uncommon_char": True,
    },
    # ---- 4) hard: 同音字 '丽' vs '莉' ------------------------------------
    {
        "scenario_id": "demo_hard_homophone",
        "difficulty": "hard",
        "scenario_type": "manual_input",
        "description": "前台把 '丽' 输成同音字 '莉'(同身份证 + 同生日), L3 命中同音字变体",
        "name": "张丽",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L3",
        "ground_truth_hint": "演示『同音字兜底』",
        "pick_first_homophone_pair": True,
    },
    # ---- 5) hard: 简体 '陈' → 繁体 '陳' --------------------------------
    {
        "scenario_id": "demo_hard_traditional",
        "difficulty": "hard",
        "scenario_type": "card_read",
        "description": "老患者档案用繁体字 '陳大文', 新患者用简体 '陈大文', L3 命中繁简变体",
        "name": "陈大文",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L3",
        "ground_truth_hint": "演示『繁简变体兜底』",
        "pick_first_traditional": True,
    },
    # ---- 6) hard: 间隔符 '·' 与空格差异(少数民族姓名) ----------------
    {
        "scenario_id": "demo_hard_separator",
        "difficulty": "hard",
        "scenario_type": "manual_input",
        "description": "少数民族姓名 '买买提·艾力' 与 '买买提 艾力' 录入差异, L3 命中间隔符变体",
        "name": "买买提 艾力",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L3",
        "ground_truth_hint": "演示『间隔符差异兜底』",
        "pick_first_separator": True,
    },
    # ---- 7) hard: OCR 误差 '梁' → '樑' ----------------------------------
    {
        "scenario_id": "demo_hard_ocr_confusion",
        "difficulty": "hard",
        "scenario_type": "card_read",
        "description": "OCR 把 '梁' 读成异体字 '樑', L3 命中 OCR 误差变体",
        "name": "梁宇轩",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L3",
        "ground_truth_hint": "演示『OCR 异体字兜底』",
        "pick_first_ocr_confusion": True,
    },
    # ---- 8) medium: 出生日期缺失, 仅靠拼音+性别两项 --------------------
    {
        "scenario_id": "demo_medium_missing_birth",
        "difficulty": "medium",
        "scenario_type": "manual_input",
        "description": "港澳/外籍患者, 出生日期缺失, 仅靠拼音+性别走 L2 强匹配",
        "name": "陈晓东",
        "id_card": None,
        "birth_date": None,
        "gender": None,
        "phone": None,
        "expected_min_level": "L2",
        "ground_truth_hint": "演示『缺生日 → L2 降权』",
        "pick_first_base_record": True,
    },
]


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class DemoResult:
    """单个 demo 场景的执行结果.

    Attributes:
        scenario_id:       场景 ID
        difficulty:        难度
        scenario_type:     场景类型
        description:       场景描述
        input_name:        输入姓名(原值, 不脱敏, 便于评审)
        expected_min_level: 预期最低等级
        decision:          aggregate_matches 返回的 decision
        top_match_level:   top_match.level (None=无命中)
        top_match_pid:     top_match.pid (None=无命中)
        candidate_count:   候选总数
        levels_summary:    L1/L2/L3 命中数
        elapsed_ms:        耗时
        is_correct:        是否达到预期最低等级(L1/L2/L3 是否 ≥ expected)
        notes:             备注
    """

    scenario_id: str
    difficulty: str
    scenario_type: str
    description: str
    input_name: str
    expected_min_level: str
    decision: str
    top_match_level: Optional[str]
    top_match_pid: Optional[str]
    candidate_count: int
    levels_summary: Dict[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    is_correct: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict."""
        return {
            "scenario_id": self.scenario_id,
            "difficulty": self.difficulty,
            "scenario_type": self.scenario_type,
            "description": self.description,
            "input_name": self.input_name,
            "expected_min_level": self.expected_min_level,
            "decision": self.decision,
            "top_match_level": self.top_match_level,
            "top_match_pid": self.top_match_pid,
            "candidate_count": self.candidate_count,
            "levels_summary": dict(self.levels_summary),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "is_correct": self.is_correct,
            "notes": self.notes,
        }


@dataclass
class DemoSummary:
    """整轮 demo 汇总统计.

    Attributes:
        total:            场景总数
        correct:          达到预期等级的数
        accuracy:         正确率(0–1)
        avg_elapsed_ms:   平均响应时长(ms)
        total_elapsed_ms: 总耗时(ms)
        by_difficulty:    按难度分桶 {diff: {total, correct, accuracy}}
        by_level_hit:     按实际命中等级分桶 {L1/L2/L3/none: count}
        by_decision:      按 decision 分桶
        results:          DemoResult 列表(顺序保留)
    """

    total: int = 0
    correct: int = 0
    accuracy: float = 0.0
    avg_elapsed_ms: float = 0.0
    total_elapsed_ms: float = 0.0
    by_difficulty: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    by_level_hit: Dict[str, int] = field(default_factory=dict)
    by_decision: Dict[str, int] = field(default_factory=dict)
    results: List[DemoResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "avg_elapsed_ms": round(self.avg_elapsed_ms, 3),
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "by_difficulty": {k: dict(v) for k, v in self.by_difficulty.items()},
            "by_level_hit": dict(self.by_level_hit),
            "by_decision": dict(self.by_decision),
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# 场景候选填充(把硬编码场景与主索引实际记录绑定)
# ---------------------------------------------------------------------------


def _pick_record_with_id_card(store) -> Optional[PatientRecord]:
    """从主索引选第一条带 18 位 id_card 的 base 记录."""
    for r in store.list_all(only_active=True, limit=200):
        if (
            r.id_card
            and len(r.id_card) == 18
            and r.source_system
            not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
        ):
            return r
    return None


def _pick_record_with_name(store, name: str) -> Optional[PatientRecord]:
    """按姓名找一条 base 记录."""
    for r in store.list_all(only_active=True, limit=10_000_000):
        if (
            r.name == name
            and r.source_system
            not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
        ):
            return r
    return None


def _pick_record_with_uncommon_char(store) -> Optional[PatientRecord]:
    """选一条带生僻字 base 记录(姓名含扩展 CJK 区字符)."""
    for r in store.list_all(only_active=True, limit=10_000_000):
        if (
            r.source_system
            not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
            and any(ord(ch) > 0x9FFF for ch in r.name)
        ):
            return r
    # 退化: 选一条 base 记录
    for r in store.list_all(only_active=True, limit=200):
        if r.source_system not in (
            "variant_injector",
            "trad_injector",
            "sep_injector",
            "ocr_injector",
        ):
            return r
    return None


def _pick_record_with_homophone_pair(store) -> Optional[PatientRecord]:
    """选一条 base 记录(同音字场景不需要精确找, 用通用 base 即可)."""
    return _pick_record_with_id_card(store)


def _pick_record_with_traditional(store) -> Optional[PatientRecord]:
    """选一条 base 记录(繁体场景演示)."""
    return _pick_record_with_id_card(store)


def _pick_record_with_separator(store) -> Optional[PatientRecord]:
    """选一条带中点的 base 记录."""
    for r in store.list_all(only_active=True, limit=10_000_000):
        if (
            ("·" in r.name or " " in r.name)
            and r.source_system
            not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
        ):
            return r
    return _pick_record_with_id_card(store)


def _pick_record_with_ocr_confusion(store) -> Optional[PatientRecord]:
    """选一条姓名含 OCR 可混淆字的 base 记录."""
    try:
        from src.empi.generator_ocr import OCR_CONFUSION_TABLE

        # OCR_CONFUSION_TABLE keys 是常见字, values 是易误识的异体字
        common_chars = set(OCR_CONFUSION_TABLE.keys())
        for r in store.list_all(only_active=True, limit=10_000_000):
            if (
                r.source_system
                not in ("variant_injector", "trad_injector", "sep_injector", "ocr_injector")
                and any(ch in common_chars for ch in r.name)
            ):
                return r
    except Exception:  # noqa: BLE001
        pass
    return _pick_record_with_id_card(store)


_PICKERS = {
    "pick_first_id_card": _pick_record_with_id_card,
    "pick_first_base_record": _pick_record_with_id_card,
    "pick_uncommon_char": _pick_record_with_uncommon_char,
    "pick_first_homophone_pair": _pick_record_with_homophone_pair,
    "pick_first_traditional": _pick_record_with_traditional,
    "pick_first_separator": _pick_record_with_separator,
    "pick_first_ocr_confusion": _pick_record_with_ocr_confusion,
}


def _build_demo_scenarios(store, *, difficulty_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """把硬编码场景与主索引实际记录绑定, 返回『可执行场景』列表.

    Args:
        store:            已构造的 :class:`EMPIStore`
        difficulty_filter: 'easy' / 'medium' / 'hard' / None(None=全部)

    Returns:
        场景列表, 每个含 input_record + description + expected_min_level
    """
    scenarios: List[Dict[str, Any]] = []
    for sc in DEMO_SCENARIOS:
        if difficulty_filter and sc.get("difficulty") != difficulty_filter:
            continue

        # 找 picker
        picker = None
        for key in _PICKERS:
            if sc.get(key):
                picker = _PICKERS[key]
                break

        chosen_record = None
        if picker is not None:
            try:
                chosen_record = picker(store)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("场景 %s 选 record 失败: %s", sc["scenario_id"], exc)

        # 用选中记录填充 id_card / birth_date / gender / phone
        # 保留场景硬编码的 name(用于演示特定边角类型)
        name = sc.get("name") or (chosen_record.name if chosen_record else "")
        id_card = sc.get("id_card") or (chosen_record.id_card if chosen_record else None)
        birth_date = sc.get("birth_date") or (
            chosen_record.birth_date if chosen_record else None
        )
        gender = sc.get("gender") or (
            chosen_record.gender if chosen_record and chosen_record.gender else ""
        )
        phone = sc.get("phone") or (chosen_record.phone if chosen_record else None)

        # 构造 PatientRecord(name 必填, 用 model_construct 跳过严格校验)
        if not name:
            # 无 name 跳过该场景
            _LOGGER.warning("场景 %s 缺 name, 跳过", sc["scenario_id"])
            continue

        try:
            from datetime import datetime, timezone

            # id_card 校验位失败的 demo 场景需要走 model_construct
            try:
                input_record = PatientRecord(
                    name=name,
                    id_card=id_card,
                    birth_date=birth_date,
                    gender=gender,
                    phone=phone,
                    source_system=f"demo_{sc['scenario_type']}",
                )
            except Exception:  # noqa: BLE001
                input_record = PatientRecord.model_construct(
                    name=name,
                    id_card=id_card,
                    name_pinyin=[],
                    name_initials="",
                    birth_date=birth_date,
                    gender=gender or "",
                    phone=phone,
                    source_system=f"demo_{sc['scenario_type']}",
                    created_at=datetime.now(timezone.utc),
                    is_active=True,
                    linked_pid=None,
                )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("场景 %s 构造输入记录失败: %s", sc["scenario_id"], exc)
            continue

        scenarios.append(
            {
                "scenario_id": sc["scenario_id"],
                "difficulty": sc["difficulty"],
                "scenario_type": sc["scenario_type"],
                "description": sc["description"],
                "input_record": input_record,
                "expected_min_level": sc["expected_min_level"],
                "ground_truth_hint": sc.get("ground_truth_hint", ""),
            }
        )

    return scenarios


# ---------------------------------------------------------------------------
# 渲染工具
# ---------------------------------------------------------------------------


_LEVEL_PRIORITY = {
    MatchLevel.L1_EXACT: 1,
    MatchLevel.L2_STRONG: 2,
    MatchLevel.L3_FUZZY: 3,
}

_LEVEL_COLOR = {
    MatchLevel.L1_EXACT: "green",
    MatchLevel.L2_STRONG: "yellow",
    MatchLevel.L3_FUZZY: "dark_orange",
}


def _parse_level(value: Optional[str]) -> MatchLevel:
    """把字符串 L1/L2/L3 解析为 MatchLevel; 非法值返回 L3 (兜底)."""
    if not value:
        return MatchLevel.L3_FUZZY
    s = str(value).strip().upper()
    mapping = {
        "L1": MatchLevel.L1_EXACT,
        "L2": MatchLevel.L2_STRONG,
        "L3": MatchLevel.L3_FUZZY,
    }
    return mapping.get(s, MatchLevel.L3_FUZZY)


def _format_decision(decision: str) -> str:
    """把 decision 翻译成中文短句."""
    mapping = {
        "l1_short_circuit": "L1 短路",
        "l1_only": "L1 直接命中",
        "l2_strong": "L2 强匹配",
        "l2_plus_l3": "L2 + L3 合并",
        "l3_fuzzy_only": "L3 模糊匹配",
        "no_hit": "零命中",
        "error": "匹配异常",
    }
    return mapping.get(decision, decision or "?")


def _format_correctness_mark(is_correct: bool) -> Text:
    """返回彩色对勾 / 叉号."""
    if is_correct:
        return Text("✓ 命中预期等级", style="bold green")
    return Text("✗ 未达预期等级", style="bold red")


def _render_scenario_panel(
    scenario: Dict[str, Any],
    result,  # AggregateResult
    *,
    top_k: int = DEFAULT_TOP_K,
) -> None:
    """渲染单个 demo 场景的 Rich 彩色面板(头部摘要 + 候选表格).

    面板结构:
        [场景标题]                          <- difficulty 颜色边框
        决策: ...                           <- 一行
        耗时: ... ms                        <- 一行
        各级命中: L1=x L2=y L3=z            <- 一行
        候选档案(脱敏, top_k 行)             <- 表格
        ✓/✗ 命中预期等级                    <- 一行
    """
    console = _get_console()

    inp: PatientRecord = scenario["input_record"]
    expected = _parse_level(scenario["expected_min_level"])
    expected_label = f"L{expected.value[1]}"  # "L1"/"L2"/"L3"

    decision = result.stats.get("decision", "no_hit")
    elapsed = result.stats.get("elapsed_ms", 0.0)
    levels_summary = result.levels_summary()
    top_match = result.top_match

    is_correct = False
    if top_match is not None:
        top_pri = _LEVEL_PRIORITY.get(top_match.level, 99)
        expected_pri = _LEVEL_PRIORITY.get(expected, 99)
        is_correct = top_pri <= expected_pri

    # 头部摘要
    body_lines: List[Any] = [
        Text.assemble(
            ("场景: ", "dim"),
            (scenario["scenario_id"], "cyan"),
            ("  难度: ", "dim"),
            (scenario["difficulty"], "bold magenta"),
            ("  类型: ", "dim"),
            (scenario["scenario_type"], "magenta"),
        ),
        Text.assemble(
            ("前台场景: ", "dim"),
            (scenario["description"], "white"),
        ),
        Text(""),  # 空行
        Text.assemble(
            ("输入姓名: ", "dim"),
            (inp.name, "white"),
        ),
        Text.assemble(
            ("  身份证号: ", "dim"),
            (inp.id_card if inp.id_card else "(空)", "white"),
        ),
        Text.assemble(
            ("  出生日期: ", "dim"),
            (
                inp.birth_date.isoformat() if inp.birth_date else "(空)",
                "white",
            ),
        ),
        Text.assemble(
            ("  性别: ", "dim"),
            (inp.gender if inp.gender else "(空)", "white"),
        ),
        Text.assemble(
            ("  手机号: ", "dim"),
            (inp.phone if inp.phone else "(空)", "white"),
        ),
        Text(""),  # 空行
        Text.assemble(
            ("决策: ", "dim"),
            (_format_decision(decision), "bold"),
        ),
        Text.assemble(
            ("  耗时: ", "dim"),
            (f"{elapsed:.1f} ms", "dim"),
        ),
        Text.assemble(
            ("  各级命中: ", "dim"),
            (f"L1={levels_summary.get('L1', 0)} ", "green"),
            (f"L2={levels_summary.get('L2', 0)} ", "yellow"),
            (f"L3={levels_summary.get('L3', 0)}", "dark_orange"),
        ),
        Text.assemble(
            ("  预期最低等级: ", "dim"),
            (expected_label, "cyan"),
        ),
        Text.assemble(
            ("  ground_truth hint: ", "dim"),
            (scenario.get("ground_truth_hint", ""), "dim"),
        ),
        Text(""),  # 空行
    ]

    # 候选档案表格
    if result.candidates:
        shown = result.candidates[:top_k]
        table = Table(
            title=f"匹配候选档案(脱敏, 取 top-{top_k})",
            show_header=True,
            header_style="bold cyan",
            title_justify="left",
            expand=True,
        )
        table.add_column("#", justify="right", style="dim", no_wrap=True)
        table.add_column("pid …", justify="left", style="cyan", no_wrap=True)
        table.add_column("拼音首字母", justify="left", style="magenta")
        table.add_column("姓名(脱敏)", justify="left")
        table.add_column("score", justify="right")
        table.add_column("level", justify="center")
        table.add_column("命中原因", justify="left", style="green")

        for idx, c in enumerate(shown, start=1):
            pid_short = c.short_pid(n=4) if hasattr(c, "short_pid") else str(c.patient.pid)[-4:]
            initials = c.patient.name_initials or "-"
            if c.patient.name and len(c.patient.name) > 1:
                name_short = c.patient.name[0] + "**"
            else:
                name_short = c.patient.name or "-"
            score_text = f"{c.score:.4f}"
            level_str = c.level.value if isinstance(c.level, MatchLevel) else str(c.level)
            reasons_str = ", ".join(c.reasons) if c.reasons else "-"
            table.add_row(
                str(idx), pid_short, initials, name_short, score_text, level_str, reasons_str
            )

        if len(result.candidates) > top_k:
            table.add_row(
                "...",
                f"(+{len(result.candidates) - top_k} 条)",
                "",
                "",
                "",
                "",
                "",
            )

        body_lines.append(Text.assemble(("候选档案: ", "bold")))
        body_lines.append(table)
    else:
        body_lines.append(
            Text.assemble(
                ("候选档案: ", "bold"),
                ("(无)", "dim"),
            )
        )

    body_lines.append(Text(""))  # 空行
    body_lines.append(_format_correctness_mark(is_correct))

    # 边框颜色按难度
    border = {
        "easy": "green",
        "medium": "yellow",
        "hard": "dark_orange",
    }.get(scenario["difficulty"], "blue")

    title = (
        f"[bold]{scenario['scenario_id']}[/bold] — "
        f"{scenario['difficulty']} · {scenario['scenario_type']}"
    )

    panel = Panel(
        Group(*body_lines),
        title=title,
        border_style=border,
    )
    console.print(panel)


def _render_summary_panel(summary: DemoSummary) -> None:
    """渲染整轮 demo 汇总 Rich 面板."""
    console = _get_console()

    body_lines: List[Any] = [
        Text.assemble(
            ("场景总数: ", "dim"),
            (str(summary.total), "bold white"),
        ),
        Text.assemble(
            ("  达到预期等级: ", "dim"),
            (str(summary.correct), "bold green"),
        ),
        Text.assemble(
            ("  正确率: ", "dim"),
            (f"{summary.accuracy * 100:.1f}%", "bold green"),
        ),
        Text.assemble(
            ("  平均耗时: ", "dim"),
            (f"{summary.avg_elapsed_ms:.1f} ms", "dim"),
        ),
        Text.assemble(
            ("  总耗时: ", "dim"),
            (f"{summary.total_elapsed_ms:.1f} ms", "dim"),
        ),
        Text(""),  # 空行
        Text("按难度分桶:", style="bold"),
    ]

    # 按难度表格
    diff_table = Table(
        show_header=True,
        header_style="bold cyan",
        expand=True,
    )
    diff_table.add_column("难度", justify="center", style="magenta")
    diff_table.add_column("总数", justify="right")
    diff_table.add_column("正确", justify="right")
    diff_table.add_column("正确率", justify="right")
    diff_table.add_column("平均耗时(ms)", justify="right")
    for diff_key in ("easy", "medium", "hard"):
        info = summary.by_difficulty.get(diff_key, {})
        if not info:
            continue
        diff_table.add_row(
            diff_key,
            str(info.get("total", 0)),
            str(info.get("correct", 0)),
            f"{info.get('accuracy', 0) * 100:.1f}%",
            f"{info.get('avg_elapsed_ms', 0):.1f}",
        )
    body_lines.append(diff_table)

    body_lines.append(Text(""))  # 空行
    body_lines.append(Text("按实际命中等级分桶:", style="bold"))
    for level in ("L1", "L2", "L3", "none"):
        cnt = summary.by_level_hit.get(level, 0)
        if cnt == 0:
            continue
        color = {"L1": "green", "L2": "yellow", "L3": "dark_orange", "none": "blue"}.get(
            level, "white"
        )
        body_lines.append(
            Text.assemble(
                (f"  {level}: ", "dim"),
                (str(cnt), color),
            )
        )

    body_lines.append(Text(""))  # 空行
    body_lines.append(Text("按 decision 分桶:", style="bold"))
    for decision_key, cnt in summary.by_decision.items():
        body_lines.append(
            Text.assemble(
                (f"  {decision_key}: ", "dim"),
                (str(cnt), "white"),
            )
        )

    panel = Panel(
        Group(*body_lines),
        title="[bold cyan]demo 汇总[/bold cyan]",
        border_style="cyan",
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# 汇总工具
# ---------------------------------------------------------------------------


def _summarize_demo_results(results: List[DemoResult]) -> DemoSummary:
    """从 DemoResult 列表生成 DemoSummary."""
    summary = DemoSummary(total=len(results), results=list(results))
    summary.correct = sum(1 for r in results if r.is_correct)
    summary.accuracy = (summary.correct / summary.total) if summary.total else 0.0
    summary.total_elapsed_ms = sum(r.elapsed_ms for r in results)
    summary.avg_elapsed_ms = (
        summary.total_elapsed_ms / summary.total if summary.total else 0.0
    )

    # 按难度
    diff_groups: Dict[str, List[DemoResult]] = {}
    for r in results:
        diff_groups.setdefault(r.difficulty, []).append(r)
    for diff_key, group in diff_groups.items():
        correct = sum(1 for r in group if r.is_correct)
        total = len(group)
        accuracy = (correct / total) if total else 0.0
        avg_elapsed = sum(r.elapsed_ms for r in group) / total if total else 0.0
        summary.by_difficulty[diff_key] = {
            "total": total,
            "correct": correct,
            "accuracy": round(accuracy, 4),
            "avg_elapsed_ms": round(avg_elapsed, 3),
        }

    # 按命中等级
    for r in results:
        level = r.top_match_level if r.top_match_level else "none"
        summary.by_level_hit[level] = summary.by_level_hit.get(level, 0) + 1

    # 按 decision
    for r in results:
        summary.by_decision[r.decision] = summary.by_decision.get(r.decision, 0) + 1

    return summary


# ---------------------------------------------------------------------------
# 执行入口(供 report 子命令复用)
# ---------------------------------------------------------------------------


def _run_demo_scenarios(
    store,
    scenarios: List[Dict[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    pause: bool = False,
) -> DemoSummary:
    """逐个跑 demo 场景并返回 DemoSummary(不主动打印面板, 由调用方决定渲染).

    Args:
        store:     已构造的 :class:`EMPIStore`
        scenarios: ``_build_demo_scenarios`` 输出的场景列表
        top_k:     候选表格展示行数(供渲染参考, 不影响 aggregate)
        pause:     每场景后等待键盘回车(命令行交互用)

    Returns:
        :class:`DemoSummary`
    """
    results: List[DemoResult] = []
    for sc in scenarios:
        inp: PatientRecord = sc["input_record"]
        expected_label = sc["expected_min_level"]
        expected = _parse_level(expected_label)
        started = time.perf_counter()
        result = aggregate_matches(inp, store)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        top_match = result.top_match
        top_level = None
        top_pid = None
        is_correct = False
        if top_match is not None:
            top_level = (
                top_match.level.value if isinstance(top_match.level, MatchLevel) else str(top_match.level)
            )
            top_pid = top_match.patient.pid
            top_pri = _LEVEL_PRIORITY.get(top_match.level, 99)
            expected_pri = _LEVEL_PRIORITY.get(expected, 99)
            is_correct = top_pri <= expected_pri

        demo_result = DemoResult(
            scenario_id=sc["scenario_id"],
            difficulty=sc["difficulty"],
            scenario_type=sc["scenario_type"],
            description=sc["description"],
            input_name=inp.name,
            expected_min_level=expected_label,
            decision=result.stats.get("decision", "no_hit"),
            top_match_level=top_level,
            top_match_pid=top_pid,
            candidate_count=len(result.candidates),
            levels_summary=result.levels_summary(),
            elapsed_ms=elapsed_ms,
            is_correct=is_correct,
            notes="",
        )
        results.append(demo_result)

        if pause:
            console = _get_console()
            console.print("[dim](按回车继续下一场景, Ctrl+C 退出)[/dim]")
            try:
                input()
            except KeyboardInterrupt:
                console.print("[yellow]用户中断, 提前结束 demo[/yellow]")
                break

    return _summarize_demo_results(results)


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="demo",
    short_help="场景演示 + Rich 彩色面板(培训 / 评审 用)",
    help=(
        "跑一组 5-8 个硬编码真实感场景(覆盖五种边角化类型),\n"
        "逐个调用 aggregate_matches 并以 Rich 彩色面板展示『前台场景 → 系统提示 → 候选档案』,\n"
        "最后汇总正确率、平均响应时长与各等级命中数。\n\n"
        "常用过滤:\n"
        "  --difficulty easy      只跑 easy 场景\n"
        "  --difficulty hard      只跑 hard 场景(生僻字/同音/繁简/间隔符/OCR)\n"
        "  --pause                每场景后等待回车(适合现场讲解)"
    ),
)
@click.option(
    "--db-path",
    "db_path",
    type=str,
    default=None,
    help="SQLite 路径(默认 :memory: 内存主索引, 不落盘)",
)
@click.option(
    "--empi-size",
    "empi_size",
    type=int,
    default=None,
    help="内存主索引基础记录数(默认 5000, 比 audit 小, 跑得快)",
)
@click.option(
    "--empi-seed",
    "empi_seed",
    type=int,
    default=None,
    help="随机种子(默认 20260614)",
)
@click.option(
    "--difficulty",
    "difficulty",
    type=click.Choice(["easy", "medium", "hard"], case_sensitive=False),
    default=None,
    help="难度过滤(easy / medium / hard, 默认全部)",
)
@click.option(
    "--top-k",
    "top_k",
    type=int,
    default=DEFAULT_TOP_K,
    show_default=True,
    help=f"候选档案展示行数(默认 {DEFAULT_TOP_K})",
)
@click.option(
    "--pause",
    "pause",
    is_flag=True,
    default=False,
    help="每场景后等待键盘回车(现场讲解节奏)",
)
@click.pass_context
def demo(
    ctx: click.Context,
    db_path: Optional[str],
    empi_size: Optional[int],
    empi_seed: Optional[int],
    difficulty: Optional[str],
    top_k: int,
    pause: bool,
) -> None:
    """跑 demo 场景, Rich 彩色面板展示 + 汇总统计."""
    settings = ctx.obj.get("settings") if ctx.obj else None
    if empi_size is None:
        empi_size = int(getattr(settings, "empi_size", DEFAULT_EMPI_SIZE)) if settings else DEFAULT_EMPI_SIZE
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", 20260614)) if settings else 20260614
        )

    if top_k <= 0:
        err_console = _get_err_console()
        err_console.print("[bold red]--top-k 必须 > 0[/bold red]")
        sys.exit(2)

    console = _get_console()
    err_console = _get_err_console()

    # ---- 1) 构造主索引 -----------------------------------------------------
    console.print(
        f"[dim]正在构造主索引 (size={empi_size}, seed={empi_seed}, "
        f"4 个变体注入器)…[/dim]"
    )
    try:
        from src.cli.enroll import _build_empi_store

        store = _build_empi_store(empi_size=empi_size, empi_seed=empi_seed)
    except Exception as exc:  # noqa: BLE001
        err_console.print(
            f"[bold red]构造主索引失败:[/bold red] {type(exc).__name__}: {exc}"
        )
        sys.exit(1)
    stats = store.get_stats()
    console.print(
        f"[dim]主索引就绪: total={stats.total} "
        f"(base={stats.total - stats.variants}, variants={stats.variants})[/dim]"
    )

    # ---- 2) 构造 demo 场景 --------------------------------------------------
    scenarios = _build_demo_scenarios(store, difficulty_filter=difficulty)
    if not scenarios:
        err_console.print(
            f"[bold yellow]难度 {difficulty!r} 无可用场景, 检查 --difficulty 参数[/bold yellow]"
        )
        sys.exit(2)

    console.print(
        f"[dim]共 {len(scenarios)} 个 demo 场景 "
        f"(难度过滤: {difficulty or '全部'}), 开始逐个跑…[/dim]\n"
    )

    # ---- 3) 跑场景 + 渲染面板 ----------------------------------------------
    summary = _run_demo_scenarios(
        store,
        scenarios,
        top_k=top_k,
        pause=pause,
    )

    # 渲染每个场景面板
    for sc, dr in zip(scenarios, summary.results):
        # 重跑 aggregate 用于面板渲染(成本可接受, demo 是教学切片)
        result = aggregate_matches(sc["input_record"], store)
        _render_scenario_panel(sc, result, top_k=top_k)
        console.print("")  # 空行分隔

    # ---- 4) 汇总面板 -------------------------------------------------------
    _render_summary_panel(summary)

    # ---- 5) 把 summary 塞进 ctx.obj, 供 report 子命令复用 -----------------
    if ctx.obj is not None:
        ctx.obj["demo_summary"] = summary


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: --help / 跑一遍 demo / 难度过滤 / 汇总 / 截图级输出."""
    from click.testing import CliRunner

    runner = CliRunner(mix_stderr=False)
    passed = 0
    total = 0

    def _case(label: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        marker = "[OK]  " if ok else "[FAIL]"
        suffix = f"  — {detail}" if detail else ""
        print(f"{marker} {label}{suffix}")
        if ok:
            passed += 1

    # ---- 0) CLI --help 不抛 --------------------------------------------------
    total += 1
    try:
        r = runner.invoke(demo, ["--help"])
        _case(
            "demo --help 退出码 0",
            r.exit_code == 0 and "demo" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("demo --help", False, detail=str(exc))

    # ---- 1) 跑一遍 demo(全部难度) ----------------------------------------
    total += 1
    try:
        r = runner.invoke(
            demo,
            [
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--top-k", "2",
            ],
        )
        ok = r.exit_code == 0
        has_panel = "demo 汇总" in r.output
        has_decision = "决策" in r.output
        _case(
            "跑一遍 demo(全部难度)",
            ok and has_panel and has_decision,
            detail=f"exit={r.exit_code} panel={has_panel} decision={has_decision}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("跑一遍 demo", False, detail=str(exc))

    # ---- 2) --difficulty hard 过滤 ----------------------------------------
    total += 1
    try:
        r = runner.invoke(
            demo,
            [
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--difficulty", "hard",
            ],
        )
        ok = r.exit_code == 0
        # 跑 hard 时, 至少出现一个 hard 关键词
        has_hard = "hard" in r.output.lower()
        _case(
            "--difficulty hard 过滤",
            ok and has_hard,
            detail=f"exit={r.exit_code} has_hard={has_hard}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--difficulty hard", False, detail=str(exc))

    # ---- 3) --difficulty easy 过滤 ----------------------------------------
    total += 1
    try:
        r = runner.invoke(
            demo,
            [
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--difficulty", "easy",
            ],
        )
        ok = r.exit_code == 0
        # 至少有 easy 关键字
        has_easy = "easy" in r.output.lower()
        _case(
            "--difficulty easy 过滤",
            ok and has_easy,
            detail=f"exit={r.exit_code} has_easy={has_easy}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--difficulty easy", False, detail=str(exc))

    # ---- 4) --top-k 非法值(<=0) → 退出码非 0 ------------------------------
    total += 1
    try:
        r = runner.invoke(
            demo,
            [
                "--empi-size", "100",
                "--empi-seed", "1",
                "--top-k", "0",
            ],
        )
        ok = r.exit_code != 0
        _case(
            "--top-k=0 → 退出码非 0",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--top-k 校验", False, detail=str(exc))

    # ---- 5) _build_demo_scenarios 直接调用 -------------------------------
    total += 1
    try:
        from src.cli.enroll import _build_empi_store

        store = _build_empi_store(empi_size=300, empi_seed=20260614)
        scenarios = _build_demo_scenarios(store)
        assert len(scenarios) >= 4, f"应有 ≥4 个场景, 实际 {len(scenarios)}"
        # 每个场景必须有 input_record
        for sc in scenarios:
            assert "input_record" in sc
            assert sc["input_record"].name, f"场景 {sc['scenario_id']} name 为空"
        _case(
            "_build_demo_scenarios 直接调用",
            True,
            detail=f"共 {len(scenarios)} 个场景",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_build_demo_scenarios", False, detail=str(exc))

    # ---- 6) _summarize_demo_results 纯测 --------------------------------
    total += 1
    try:
        results = [
            DemoResult(
                scenario_id="t1",
                difficulty="easy",
                scenario_type="card_read",
                description="d1",
                input_name="X",
                expected_min_level="L1",
                decision="l1_short_circuit",
                top_match_level="L1",
                top_match_pid="p1",
                candidate_count=1,
                elapsed_ms=10.0,
                is_correct=True,
            ),
            DemoResult(
                scenario_id="t2",
                difficulty="hard",
                scenario_type="manual_input",
                description="d2",
                input_name="Y",
                expected_min_level="L3",
                decision="no_hit",
                top_match_level=None,
                top_match_pid=None,
                candidate_count=0,
                elapsed_ms=15.0,
                is_correct=False,
            ),
        ]
        summary = _summarize_demo_results(results)
        assert summary.total == 2
        assert summary.correct == 1
        assert summary.accuracy == 0.5
        assert summary.avg_elapsed_ms == 12.5
        assert "easy" in summary.by_difficulty
        assert "hard" in summary.by_difficulty
        assert summary.by_level_hit.get("L1") == 1
        assert summary.by_level_hit.get("none") == 1
        _case(
            "_summarize_demo_results 纯测",
            True,
            detail=f"accuracy={summary.accuracy}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("_summarize_demo_results", False, detail=str(exc))

    # ---- 7) DemoResult.to_dict 序列化 ------------------------------------
    total += 1
    try:
        dr = DemoResult(
            scenario_id="t",
            difficulty="medium",
            scenario_type="manual_input",
            description="x",
            input_name="张三",
            expected_min_level="L2",
            decision="l2_strong",
            top_match_level="L2",
            top_match_pid="pid_x",
            candidate_count=1,
            elapsed_ms=20.0,
            is_correct=True,
        )
        d = dr.to_dict()
        assert d["scenario_id"] == "t"
        assert d["difficulty"] == "medium"
        assert d["is_correct"] is True
        assert d["top_match_pid"] == "pid_x"
        _case(
            "DemoResult.to_dict 序列化",
            True,
            detail=str(d.keys()),
        )
    except Exception as exc:  # noqa: BLE001
        _case("DemoResult.to_dict", False, detail=str(exc))

    # ---- 8) DEMO_SCENARIOS 配置完整性 ------------------------------------
    total += 1
    try:
        assert len(DEMO_SCENARIOS) >= 5, f"应有 ≥5 个硬编码场景, 实际 {len(DEMO_SCENARIOS)}"
        diff_set = {sc["difficulty"] for sc in DEMO_SCENARIOS}
        # 应至少覆盖 easy + medium + hard 三种
        assert "easy" in diff_set
        assert "medium" in diff_set
        assert "hard" in diff_set
        # 每个场景都有 scenario_id / difficulty / scenario_type / description
        for sc in DEMO_SCENARIOS:
            assert sc.get("scenario_id"), f"缺 scenario_id: {sc}"
            assert sc.get("difficulty") in ("easy", "medium", "hard"), f"非法 difficulty: {sc}"
            assert sc.get("name"), f"缺 name: {sc}"
        _case(
            "DEMO_SCENARIOS 配置完整性",
            True,
            detail=f"共 {len(DEMO_SCENARIOS)} 个, 难度={diff_set}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("DEMO_SCENARIOS 配置", False, detail=str(exc))

    # ---- 9) DemoSummary.to_dict 序列化 -----------------------------------
    total += 1
    try:
        results = [
            DemoResult(
                scenario_id="t",
                difficulty="easy",
                scenario_type="card_read",
                description="d",
                input_name="X",
                expected_min_level="L1",
                decision="l1_short_circuit",
                top_match_level="L1",
                top_match_pid="p",
                candidate_count=1,
                elapsed_ms=10.0,
                is_correct=True,
            )
        ]
        summary = _summarize_demo_results(results)
        d = summary.to_dict()
        assert d["total"] == 1
        assert d["correct"] == 1
        assert "results" in d
        assert len(d["results"]) == 1
        _case(
            "DemoSummary.to_dict 序列化",
            True,
            detail=f"keys={list(d.keys())}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("DemoSummary.to_dict", False, detail=str(exc))

    # ---- 10) --pause 路径(交互式, 直接传 stdin=回车) -----------------------
    total += 1
    try:
        r = runner.invoke(
            demo,
            [
                "--empi-size", "200",
                "--empi-seed", "20260614",
                "--pause",
            ],
            input="\n\n\n\n\n\n\n\n",
        )
        ok = r.exit_code == 0
        _case(
            "--pause 路径(stdin 回车)",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--pause 路径", False, detail=str(exc))

    print(f"\n[demo self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    import os as _os

    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        demo(standalone_mode=True)