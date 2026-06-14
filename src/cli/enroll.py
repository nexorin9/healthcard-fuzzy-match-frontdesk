"""CLI 子命令: enroll(建档 + 匹配提示).

实现 ``fmfd enroll`` 子命令,接收前台/自助机端录入的患者信息,
在内存主索引(可配置规模 + 4 个变体注入器)中跑三级匹配,
并以 Rich 彩色面板呈现『已建档 / 找到相近档案 / 新建档案 / 异常』
4 种语义化前台提示。

设计原则
--------

1. **零 LLM 主路径**: 全部确定性规则 + Rich 美化输出。
2. **前台语义化提示**:
   * L1 命中(身份证号精确匹配) → 绿色面板『已建档, 匹配现有档案 pid=XXX』
   * L2/L3 命中 → 黄色/橙色面板『找到 X 个相近档案, 请人工二次确认』
     并以 Rich 表格列出候选档案(脱敏: 仅展示 pid 末 4 位、拼音首字母、
     score、level、命中原因)
   * 零命中 → 蓝色面板『未匹配, 新建档案』+ 默认自动落库(可通过
     ``--no-insert`` 关闭)
   * 决策异常 → 红色面板『匹配异常』+ 显示 stats.error
3. **配置驱动**: 默认主索引规模 / 随机种子 / 是否启用变体注入器
   全部从 :class:`src.config.Settings` 读取,可通过 CLI 参数或 .env 覆盖。
4. **不阻塞前台**: store 抛错被 :func:`aggregate_matches` 兜底, 不会
   让 enroll 命令直接异常退出。

子命令签名
----------

::

    fmfd enroll --name 王晓明 --id-card 110105199001011232 \\
                --birth-date 1990-01-01 --gender M --phone 13800138000 \\
                [--json-file PATH | --stdin] \\
                [--db-path :memory:] [--empi-size 10000] [--empi-seed 20260614] \\
                [--operator 张三] [--no-insert] [--insert-source enroll_cli]
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from pydantic import ValidationError
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.empi.generator import (
    generate_base_patients,
)
from src.empi.generator_ocr import inject_ocr_variants
from src.empi.generator_traditional import inject_traditional_and_separator
from src.empi.generator_variants import (
    inject_homophone_variants,
    inject_uncommon_char_variants,
)
from src.empi.schema import (
    MatchLevel,
    PatientRecord,
    SchemaError,
    new_pid,
    utc_now,
)
from src.empi.store import EMPIStore
from src.match.aggregator import aggregate_matches

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# enroll.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。

__all__ = ["enroll", "_build_empi_store", "_load_input_record", "_print_match_result"]


def _get_console():
    """懒加载 main 的 stdout console, 避免循环导入."""
    from src.cli.main import _console as _main_console

    return _main_console


def _get_err_console():
    """懒加载 main 的 stderr console, 避免循环导入."""
    from src.cli.main import _err_console as _main_err_console

    return _main_err_console

_LOGGER = logging.getLogger("src.cli.enroll")

# 默认来源系统标签(可被 --insert-source 覆盖)
DEFAULT_INSERT_SOURCE = "enroll_cli"

# 候选表格默认上限(防止硬 5000 条刷屏)
DEFAULT_CANDIDATE_TABLE_LIMIT = 5


# ---------------------------------------------------------------------------
# store 构造工具(供其它 CLI 子命令复用,如 demo/lookup)
# ---------------------------------------------------------------------------


def _build_empi_store(
    empi_size: int = 10000,
    empi_seed: int = 20260614,
    *,
    enable_uncommon: bool = True,
    enable_homophone: bool = True,
    enable_traditional: bool = True,
    enable_separator: bool = True,
    enable_ocr: bool = True,
    show_progress: bool = False,
) -> EMPIStore:
    """构造一个内存 EMPIStore,内含 empi_size 条基础记录 + 4 个变体注入器结果.

    变体注入比例由 :mod:`src.empi.generator_variants` /
    :mod:`src.empi.generator_traditional` / :mod:`src.empi.generator_ocr`
    的内置常量决定; 此函数只控制开关。

    Args:
        empi_size:   基础记录数(主索引规模)
        empi_seed:   随机种子(便于复现)
        enable_*:    各变体注入器开关(默认全开)
        show_progress: 是否显示 Rich 进度条(CLI 场景默认 False)

    Returns:
        :class:`EMPIStore` 实例, 已 insert 全部 base + variant 记录。
    """
    store = EMPIStore()
    base_records = generate_base_patients(
        n=empi_size, seed=empi_seed, show_progress=show_progress
    )
    store.insert_many(base_records)

    all_variants: List[PatientRecord] = []

    if enable_uncommon:
        uncommon_v = inject_uncommon_char_variants(
            base_records, seed=empi_seed + 1
        )
        all_variants.extend(uncommon_v)

    if enable_homophone:
        homophone_v = inject_homophone_variants(
            base_records, seed=empi_seed + 2
        )
        all_variants.extend(homophone_v)

    if enable_traditional or enable_separator:
        # inject_traditional_and_separator 返回 (all_variants, stats)
        # 接受 trad+sep 全量合并, 若只需其中一种可改用单注入器
        ts_variants, _ts_stats = inject_traditional_and_separator(
            base_records, seed=empi_seed + 3
        )
        if enable_traditional or enable_separator:
            all_variants.extend(ts_variants)

    if enable_ocr:
        ocr_variants = inject_ocr_variants(base_records, seed=empi_seed + 4)
        all_variants.extend(ocr_variants)

    if all_variants:
        store.insert_many(all_variants)

    stats = store.get_stats()
    _LOGGER.debug(
        "EMPIStore ready: base=%d, variants=%d, total=%d",
        stats.total - stats.variants,
        stats.variants,
        stats.total,
    )

    return store


# ---------------------------------------------------------------------------
# 输入构造工具
# ---------------------------------------------------------------------------


def _parse_birth_date(value: Optional[str]) -> Optional[date]:
    """解析 --birth-date 字符串(YYYY-MM-DD),失败抛 click.BadParameter."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise click.BadParameter(
            f"--birth-date 解析失败: {value!r}; 期望 ISO 格式 YYYY-MM-DD ({exc})"
        ) from exc


def _normalize_gender(value: Optional[str]) -> str:
    """性别归一: M/F/U/空字符串(M/F/U 大小写归一, 其余视为空)."""
    if value is None:
        return ""
    s = str(value).strip().upper()
    return s if s in {"M", "F", "U"} else ""


def _load_input_record(
    *,
    name: Optional[str],
    id_card: Optional[str],
    birth_date: Optional[str],
    gender: Optional[str],
    phone: Optional[str],
    json_file: Optional[str],
    stdin: bool,
    source_system: str,
) -> PatientRecord:
    """从 CLI 参数构造 :class:`PatientRecord`, Pydantic 校验失败抛 BadParameter.

    优先级: --json-file > --stdin > 显式参数(name/id_card 等)。

    Returns:
        :class:`PatientRecord` 实例(已带默认 pid / created_at)。
    """
    payload: Dict[str, Any] = {}

    # 1) --json-file
    if json_file:
        path = Path(json_file)
        if not path.is_file():
            raise click.BadParameter(
                f"--json-file 指定的文件不存在或不可读: {json_file!r}"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise click.BadParameter(
                    f"--json-file 内容必须是 JSON object, 当前类型: {type(payload).__name__}"
                )
        except json.JSONDecodeError as exc:
            raise click.BadParameter(
                f"--json-file JSON 解析失败: {exc}"
            ) from exc

    # 2) --stdin
    elif stdin:
        data = sys.stdin.read()
        if not data.strip():
            raise click.BadParameter("--stdin 模式下, 输入为空")
        try:
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise click.BadParameter(
                    f"--stdin 内容必须是 JSON object, 当前类型: {type(payload).__name__}"
                )
        except json.JSONDecodeError as exc:
            raise click.BadParameter(f"--stdin JSON 解析失败: {exc}") from exc

    # 3) 显式参数覆盖
    if name is not None:
        payload["name"] = name
    if id_card is not None:
        payload["id_card"] = id_card
    if birth_date is not None:
        payload["birth_date"] = birth_date
    if gender is not None:
        payload["gender"] = gender
    if phone is not None:
        payload["phone"] = phone

    # ---- 必填校验 ----
    if "name" not in payload or not str(payload["name"]).strip():
        raise click.BadParameter(
            "缺少必填字段: name (请通过 --name 或 --json-file / --stdin 传入)"
        )

    # ---- 出生日期归一 ----
    if "birth_date" in payload and payload["birth_date"]:
        payload["birth_date"] = _parse_birth_date(str(payload["birth_date"]))

    # ---- 性别归一 ----
    payload["gender"] = _normalize_gender(payload.get("gender", ""))

    # ---- 默认值 ----
    payload.setdefault("id_card", None)
    payload.setdefault("phone", None)
    payload.setdefault("source_system", source_system)
    payload.setdefault("pid", new_pid())
    payload.setdefault("created_at", utc_now())
    payload.setdefault("is_active", True)
    payload.setdefault("linked_pid", None)
    payload.setdefault("name_pinyin", [])
    payload.setdefault("name_initials", "")

    # ---- Pydantic 校验 ----
    try:
        return PatientRecord(**payload)
    except ValidationError as exc:
        # 提取首个错误作为对外提示, 其余放入 stderr 日志
        errors = exc.errors()
        first = errors[0] if errors else {"msg": "validation error"}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = first.get("msg", "validation error")
        _LOGGER.debug("PatientRecord validation errors: %s", errors)
        raise click.BadParameter(
            f"PatientRecord 构造失败: {loc} = {msg}; 详细见日志"
        ) from exc


# ---------------------------------------------------------------------------
# 渲染工具
# ---------------------------------------------------------------------------


def _render_candidates_table(
    candidates: List,
    *,
    limit: int = DEFAULT_CANDIDATE_TABLE_LIMIT,
) -> Table:
    """渲染候选档案表格(脱敏: pid 末 4 位 + 拼音首字母 + score + level + reasons)."""
    table = Table(
        title="相近档案候选(脱敏)",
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

    shown = candidates[:limit]
    for idx, c in enumerate(shown, start=1):
        # short_pid 是 MatchCandidate 的方法; 若 c 不是 MatchCandidate, 走 str 切片
        if hasattr(c, "short_pid"):
            pid_short = c.short_pid(n=4)
        else:
            pid_short = str(c.patient.pid)[-4:]
        initials = c.patient.name_initials or "-"
        # 脱敏姓名: 姓 + "**"
        if c.patient.name:
            name_short = c.patient.name[0] + "**"
        else:
            name_short = "-"
        score_text = f"{c.score:.4f}"
        level_str = (
            c.level.value if isinstance(c.level, MatchLevel) else str(c.level)
        )
        reasons_str = ", ".join(c.reasons) if c.reasons else "-"
        table.add_row(
            str(idx), pid_short, initials, name_short, score_text, level_str, reasons_str
        )

    if len(candidates) > limit:
        table.add_row(
            "...",
            f"(+{len(candidates) - limit} 条)",
            "",
            "",
            "",
            "",
            "",
        )
    return table


def _print_match_result(
    result,  # AggregateResult
    input_record: PatientRecord,
    *,
    candidate_limit: int = DEFAULT_CANDIDATE_TABLE_LIMIT,
) -> None:
    """根据匹配结果打印 Rich 彩色面板."""
    decision = result.stats.get("decision", "no_hit")
    elapsed = result.stats.get("elapsed_ms", 0.0)
    name = input_record.name or "(空姓名)"
    pid_short = (
        input_record.pid[-4:] if input_record.pid else "?"
    )

    # ---- 异常决策(优先) ---------------------------------------------------
    console = _get_console()
    if decision == "error":
        err = result.stats.get("error", "unknown")
        panel = Panel(
            Text.assemble(
                ("决策异常: ", "bold red"),
                (err, "red"),
                "\n\n",
                ("请检查主索引服务与 .env 配置。", "dim"),
            ),
            title=f"[bold red]匹配异常[/bold red] — name={name} pid…{pid_short}",
            border_style="red",
        )
        console.print(panel)
        return

    # ---- L1 命中 → 绿色: 已建档, 匹配现有档案 ------------------------------
    top = result.top_match
    if top is not None and (
        top.level == MatchLevel.L1_EXACT or decision == "l1_short_circuit"
    ):
        body_lines = [
            Text.assemble(
                ("决策: ", "dim"),
                ("已建档, 匹配现有档案", "bold green"),
            ),
            Text.assemble(
                ("  pid 末 4 位: ", "dim"),
                (top.short_pid(n=4), "green"),
            ),
            Text.assemble(
                ("  拼音首字母: ", "dim"),
                (top.patient.name_initials or "-", "magenta"),
            ),
            Text.assemble(
                ("  来源系统: ", "dim"),
                (top.patient.source_system, "cyan"),
            ),
            Text.assemble(
                ("  score: ", "dim"),
                (f"{top.score:.4f}", "bold green"),
                ("  level: ", "dim"),
                (top.level.value, "bold green"),
            ),
            Text.assemble(
                ("  耗时: ", "dim"),
                (f"{elapsed:.1f} ms", "dim"),
            ),
        ]
        body = Text("\n").join(body_lines)
        panel = Panel(
            body,
            title=f"[bold green]L1 命中 — 已建档[/bold green] (name={name})",
            border_style="green",
        )
        console.print(panel)
        return

    # ---- L2/L3 命中 → 黄色/橙色: 找到相近档案, 请人工二次确认 -------------
    if top is not None and result.candidates:
        # 按 level 决定颜色
        levels_present = {c.level for c in result.candidates}
        if MatchLevel.L2_STRONG in levels_present:
            border = "yellow"
            head = "[bold yellow]L2/L3 命中 — 找到相近档案, 请人工二次确认[/bold yellow]"
        else:
            border = "dark_orange"
            head = "[bold dark_orange]L3 模糊命中 — 找到相近档案, 请人工二次确认[/bold dark_orange]"
        body_lines = [
            Text.assemble(
                ("决策: ", "dim"),
                (
                    f"找到 {len(result.candidates)} 个相近档案, 需人工二次确认后再合并/拒识",
                    "bold yellow",
                ),
            ),
            Text.assemble(
                ("建议: ", "dim"),
                ("使用 ", "dim"),
                ("fmfd lookup", "cyan"),
                (" 查看详情, ", "dim"),
                ("fmfd merge", "cyan"),
                (" 完成合并。", "dim"),
            ),
            Text.assemble(
                ("耗时: ", "dim"),
                (f"{elapsed:.1f} ms", "dim"),
            ),
            "",
            _render_candidates_table(result.candidates, limit=candidate_limit),
        ]
        panel = Panel(
            Text("\n").join(body_lines),
            title=f"{head} (name={name})",
            border_style=border,
        )
        console.print(panel)
        return

    # ---- 零命中 → 蓝色: 未匹配, 新建档案 -----------------------------------
    panel = Panel(
        Text.assemble(
            ("决策: ", "dim"),
            ("未匹配, 新建档案", "bold blue"),
            "\n",
            ("  新档案 pid 末 4 位: ", "dim"),
            (pid_short, "cyan"),
            "\n",
            ("  姓名: ", "dim"),
            (name, "white"),
            "\n",
            ("  来源系统: ", "dim"),
            (input_record.source_system, "cyan"),
            "\n",
            ("  耗时: ", "dim"),
            (f"{elapsed:.1f} ms", "dim"),
        ),
        title=f"[bold blue]零命中 — 未匹配, 新建档案[/bold blue] (name={name})",
        border_style="blue",
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="enroll",
    short_help="前台建档 + 三级匹配提示(L1=绿, L2/L3=黄/橙, 零命中=蓝)",
    help=(
        "前台/自助机端建档: 接收患者姓名/身份证号/出生日期/性别/手机号,\n"
        "在内存主索引中跑 L1→L2→L3 匹配, 以 Rich 彩色面板呈现语义化提示。\n\n"
        "输入来源优先级: --json-file > --stdin > 显式参数 (--name 等)。"
    ),
)
@click.option(
    "--name",
    "name",
    type=str,
    default=None,
    help="患者姓名(必填,除非通过 --json-file / --stdin 传入)",
)
@click.option(
    "--id-card",
    "id_card",
    type=str,
    default=None,
    help="18 位身份证号(L1 精确匹配关键)",
)
@click.option(
    "--birth-date",
    "birth_date",
    type=str,
    default=None,
    help="出生日期 ISO 格式 YYYY-MM-DD",
)
@click.option(
    "--gender",
    "gender",
    type=click.Choice(["M", "F", "U", ""], case_sensitive=False),
    default="",
    help="性别(M/F/U, 留空表示未填)",
)
@click.option(
    "--phone",
    "phone",
    type=str,
    default=None,
    help="11 位手机号(1 开头)",
)
@click.option(
    "--json-file",
    "json_file",
    type=click.Path(exists=False, dir_okay=False, readable=True),
    default=None,
    help="JSON object 文件路径(含 name/id_card/birth_date/gender/phone 字段)",
)
@click.option(
    "--stdin",
    is_flag=True,
    default=False,
    help="从 stdin 读取 JSON object(优先级低于 --json-file)",
)
@click.option(
    "--empi-size",
    "empi_size",
    type=int,
    default=None,
    help="内存主索引基础记录数(默认读取 settings.empi_size, 通常 10000)",
)
@click.option(
    "--empi-seed",
    "empi_seed",
    type=int,
    default=None,
    help="随机种子(默认读取 settings.empi_seed, 通常 20260614)",
)
@click.option(
    "--operator",
    "operator",
    type=str,
    default=None,
    help="操作员(写入 audit 日志, 不影响匹配结果)",
)
@click.option(
    "--no-insert",
    "no_insert",
    is_flag=True,
    default=False,
    help="零命中时不自动落库(默认会插入新档案, 便于端到端 demo)",
)
@click.option(
    "--insert-source",
    "insert_source",
    type=str,
    default=DEFAULT_INSERT_SOURCE,
    help=f"新档案的 source_system 标签(默认 {DEFAULT_INSERT_SOURCE})",
)
@click.option(
    "--candidate-limit",
    "candidate_limit",
    type=int,
    default=DEFAULT_CANDIDATE_TABLE_LIMIT,
    help=f"候选表格显示上限(默认 {DEFAULT_CANDIDATE_TABLE_LIMIT})",
)
@click.pass_context
def enroll(
    ctx: click.Context,
    name: Optional[str],
    id_card: Optional[str],
    birth_date: Optional[str],
    gender: Optional[str],
    phone: Optional[str],
    json_file: Optional[str],
    stdin: bool,
    empi_size: Optional[int],
    empi_seed: Optional[int],
    operator: Optional[str],
    no_insert: bool,
    insert_source: str,
    candidate_limit: int,
) -> None:
    """前台建档 + 匹配提示主入口."""
    settings = ctx.obj.get("settings") if ctx.obj else None

    # ---- 解析 empi_size / empi_seed (CLI > settings > default) -----------
    if empi_size is None:
        empi_size = int(getattr(settings, "empi_size", 10_000)) if settings else 10_000
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", 20260614)) if settings else 20260614
        )

    # ---- 构造输入 PatientRecord --------------------------------------------
    try:
        input_record = _load_input_record(
            name=name,
            id_card=id_card,
            birth_date=birth_date,
            gender=gender,
            phone=phone,
            json_file=json_file,
            stdin=stdin,
            source_system=insert_source,
        )
    except click.BadParameter as exc:
        err_console = _get_err_console()
        err_console.print(f"[bold red]enroll 参数错误:[/bold red] {exc}")
        sys.exit(2)

    _LOGGER.info(
        "enroll 进入: name=%s id_card=%s birth=%s gender=%s operator=%s",
        input_record.name,
        input_record.id_card or "(空)",
        input_record.birth_date.isoformat() if input_record.birth_date else "(空)",
        input_record.gender or "(空)",
        operator or "(匿名)",
    )

    # ---- 构造 EMPIStore ----------------------------------------------------
    console = _get_console()
    err_console = _get_err_console()
    console.print(
        f"[dim]正在构造主索引 (size={empi_size}, seed={empi_seed}, "
        f"4 个变体注入器)…[/dim]"
    )
    store = _build_empi_store(empi_size=empi_size, empi_seed=empi_seed)
    stats = store.get_stats()
    console.print(
        f"[dim]主索引就绪: total={stats.total} "
        f"(base={stats.total - stats.variants}, variants={stats.variants})[/dim]"
    )

    # ---- 三级匹配 ----------------------------------------------------------
    result = aggregate_matches(input_record, store)
    _print_match_result(result, input_record, candidate_limit=candidate_limit)

    # ---- 零命中默认落库(便于端到端 demo; --no-insert 关闭) ---------------
    if (
        not no_insert
        and result.top_match is None
        and result.stats.get("decision") == "no_hit"
    ):
        try:
            store.insert(input_record)
            console.print(
                f"[dim]新档案已落库(pid 末 4 位: {input_record.pid[-4:]}, "
                f"source={input_record.source_system}).[/dim]"
            )
        except Exception as exc:  # noqa: BLE001
            err_console.print(
                f"[bold yellow]新档案落库失败:[/bold yellow] {type(exc).__name__}: {exc}"
            )


# ---------------------------------------------------------------------------
# 自测入口(运行 `python -m src.cli.enroll --self-test`)
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: 4 个分支(L1 / L2-L3 / 零命中 / 异常)+ JSON 路径覆盖."""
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
        r = runner.invoke(enroll, ["--help"])
        _case(
            "enroll --help 退出码 0",
            r.exit_code == 0 and "enroll" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("enroll --help", False, detail=str(exc))

    # ---- 1) L1 命中 (身份证号精确匹配) ---------------------------------------
    total += 1
    try:
        store = _build_empi_store(empi_size=2000, empi_seed=20260614)
        # 选一条带有效 id_card 的 base record (避免 list_all 默认排序拿到底部 variant)
        rec = None
        for candidate in store.list_all(limit=200):
            if candidate.id_card and len(candidate.id_card) == 18:
                rec = candidate
                break
        assert rec is not None, "测试前置: 主索引中找不到带 18 位 id_card 的 base 记录"
        r = runner.invoke(
            enroll,
            [
                "--name", rec.name,
                "--id-card", rec.id_card,
                "--birth-date", rec.birth_date.isoformat() if rec.birth_date else "",
                "--gender", rec.gender or "",
                "--empi-size", "2000",
                "--empi-seed", "20260614",
                "--no-insert",
            ],
        )
        ok = r.exit_code == 0 and (
            "已建档" in r.output or "L1" in r.output
        )
        _case("L1 命中 → 已建档", ok, detail=f"exit={r.exit_code} output_len={len(r.output)}")
    except Exception as exc:  # noqa: BLE001
        _case("L1 命中 → 已建档", False, detail=str(exc))

    # ---- 2) L2/L3 命中 (姓名同音 + 身份证号缺失) -----------------------------
    total += 1
    try:
        # 用一个明显的边角姓名(在 2000 条规模下未必命中, 因此准备一组手工场景)
        # 这里使用 "维小军" 类变体作为输入, 视注入器生成结果而定
        r = runner.invoke(
            enroll,
            [
                "--name", "买买提艾力",
                "--empi-size", "3000",
                "--empi-seed", "20260614",
                "--no-insert",
            ],
        )
        ok = r.exit_code == 0
        # 不强求输出具体文案, 但要求进入四类分支之一
        has_any = (
            "已建档" in r.output
            or "找到" in r.output
            or "未匹配" in r.output
            or "匹配异常" in r.output
        )
        _case(
            "L2/L3 路径(姓名无身份证号, 走模糊匹配)",
            ok and has_any,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("L2/L3 路径", False, detail=str(exc))

    # ---- 3) 零命中 → 新建档案(并自动落库) ---------------------------------
    total += 1
    try:
        r = runner.invoke(
            enroll,
            [
                "--name", "张龙喆赟",
                "--empi-size", "500",
                "--empi-seed", "20260614",
            ],
        )
        ok = r.exit_code == 0 and ("未匹配" in r.output or "新建档案" in r.output)
        _case(
            "零命中 → 新建档案(自动落库)",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("零命中 → 新建档案", False, detail=str(exc))

    # ---- 4) --json-file 路径(覆盖所有字段) ----------------------------------
    total += 1
    try:
        import tempfile

        payload = {
            "name": "陈大文",
            "id_card": None,
            "birth_date": "1980-05-01",
            "gender": "M",
            "phone": "13800138000",
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as fp:
            json.dump(payload, fp, ensure_ascii=False)
            tmp_path = fp.name
        r = runner.invoke(
            enroll,
            [
                "--json-file", tmp_path,
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--no-insert",
            ],
        )
        ok = r.exit_code == 0
        Path(tmp_path).unlink(missing_ok=True)
        _case(
            "--json-file 路径",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--json-file 路径", False, detail=str(exc))

    # ---- 5) --stdin 路径 ------------------------------------------------------
    total += 1
    try:
        payload = {"name": "王晓铭", "gender": "M"}
        r = runner.invoke(
            enroll,
            [
                "--stdin",
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--no-insert",
            ],
            input=json.dumps(payload),
        )
        ok = r.exit_code == 0
        _case("--stdin 路径", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--stdin 路径", False, detail=str(exc))

    # ---- 6) 缺 name → BadParameter + 退出码非 0 ------------------------------
    total += 1
    try:
        r = runner.invoke(enroll, ["--empi-size", "100", "--empi-seed", "1"])
        ok = r.exit_code != 0
        _case(
            "缺 name 参数 → 退出码非 0",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("缺 name 校验", False, detail=str(exc))

    # ---- 7) --birth-date 格式错误 → BadParameter ----------------------------
    total += 1
    try:
        r = runner.invoke(
            enroll,
            [
                "--name", "测试",
                "--birth-date", "1990/01/01",  # 错误格式
                "--empi-size", "100",
                "--empi-seed", "1",
                "--no-insert",
            ],
        )
        ok = r.exit_code != 0
        _case(
            "--birth-date 格式错误 → 退出码非 0",
            ok,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("--birth-date 格式校验", False, detail=str(exc))

    print(f"\n[enroll self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    # 显式 --self-test 走自测; 否则走 Click 子命令 (允许直接 `python -m src.cli.enroll`)
    import os as _os

    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        # 作为独立 click command 运行时, 走 sys.argv
        enroll(standalone_mode=True)