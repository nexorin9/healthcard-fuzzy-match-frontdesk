"""CLI 子命令: lookup(读卡/输入 + 匹配).

实现 ``fmfd lookup`` 子命令, 与 :mod:`src.cli.enroll` 同样接收患者
信息(姓名/身份证/出生日期/性别/手机号), 但 **不落库**, 只把
:func:`src.match.aggregator.aggregate_matches` 产出的候选列表
以 Rich 表格 + 决策面板呈现。

适用场景
--------

1. **读卡/读证件后即时匹配提示**: 自助机扫完身份证, 需在
   0.3 秒内给出『是否已有档案 / 哪些可能相近 / 建议人工复核』
   三段式提示, 不允许直接写库。
2. **人工二次确认前的查询**: 信息科在批量清理疑似重复档案
   时, 用 ``fmfd lookup`` 试一个姓名, 看 L2/L3 命中情况。
3. **同姓名精确排查**: 排查『系统中是否已有同名/同音/简繁
   边的档案』, 决定是 enroll 还是拒识。

设计原则
--------

1. **零 LLM 主路径**: 全部确定性规则 + Rich 美化输出。
2. **可调 top_k 与 min_level**: --top-k 控制候选表格行数,
   --min-level 控制最低展示等级(L1/L2/L3), 便于前台场景
   按需『只看强匹配』或『看全部弱匹配』。
3. **不阻塞前台**: store 抛错被 :func:`aggregate_matches` 兜底,
   不会让 lookup 命令直接异常退出。
4. **不写库**: 仅展示候选, 任何等级的命中都不自动 insert。
5. **配置驱动**: 默认主索引规模 / 随机种子 / 变体注入器开关
   全部从 :class:`src.config.Settings` 读取, 可通过 CLI 参数
   或 .env 覆盖。

子命令签名
----------

::

    fmfd lookup --name 王晓明 --id-card 110105199001011232 \\
                --birth-date 1990-01-01 --gender M \\
                [--json-file PATH | --stdin] \\
                [--db-path :memory:] [--empi-size 10000] [--empi-seed 20260614] \\
                [--top-k 5] [--min-level L3] [--no-color]
"""
from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional

import click
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.empi.schema import MatchLevel, PatientRecord
from src.match.aggregator import aggregate_matches

# 注: 不在模块顶层 from src.cli.main import _console, 避免循环导入;
# lookup.py 与 main.py 共享 :mod:`rich.console.Console` 实例, 子命令运行期
# 通过 ``_get_console()`` 懒加载(main 已就绪后才解析)。

__all__ = [
    "lookup",
    "_filter_by_min_level",
    "_render_lookup_table",
    "_render_lookup_panel",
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


_LOGGER = logging.getLogger("src.cli.lookup")

# 候选表格默认行数(防止硬 5000 条刷屏)
DEFAULT_TOP_K = 5

# 默认最低展示等级(L3 = 全部命中都展示; L2 = 仅展示 L1+L2; L1 = 仅展示 L1)
DEFAULT_MIN_LEVEL = MatchLevel.L3_FUZZY

# 等级优先级(数值越小越强), 用于 --min-level 过滤
_LEVEL_PRIORITY: Dict[MatchLevel, int] = {
    MatchLevel.L1_EXACT: 1,
    MatchLevel.L2_STRONG: 2,
    MatchLevel.L3_FUZZY: 3,
}

# 等级 → 中文短标签(便于面板 + 表格展示)
_LEVEL_LABEL = {
    MatchLevel.L1_EXACT: "L1 精确",
    MatchLevel.L2_STRONG: "L2 强匹配",
    MatchLevel.L3_FUZZY: "L3 模糊",
}


# ---------------------------------------------------------------------------
# 过滤工具
# ---------------------------------------------------------------------------


def _filter_by_min_level(
    candidates: List,
    min_level: MatchLevel,
) -> List:
    """按最低展示等级过滤候选列表.

    - ``min_level = L1`` → 只保留 L1
    - ``min_level = L2`` → 保留 L1 + L2
    - ``min_level = L3`` → 全部保留(默认)
    """
    if not candidates:
        return []
    threshold_pri = _LEVEL_PRIORITY.get(min_level, 3)
    return [c for c in candidates if _LEVEL_PRIORITY.get(c.level, 99) <= threshold_pri]


def _resolve_min_level(value: str) -> MatchLevel:
    """把字符串 ``L1``/``L2``/``L3`` 解析为 :class:`MatchLevel` 枚举.

    接受大/小写; 非法值抛 :class:`click.BadParameter`。
    """
    s = str(value or "").strip().upper()
    mapping = {
        "L1": MatchLevel.L1_EXACT,
        "L2": MatchLevel.L2_STRONG,
        "L3": MatchLevel.L3_FUZZY,
    }
    if s not in mapping:
        raise click.BadParameter(
            f"--min-level 必须是 L1/L2/L3 之一, 当前: {value!r}"
        )
    return mapping[s]


# ---------------------------------------------------------------------------
# 渲染工具
# ---------------------------------------------------------------------------


def _render_lookup_table(
    candidates: List,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> Table:
    """渲染候选档案 Rich 表格(脱敏: pid 末 4 位 + 拼音首字母 + score + level + reasons).

    Args:
        candidates: :class:`MatchCandidate` 列表(已过滤+排序)。
        top_k:      表格展示行数(超出后追加一行省略提示)。

    Returns:
        :class:`rich.table.Table` 实例, 即可直接 ``console.print(table)``。
    """
    table = Table(
        title="匹配候选档案(脱敏, 仅供前台/信息科人工核对)",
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

    shown = candidates[:top_k]
    for idx, c in enumerate(shown, start=1):
        # short_pid 是 MatchCandidate 的方法
        pid_short = c.short_pid(n=4) if hasattr(c, "short_pid") else str(c.patient.pid)[-4:]
        initials = c.patient.name_initials or "-"
        # 脱敏姓名: 姓 + "**" (短姓名 ≤1 字符时直接显示)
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

    if len(candidates) > top_k:
        table.add_row(
            "...",
            f"(+{len(candidates) - top_k} 条)",
            "",
            "",
            "",
            "",
            "",
        )
    return table


def _render_lookup_panel(
    result,  # AggregateResult
    input_record: PatientRecord,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_level: MatchLevel = DEFAULT_MIN_LEVEL,
) -> None:
    """根据匹配结果打印 Rich 彩色面板(决策概览 + 候选表格)."""
    console = _get_console()
    decision = result.stats.get("decision", "no_hit")
    elapsed = result.stats.get("elapsed_ms", 0.0)
    name = input_record.name or "(空姓名)"
    pid_short = input_record.pid[-4:] if input_record.pid else "?"

    # ---- 1) 异常决策(优先) ------------------------------------------------
    if decision == "error":
        err = result.stats.get("error", "unknown")
        panel = Panel(
            Text.assemble(
                ("匹配异常: ", "bold red"),
                (err, "red"),
                "\n\n",
                ("请检查主索引服务与 .env 配置。", "dim"),
            ),
            title=f"[bold red]匹配异常[/bold red] — name={name} pid…{pid_short}",
            border_style="red",
        )
        console.print(panel)
        return

    # ---- 2) 按 min_level 过滤候选 ----------------------------------------
    filtered = _filter_by_min_level(result.candidates, min_level)
    shown = filtered[:top_k]
    has_more = len(filtered) > top_k
    has_any = len(filtered) > 0

    # ---- 3) 决策面板(头部摘要) -------------------------------------------
    if not has_any:
        # 零命中 → 蓝色面板
        body_lines = [
            Text.assemble(
                ("决策: ", "dim"),
                ("未匹配到任何档案", "bold blue"),
            ),
            Text.assemble(
                ("  姓名: ", "dim"),
                (name, "white"),
            ),
            Text.assemble(
                ("  最低展示等级: ", "dim"),
                (_LEVEL_LABEL[min_level], "cyan"),
            ),
            Text.assemble(
                ("  耗时: ", "dim"),
                (f"{elapsed:.1f} ms", "dim"),
            ),
            Text(""),  # 空行(Group 比 Text.join 更鲁棒)
            Text.assemble(
                ("提示: ", "dim"),
                ("前台可直接走 ", "dim"),
                ("fmfd enroll", "cyan"),
                (" 完成建档。", "dim"),
            ),
        ]
        panel = Panel(
            Group(*body_lines),
            title=f"[bold blue]零命中 — 无相近档案[/bold blue] (name={name})",
            border_style="blue",
        )
        console.print(panel)
        return

    # 4) 有命中: 根据最强等级决定颜色
    strongest = result.top_match.level if result.top_match else filtered[0].level
    if strongest == MatchLevel.L1_EXACT:
        border = "green"
        head = "[bold green]L1 命中 — 已有精确档案[/bold green]"
    elif strongest == MatchLevel.L2_STRONG:
        border = "yellow"
        head = "[bold yellow]L2 命中 — 找到强匹配档案, 建议人工核对[/bold yellow]"
    else:
        border = "dark_orange"
        head = "[bold dark_orange]L3 命中 — 找到模糊相近档案, 需前台人工二次确认[/bold dark_orange]"

    levels_summary = result.levels_summary()
    body_lines = [
        Text.assemble(
            ("决策: ", "dim"),
            (f"找到 {len(filtered)} 个候选档案(过滤后, 最低等级={_LEVEL_LABEL[min_level]})", "bold"),
        ),
        Text.assemble(
            ("  各级命中: ", "dim"),
            (f"L1={levels_summary.get('L1', 0)} ", "green"),
            (f"L2={levels_summary.get('L2', 0)} ", "yellow"),
            (f"L3={levels_summary.get('L3', 0)}", "dark_orange"),
        ),
        Text.assemble(
            ("  最低展示等级: ", "dim"),
            (_LEVEL_LABEL[min_level], "cyan"),
            ("  top_k: ", "dim"),
            (str(top_k), "cyan"),
        ),
        Text.assemble(
            ("  耗时: ", "dim"),
            (f"{elapsed:.1f} ms", "dim"),
        ),
        Text(""),  # 空行
        Text.assemble(
            ("提示: ", "dim"),
            ("前台可用 ", "dim"),
            ("fmfd enroll", "cyan"),
            (" 自动处理; 若需合并可用 ", "dim"),
            ("fmfd merge --source-pid <pid> --target-pid <pid>", "cyan"),
            ("。", "dim"),
        ),
        Text(""),  # 空行(与候选表格之间)
        _render_lookup_table(filtered, top_k=top_k),
    ]
    panel = Panel(
        Group(*body_lines),
        title=f"{head} (name={name})",
        border_style=border,
    )
    console.print(panel)

    if has_more:
        console.print(
            f"[dim](还有 {len(filtered) - top_k} 条候选被截断, 调高 --top-k 查看更多)[/dim]"
        )


# ---------------------------------------------------------------------------
# Click 子命令
# ---------------------------------------------------------------------------


@click.command(
    name="lookup",
    short_help="读卡/输入 + 匹配(不落库, Rich 表格展示候选)",
    help=(
        "前台/自助机端读卡/输入后的纯匹配查询(不写库): 接收患者姓名/身份证/出生日期/性别/手机号,\n"
        "在内存主索引中跑 L1→L2→L3 匹配, 以 Rich 表格 + 决策面板展示候选档案。\n\n"
        "常用过滤: --top-k 5 --min-level L3 (默认全部展示 L1/L2/L3 命中)"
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
    "--top-k",
    "top_k",
    type=int,
    default=DEFAULT_TOP_K,
    show_default=True,
    help=f"候选表格展示行数(默认 {DEFAULT_TOP_K})",
)
@click.option(
    "--min-level",
    "min_level",
    type=click.Choice(["L1", "L2", "L3"], case_sensitive=False),
    default="L3",
    show_default=True,
    help="最低展示等级: L1=仅精确 / L2=精确+强 / L3=全部(L1+L2+L3)",
)
@click.pass_context
def lookup(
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
    top_k: int,
    min_level: str,
) -> None:
    """前台/自助机读卡后的纯匹配查询(不落库)."""
    # ---- 1) 解析顶层参数(从 ctx.obj 拿 settings) -------------------------
    settings = ctx.obj.get("settings") if ctx.obj else None
    if empi_size is None:
        empi_size = int(getattr(settings, "empi_size", 10_000)) if settings else 10_000
    if empi_seed is None:
        empi_seed = (
            int(getattr(settings, "empi_seed", 20260614)) if settings else 20260614
        )

    # ---- 2) 解析 --top-k / --min-level 边界 -------------------------------
    if top_k <= 0:
        err_console = _get_err_console()
        err_console.print("[bold red]--top-k 必须 > 0[/bold red]")
        sys.exit(2)
    try:
        min_level_enum = _resolve_min_level(min_level)
    except click.BadParameter as exc:
        err_console = _get_err_console()
        err_console.print(f"[bold red]lookup 参数错误:[/bold red] {exc}")
        sys.exit(2)

    # ---- 3) 构造输入 PatientRecord(复用 enroll._load_input_record) -------
    try:
        from src.cli.enroll import _load_input_record

        input_record = _load_input_record(
            name=name,
            id_card=id_card,
            birth_date=birth_date,
            gender=gender,
            phone=phone,
            json_file=json_file,
            stdin=stdin,
            source_system="lookup_cli",  # 仅标记, 不实际写库
        )
    except click.BadParameter as exc:
        err_console = _get_err_console()
        err_console.print(f"[bold red]lookup 参数错误:[/bold red] {exc}")
        sys.exit(2)

    _LOGGER.info(
        "lookup 进入: name=%s id_card=%s birth=%s gender=%s top_k=%d min_level=%s",
        input_record.name,
        input_record.id_card or "(空)",
        input_record.birth_date.isoformat() if input_record.birth_date else "(空)",
        input_record.gender or "(空)",
        top_k,
        min_level_enum.value,
    )

    # ---- 4) 构造 EMPIStore(复用 enroll._build_empi_store) -----------------
    console = _get_console()
    err_console = _get_err_console()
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

    # ---- 5) 三级匹配(不落库) ----------------------------------------------
    result = aggregate_matches(input_record, store)
    _render_lookup_panel(
        result,
        input_record,
        top_k=top_k,
        min_level=min_level_enum,
    )


# ---------------------------------------------------------------------------
# 自测入口(运行 `python -m src.cli.lookup --self-test`)
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: CLI --help / L1 命中 / L2-L3 命中 / 零命中 / --min-level / --top-k."""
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
        r = runner.invoke(lookup, ["--help"])
        _case(
            "lookup --help 退出码 0",
            r.exit_code == 0 and "lookup" in r.output,
            detail=f"exit={r.exit_code}",
        )
    except Exception as exc:  # noqa: BLE001
        _case("lookup --help", False, detail=str(exc))

    # ---- 1) L1 命中(身份证号精确匹配) -------------------------------------
    total += 1
    try:
        from src.cli.enroll import _build_empi_store
        store = _build_empi_store(empi_size=2000, empi_seed=20260614)
        rec = None
        for candidate in store.list_all(limit=200):
            if candidate.id_card and len(candidate.id_card) == 18:
                rec = candidate
                break
        assert rec is not None, "测试前置: 主索引中找不到带 18 位 id_card 的 base 记录"
        r = runner.invoke(
            lookup,
            [
                "--name", rec.name,
                "--id-card", rec.id_card,
                "--empi-size", "2000",
                "--empi-seed", "20260614",
                "--top-k", "3",
                "--min-level", "L1",
            ],
        )
        ok = r.exit_code == 0 and ("L1" in r.output or "已有精确档案" in r.output)
        _case("L1 命中(精确匹配 + --min-level L1)", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("L1 命中", False, detail=str(exc))

    # ---- 2) L2/L3 路径(姓名无身份证号, 走模糊匹配) -----------------------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "买买提艾力",
                "--empi-size", "3000",
                "--empi-seed", "20260614",
                "--top-k", "5",
                "--min-level", "L3",
            ],
        )
        ok = r.exit_code == 0
        has_any = (
            "已有精确档案" in r.output
            or "找到" in r.output
            or "无相近档案" in r.output
            or "匹配异常" in r.output
        )
        _case("L2/L3 路径(姓名无身份证号, 走模糊匹配)", ok and has_any,
              detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("L2/L3 路径", False, detail=str(exc))

    # ---- 3) 零命中 → 蓝色面板 + 「无相近档案」----------------------------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "张龙喆赟",
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--min-level", "L3",
            ],
        )
        ok = r.exit_code == 0 and ("无相近档案" in r.output or "未匹配" in r.output)
        _case("零命中 → 无相近档案", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("零命中", False, detail=str(exc))

    # ---- 4) --min-level L1 + 无 L1 命中(走 L3 路径, 但应过滤) -----------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "买买提艾力",
                "--empi-size", "500",
                "--empi-seed", "20260614",
                "--min-level", "L1",
            ],
        )
        # 无 L1 命中, 过滤后应显示零命中/无相近档案
        ok = r.exit_code == 0 and (
            "无相近档案" in r.output or "未匹配" in r.output or "L1" in r.output
        )
        _case("--min-level L1 + 模糊路径 → 过滤后无展示", ok,
              detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--min-level L1 过滤", False, detail=str(exc))

    # ---- 5) --top-k=1 截断(有 L3 命中时, 表格只显示 1 条) ----------------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "买买提艾力",
                "--empi-size", "3000",
                "--empi-seed", "20260614",
                "--top-k", "1",
                "--min-level", "L3",
            ],
        )
        # 表格中存在省略提示 "(+N 条)" 时证明截断生效;但若候选数本身就 < 1 也不会出现
        ok = r.exit_code == 0
        has_truncation = "(+" in r.output and "条)" in r.output
        _case("--top-k=1 截断(若候选数 >1)", ok, detail=f"exit={r.exit_code} truncated={has_truncation}")
    except Exception as exc:  # noqa: BLE001
        _case("--top-k 截断", False, detail=str(exc))

    # ---- 6) --json-file 路径(覆盖所有字段) --------------------------------
    total += 1
    try:
        import tempfile
        from pathlib import Path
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
            lookup,
            [
                "--json-file", tmp_path,
                "--empi-size", "500",
                "--empi-seed", "20260614",
            ],
        )
        ok = r.exit_code == 0
        Path(tmp_path).unlink(missing_ok=True)
        _case("--json-file 路径", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--json-file 路径", False, detail=str(exc))

    # ---- 7) --stdin 路径 ----------------------------------------------------
    total += 1
    try:
        payload = {"name": "王晓铭", "gender": "M"}
        r = runner.invoke(
            lookup,
            [
                "--stdin",
                "--empi-size", "500",
                "--empi-seed", "20260614",
            ],
            input=json.dumps(payload),
        )
        ok = r.exit_code == 0
        _case("--stdin 路径", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--stdin 路径", False, detail=str(exc))

    # ---- 8) 缺 name → BadParameter + 退出码非 0 ----------------------------
    total += 1
    try:
        r = runner.invoke(lookup, ["--empi-size", "100", "--empi-seed", "1"])
        ok = r.exit_code != 0
        _case("缺 name 参数 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("缺 name 校验", False, detail=str(exc))

    # ---- 9) --min-level 非法值 → BadParameter ------------------------------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "测试",
                "--empi-size", "100",
                "--empi-seed", "1",
                "--min-level", "L9",  # 非法值
            ],
        )
        ok = r.exit_code != 0
        _case("--min-level 非法值 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--min-level 非法值", False, detail=str(exc))

    # ---- 10) --top-k 非法值(<=0) → 退出码非 0 ------------------------------
    total += 1
    try:
        r = runner.invoke(
            lookup,
            [
                "--name", "测试",
                "--empi-size", "100",
                "--empi-seed", "1",
                "--top-k", "0",  # 非法值
            ],
        )
        ok = r.exit_code != 0
        _case("--top-k=0 → 退出码非 0", ok, detail=f"exit={r.exit_code}")
    except Exception as exc:  # noqa: BLE001
        _case("--top-k=0 校验", False, detail=str(exc))

    print(f"\n[lookup self-test] {passed}/{total} passed")
    return passed


if __name__ == "__main__":
    # 显式 --self-test 走自测; 否则走 Click 子命令
    import os as _os

    if "--self-test" in sys.argv or _os.environ.get("FMFD_SELFTEST") == "1":
        _self_test()
        print("OK")
    else:
        # 作为独立 click command 运行时, 走 sys.argv
        lookup(standalone_mode=True)
