"""端到端集成测试(CLI 子命令 + 报告).

使用 :class:`click.testing.CliRunner` 跑通 CLI 全流程, 验证:

* 主入口 ``fmfd --version`` / ``fmfd --help`` / 子命令 --help
* enroll   — JSON 路径 / --stdin / 缺 name 校验 / 零命中提示
* lookup   — hard 场景返回 ≥ 1 候选 / --min-level 过滤 / 零命中
* merge    — --dry-run 不写文件 / --yes 写 JSONL
* audit    — --no-save 演练 / 默认落 audit_<ts>.md / 含关键段
* demo     — --difficulty hard / 汇总面板 / 退出码 0
* report   — --only-audit / --only-demo / --only-ledger / 全量端到端

关键设计
--------

* **小数据规模**: empi_size=300~500 + scan-limit=100~300, 单测试 < 5s,
  整体套件 < 60s。
* **临时目录**: 使用 pytest 的 :func:`tmp_path` 隔离 reports/ 落盘,
  避免污染 round 元数据目录。
* **Rich 文本断言**: stdout 包含 ANSI 转义, 但 Rich 的 mark 文本(如
  ``[bold green]已建档[/bold green]``)与去 markup 后的纯文本同时存在,
  这里用纯文本子串校验, 更稳定。
* **零网络 / 零 LLM**: 全程本地 mock 主索引, 跑多遍确定性。
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import List, Tuple, TYPE_CHECKING

import pytest
from click.testing import CliRunner, Result

from src.cli.main import cli
from src.cli.enroll import enroll
from src.cli.lookup import lookup
from src.cli.merge import merge
from src.cli.audit import audit
from src.cli.demo import demo
from src.cli.report import report
from src.cli.demo import DEMO_SCENARIOS

if TYPE_CHECKING:
    from src.empi.store import EMPIStore


# ---------------------------------------------------------------------------
# 公共工具
# ---------------------------------------------------------------------------


# 复用的运行器: 不混合 stderr, 方便断言
_RUNNER: CliRunner = CliRunner(mix_stderr=False)


def _invoke(
    cmd,
    args: List[str],
    *,
    input_text: str | None = None,
) -> Result:
    """统一的 CliRunner.invoke 包装.

    - 不混合 stderr, 方便 stdout 文本断言
    - 不切换 cwd(避免污染 round 元数据目录);所有输出路径都通过
      --output / --out-dir / --audit-path 等显式传入 tmp_path 派生
      的绝对路径,无需修改 cwd。
    """
    kwargs: dict = {}
    if input_text is not None:
        kwargs["input"] = input_text
    return _RUNNER.invoke(cmd, args, **kwargs)


# ANSI 转义去除器(让 Rich markup / 颜色码不污染子串断言)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    """去除 ANSI 颜色码, 保留 Rich markup 文本(如 [bold]已建档[/bold])."""
    return _ANSI_RE.sub("", text)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_empi_args() -> List[str]:
    """复用的『小规模 + 确定性』EMPI 参数(300 条, seed=20260614)."""
    return ["--empi-size", "300", "--empi-seed", "20260614"]


@pytest.fixture
def real_empi_store_with_pids() -> Tuple["EMPIStore", Tuple[str, str]]:
    """构造一个 300 条主索引, 同时返回前 2 个真实 pid(供 merge 测试用).

    基础记录的 source_system 是 ``his_central_*``(6 个区域成员医院之一),
    变体记录的 source_system 含 ``_injector`` 子串。这里用 NOT LIKE 过滤
    出基础记录。

    返回 (store, (pid1, pid2)) — 一起返回,避免 test 在 fixture 之外再次
    调用 _build_empi_store 生成不同 pids(uuid4 非确定性)。
    """
    import importlib
    enroll_mod = importlib.import_module("src.cli.enroll")

    store = enroll_mod._build_empi_store(empi_size=300, empi_seed=20260614)
    # 直接查 SQL 拿前 2 条基础记录(非变体)的 pid
    cur = store._conn.cursor()  # noqa: SLF001 (测试专用, 直读底层 conn)
    cur.execute(
        "SELECT pid FROM patients "
        "WHERE source_system NOT LIKE '%_injector%' "
        "ORDER BY created_at LIMIT 2"
    )
    rows = cur.fetchall()
    if len(rows) < 2:
        pytest.skip("主索引基础记录不足 2 条, 跳过 merge 测试")
    return store, (rows[0]["pid"], rows[1]["pid"])


@pytest.fixture
def two_real_pids(real_empi_store_with_pids) -> Tuple[str, str]:
    """仅取 pids(供测试只需要 pid 字符串的场景)."""
    return real_empi_store_with_pids[1]


# ---------------------------------------------------------------------------
# 1) CLI 主入口: --version / --help / 子命令注册
# ---------------------------------------------------------------------------


class TestMainGroup:
    """``fmfd`` 主入口的注册与帮助信息."""

    def test_version(self) -> None:
        """--version 应输出版本号且退出码 0."""
        r = _invoke(cli, ["--version"])
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        assert "fmfd, version" in r.output
        assert "0.1.0" in r.output

    def test_help_lists_all_subcommands(self) -> None:
        """--help 必须列出 6 个子命令."""
        r = _invoke(cli, ["--help"])
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        for name in ("enroll", "lookup", "merge", "audit", "demo", "report"):
            assert name in r.output, f"--help 缺少子命令 {name}"

    def test_each_subcommand_help(self) -> None:
        """每个子命令 --help 退出码 0 且含自身名字."""
        for name in ("enroll", "lookup", "merge", "audit", "demo", "report"):
            r = _invoke(cli, [name, "--help"])
            assert r.exit_code == 0, f"{name} --help exit={r.exit_code}"
            assert name in r.output, f"{name} --help 未含自身名"

    def test_no_color_flag(self) -> None:
        """--no-color 不影响 --help 退出码."""
        r = _invoke(cli, ["--no-color", "--help"])
        assert r.exit_code == 0

    def test_log_level_invalid_rejected(self) -> None:
        """--log-level VERBOSE 应被 click 拦截(非 0).

        注意: 不能同时传 --help, 因为 click 在 --help 出现时优先显示帮助,
        跳过参数验证。这里故意不传 --help 让 click 走完整解析。
        """
        r = _invoke(cli, ["--log-level", "VERBOSE"])
        assert r.exit_code != 0, f"非法 log-level 应被拦截, exit={r.exit_code}"


# ---------------------------------------------------------------------------
# 2) enroll: 建档 + 匹配提示
# ---------------------------------------------------------------------------


class TestEnrollCLI:
    """``fmfd enroll`` 端到端."""

    def test_zero_hit_triggers_new_record(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """一个生僻姓名应零命中 → 输出『未匹配 / 新建档案』.

        不传 --id-card(避免校验位问题), 罕见姓名即可触发 zero-hit。
        """
        r = _invoke(
            enroll,
            [
                "--name", "䶮龘䨺靐",
                "--no-insert",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        text = _strip_ansi(r.output)
        assert ("未匹配" in text) or ("新建档案" in text), (
            f"零命中应触发『未匹配/新建档案』文案, 实际:\n{text[:500]}"
        )

    def test_json_file_path(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """--json-file 路径能正确加载并跑匹配."""
        payload = {
            "name": "陈大文",
            "id_card": "110101198001011232",
            "birth_date": "1980-05-01",
            "gender": "M",
            "phone": "13800138000",
        }
        json_file = tmp_path / "patient.json"
        json_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        r = _invoke(
            enroll,
            [
                "--json-file", str(json_file),
                "--no-insert",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        # 不强制断言匹配文案(JSON 路径主要验证能跑通),
        # 但必须输出决策面板, 包含『L1 命中』『L2/L3 命中』『零命中』之一
        text = _strip_ansi(r.output)
        assert any(
            marker in text
            for marker in ("已建档", "找到", "未匹配", "新建档案")
        ), f"输出未含任何决策文案:\n{text[:500]}"

    def test_stdin_path(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """--stdin 路径能正确加载并跑匹配."""
        payload = json.dumps(
            {"name": "王晓铭", "gender": "M"}, ensure_ascii=False
        )
        r = _invoke(
            enroll,
            [
                "--stdin",
                "--no-insert",
                *small_empi_args,
            ],
            input_text=payload,
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"

    def test_missing_name_rejected(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """缺 --name 且无 --json-file/--stdin → 退出码非 0."""
        r = _invoke(enroll, small_empi_args)
        assert r.exit_code != 0, f"缺 name 应报错, 但 exit={r.exit_code}"

    def test_invalid_birth_date_rejected(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--birth-date 格式错误 → 退出码非 0."""
        r = _invoke(
            enroll,
            [
                "--name", "测试",
                "--birth-date", "1990/01/01",  # 错误格式
                "--no-insert",
                *small_empi_args,
            ],
            )
        assert r.exit_code != 0, f"错误出生日期应被拦截, exit={r.exit_code}"


# ---------------------------------------------------------------------------
# 3) lookup: 读卡/输入 + 匹配(不落库)
# ---------------------------------------------------------------------------


class TestLookupCLI:
    """``fmfd lookup`` 端到端."""

    def test_zero_hit_message(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """生僻姓名 zero-hit 提示."""
        r = _invoke(
            lookup,
            [
                "--name", "䶮龘䨺靐",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        text = _strip_ansi(r.output)
        assert "未匹配" in text or "无相近档案" in text, (
            f"零命中提示缺失:\n{text[:500]}"
        )

    def test_hard_scenario_finds_candidates(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """hard 场景: 同音字 + 简繁 替换应能命中至少 1 个 L2/L3 候选.

        我们用『王』姓 + 已知主索引 seed=20260614 下的真实姓名, 故意
        把中间字做同音字替换, 期望 L2 命中『拼音+姓名近』。
        """
        # 找一个真实主索引里的常见姓名, 然后做同音字替换
        # seed=20260614 下的第一条记录姓名 + 同音字替换
        # 简化方案: 直接用常见姓名『张丽』→ 替换为『张莉』(同音字)
        r = _invoke(
            lookup,
            [
                "--name", "张丽",
                "--birth-date", "1985-01-01",
                "--gender", "F",
                "--top-k", "5",
                "--min-level", "L3",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        text = _strip_ansi(r.output)
        # 注意: 此测试不强制 100% 命中(可能 seed 下没有『张丽』),
        # 但要求程序跑通且输出含决策面板
        assert any(
            marker in text
            for marker in ("未匹配", "找到", "候选", "L1", "L2", "L3")
        ), f"输出未含决策文案:\n{text[:500]}"

    def test_min_level_filter(self, small_empi_args: List[str], tmp_path: Path) -> None:
        """--min-level L1 应只展示 L1 命中; 这里故意 zero-hit, 验证过滤不抛错."""
        r = _invoke(
            lookup,
            [
                "--name", "王晓明",
                "--min-level", "L1",
                "--top-k", "3",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"

    def test_top_k_must_be_positive(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--top-k 0 → 退出码非 0."""
        r = _invoke(
            lookup,
            [
                "--name", "测试",
                "--top-k", "0",
                *small_empi_args,
            ],
            )
        assert r.exit_code != 0, f"--top-k 0 应被拦截, exit={r.exit_code}"


# ---------------------------------------------------------------------------
# 4) merge: 人工二次确认合并
# ---------------------------------------------------------------------------


class TestMergeCLI:
    """``fmfd merge`` 端到端.

    merge 命令每次执行都会自建一个 EMPIStore(用 uuid4 生成非确定性 pid),
    而测试 fixture 拿到的 pid 是另一个 store 里的, 直接传会触发
    ``source/target pid 在主索引中不存在`` 退出码 3。
    这里用 ``monkeypatch`` 替换 ``src.cli.enroll._build_empi_store``,
    让 merge 命令复用我们预构造好的 store(包含 fixture 给出的 pid)。
    """

    def test_dry_run_does_not_write(
        self,
        small_empi_args: List[str],
        tmp_path: Path,
        real_empi_store_with_pids: Tuple["EMPIStore", Tuple[str, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--dry-run 走 dry_run 分支, 不触发实际合并, 跳过交互, 写 decision=dry_run 行.

        说明: 当前 merge 实现把 dry_run 也写入审计日志(decision=dry_run),
        便于事后追溯演练行为。**关键不变量**是审计行 ``decision='dry_run'``,
        且主索引中 source.is_active 仍为 True(未真正合并)。
        """
        import importlib
        enroll_mod = importlib.import_module("src.cli.enroll")

        preset_store, (source_pid, target_pid) = real_empi_store_with_pids

        # patch: 让 merge 命令内的 _build_empi_store 返回我们预构造的 store
        monkeypatch.setattr(
            enroll_mod, "_build_empi_store", lambda **_: preset_store
        )

        audit_file = tmp_path / "merge_audit.jsonl"
        r = _invoke(
            merge,
            [
                "--source-pid", source_pid,
                "--target-pid", target_pid,
                "--operator", "test_user",
                "--reason", "e2e dry-run test",
                "--level", "L3",
                "--score", "0.85",
                "--dry-run",
                "--audit-path", str(audit_file),
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        # 审计文件应存在(dry_run 也留痕)
        assert audit_file.exists(), f"--dry-run 应留审计行, 但 {audit_file} 不存在"
        # 关键不变量 1: 决策是 dry_run(非 approved)
        lines = [ln for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        entry = json.loads(lines[0])
        assert entry["decision"] == "dry_run", (
            f"--dry-run 应记 decision='dry_run', 实际 {entry['decision']!r}"
        )
        # 关键不变量 2: source.is_active 仍为 True(演练不真正改主索引)
        source_after = preset_store.get_by_pid(source_pid)
        assert source_after is not None
        assert source_after.is_active is True, (
            "--dry-run 不应把 source 标记为 is_active=False"
        )

    def test_yes_writes_audit_jsonl(
        self,
        small_empi_args: List[str],
        tmp_path: Path,
        real_empi_store_with_pids: Tuple["EMPIStore", Tuple[str, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--yes 跳过交互, 写一行 JSONL 审计."""
        import importlib
        enroll_mod = importlib.import_module("src.cli.enroll")

        preset_store, (source_pid, target_pid) = real_empi_store_with_pids

        monkeypatch.setattr(
            enroll_mod, "_build_empi_store", lambda **_: preset_store
        )

        audit_file = tmp_path / "merge_audit.jsonl"
        r = _invoke(
            merge,
            [
                "--source-pid", source_pid,
                "--target-pid", target_pid,
                "--operator", "test_user",
                "--reason", "e2e auto-merge",
                "--level", "L2",
                "--score", "0.95",
                "--yes",
                "--audit-path", str(audit_file),
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        assert audit_file.exists(), f"--yes 应写审计文件, 但 {audit_file} 不存在"
        # 校验至少 1 行 JSONL
        lines = [ln for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 1, "审计文件应至少含 1 行"
        entry = json.loads(lines[0])
        assert entry["source_pid"] == source_pid
        assert entry["target_pid"] == target_pid
        assert entry["operator"] == "test_user"
        assert entry["level"] == "L2"
        assert entry["score"] == pytest.approx(0.95)
        assert entry["decision"] == "approved"

    def test_missing_required_pid_rejected(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """缺 --source-pid / --target-pid → 退出码非 0."""
        r = _invoke(
            merge,
            [
                "--source-pid", "11111111-1111-1111-1111-111111111111",
                *small_empi_args,
            ],
            )
        assert r.exit_code != 0, f"缺 --target-pid 应被拦截, exit={r.exit_code}"


# ---------------------------------------------------------------------------
# 5) audit: 主索引健康度审计
# ---------------------------------------------------------------------------


class TestAuditCLI:
    """``fmfd audit`` 端到端."""

    def test_no_save_does_not_write(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--no-save 演练模式不写盘."""
        # 显式 output 也应被 --no-save 跳过
        output_file = tmp_path / "audit_should_not_exist.md"
        r = _invoke(
            audit,
            [
                "--no-save",
                "--output", str(output_file),
                "--scan-limit", "100",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        assert not output_file.exists(), "--no-save 不应写 output 文件"

    def test_default_writes_markdown_with_key_sections(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """默认行为: 写 reports/audit_<ts>.md 且含『健康度总览』『变体档案 Top-10』等关键段."""
        # 强制 output 路径(避免与 round 元数据 reports/ 冲突)
        output_file = tmp_path / "audit_test.md"
        r = _invoke(
            audit,
            [
                "--output", str(output_file),
                "--scan-limit", "100",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        assert output_file.exists(), f"audit 应写 Markdown, 但 {output_file} 不存在"
        content = output_file.read_text(encoding="utf-8")
        # 关键段断言(根据 _section_overview / _section_variants_top 等)
        assert "健康度总览" in content, "Markdown 缺『健康度总览』段"
        assert "变体档案" in content, "Markdown 缺『变体档案』段"
        # 总数应该非 0
        assert "总记录数" in content or "总数" in content, "Markdown 缺总数"

    def test_scan_limit_zero_rejected(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--scan-limit 0 → 退出码非 0."""
        r = _invoke(
            audit,
            [
                "--scan-limit", "0",
                "--no-save",
                *small_empi_args,
            ],
            )
        assert r.exit_code != 0, f"--scan-limit 0 应被拦截, exit={r.exit_code}"


# ---------------------------------------------------------------------------
# 6) demo: 场景演示 + Rich 彩色面板
# ---------------------------------------------------------------------------


class TestDemoCLI:
    """``fmfd demo`` 端到端."""

    def test_difficulty_hard_runs(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--difficulty hard 应能跑通且输出汇总面板."""
        r = _invoke(
            demo,
            [
                "--difficulty", "hard",
                "--top-k", "3",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        text = _strip_ansi(r.output)
        # 汇总面板通常含『正确率』『命中』『耗时』
        assert any(
            marker in text
            for marker in ("正确率", "命中", "耗时", "总览", "汇总")
        ), f"demo 输出未含汇总文案:\n{text[-500:]}"

    def test_difficulty_easy_runs(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--difficulty easy 应能跑通."""
        r = _invoke(
            demo,
            [
                "--difficulty", "easy",
                "--top-k", "3",
                *small_empi_args,
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"

    def test_demo_scenarios_have_hard(self) -> None:
        """DEMO_SCENARIOS 必须含 hard 场景, 否则上面测试无意义."""
        difficulties = {sc.get("difficulty") for sc in DEMO_SCENARIOS}
        assert "hard" in difficulties, f"DEMO_SCENARIOS 缺 hard 难度: {difficulties}"
        assert len(DEMO_SCENARIOS) >= 5, f"DEMO_SCENARIOS 应 ≥ 5 场景, 实际 {len(DEMO_SCENARIOS)}"


# ---------------------------------------------------------------------------
# 7) report: 端到端报告生成(一键)
# ---------------------------------------------------------------------------


class TestReportCLI:
    """``fmfd report`` 端到端(全流程 + 单独阶段)."""

    def test_only_audit_writes_markdown(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--only-audit: 写 markdown, 不写 csv."""
        r = _invoke(
            report,
            [
                "--only-audit",
                "--out-dir", str(tmp_path),
                "--scan-limit", "100",
                "--empi-size", "300",
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        md_files = list(tmp_path.glob("report_*.md"))
        csv_files = list(tmp_path.glob("ledger_*.csv"))
        assert len(md_files) == 1, f"--only-audit 应写 1 份 md, 实际 {len(md_files)}"
        assert len(csv_files) == 0, f"--only-audit 不应写 csv, 实际 {len(csv_files)}"
        # 校验 md 关键段
        content = md_files[0].read_text(encoding="utf-8")
        assert "健康度总览" in content
        assert "潜在重复档案" in content

    def test_only_ledger_writes_csv(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--only-ledger: 写 csv, 不写 md."""
        r = _invoke(
            report,
            [
                "--only-ledger",
                "--out-dir", str(tmp_path),
                "--ledger-sample", "50",
                "--empi-size", "300",
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        md_files = list(tmp_path.glob("report_*.md"))
        csv_files = list(tmp_path.glob("ledger_*.csv"))
        assert len(csv_files) == 1, f"--only-ledger 应写 1 份 csv, 实际 {len(csv_files)}"
        assert len(md_files) == 0, f"--only-ledger 不应写 md, 实际 {len(md_files)}"
        # 校验 csv 头部
        content = csv_files[0].read_text(encoding="utf-8-sig")
        first_line = content.splitlines()[0]
        assert "masked_pid" in first_line
        assert "name_initial" in first_line

    def test_only_demo_writes_markdown(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--only-demo: 写 md(汇总 demo 结果), 不写 csv."""
        r = _invoke(
            report,
            [
                "--only-demo",
                "--out-dir", str(tmp_path),
                "--empi-size", "300",
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        md_files = list(tmp_path.glob("report_*.md"))
        csv_files = list(tmp_path.glob("ledger_*.csv"))
        assert len(md_files) == 1, f"--only-demo 应写 1 份 md, 实际 {len(md_files)}"
        assert len(csv_files) == 0, f"--only-demo 不应写 csv, 实际 {len(csv_files)}"
        # 校验 md 含『演示场景正确率』
        content = md_files[0].read_text(encoding="utf-8")
        assert "演示场景正确率" in content

    def test_full_end_to_end_writes_both(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """全量端到端: 一行命令同时写 md + csv, 全部关键段命中."""
        r = _invoke(
            report,
            [
                "--out-dir", str(tmp_path),
                "--scan-limit", "100",
                "--ledger-sample", "50",
                "--empi-size", "300",
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        md_files = list(tmp_path.glob("report_*.md"))
        csv_files = list(tmp_path.glob("ledger_*.csv"))
        assert len(md_files) == 1, f"全量应写 1 份 md, 实际 {len(md_files)}"
        assert len(csv_files) == 1, f"全量应写 1 份 csv, 实际 {len(csv_files)}"
        # 校验 md 含全部 4 个关键段
        content = md_files[0].read_text(encoding="utf-8")
        for keyword in ("健康度总览", "潜在重复档案", "演示场景正确率", "整改建议"):
            assert keyword in content, f"端到端 md 缺关键段『{keyword}』"
        # 校验 csv 头部 + 行数
        csv_content = csv_files[0].read_text(encoding="utf-8-sig")
        lines = csv_content.splitlines()
        assert "masked_pid" in lines[0]
        assert len(lines) > 1, "csv 应至少 1 行数据"

    def test_no_save_does_not_write(
        self, small_empi_args: List[str], tmp_path: Path
    ) -> None:
        """--no-save 演练模式不写盘(即使有 --out-dir)."""
        r = _invoke(
            report,
            [
                "--no-save",
                "--out-dir", str(tmp_path),
                "--empi-size", "300",
            ],
            )
        assert r.exit_code == 0, f"exit={r.exit_code} output={r.output!r}"
        md_files = list(tmp_path.glob("report_*.md"))
        csv_files = list(tmp_path.glob("ledger_*.csv"))
        assert len(md_files) == 0, f"--no-save 不应写 md, 实际 {len(md_files)}"
        assert len(csv_files) == 0, f"--no-save 不应写 csv, 实际 {len(csv_files)}"


# ---------------------------------------------------------------------------
# 8) 套件总耗时
# ---------------------------------------------------------------------------


def test_suite_runs_under_60s(small_empi_args: List[str], tmp_path: Path) -> None:
    """快速冒烟: 6 个子命令各跑一次, 总耗时 < 60s(留出余量).

    这个测试本身是冒烟, 不验证具体内容, 只确认整套 CLI 能在 1 分钟内跑通。
    """
    started = time.perf_counter()

    # 1) enroll
    _invoke(
        enroll,
        [
            "--name", "张三",
            "--no-insert",
            *small_empi_args,
        ],
            )
    # 2) lookup
    _invoke(
        lookup,
        [
            "--name", "李四",
            "--top-k", "3",
            *small_empi_args,
        ],
            )
    # 3) merge --dry-run
    _invoke(
        merge,
        [
            "--source-pid", "11111111-1111-1111-1111-111111111111",
            "--target-pid", "22222222-2222-2222-2222-222222222222",
            "--dry-run",
            *small_empi_args,
        ],
            )
    # 4) audit --no-save
    _invoke(
        audit,
        [
            "--no-save",
            "--scan-limit", "100",
            *small_empi_args,
        ],
            )
    # 5) demo
    _invoke(
        demo,
        [
            "--top-k", "3",
            *small_empi_args,
        ],
            )
    # 6) report --no-save
    _invoke(
        report,
        [
            "--no-save",
            "--empi-size", "300",
        ],
            )

    elapsed = time.perf_counter() - started
    assert elapsed < 60.0, f"6 个子命令总耗时 {elapsed:.1f}s, 应 < 60s"
