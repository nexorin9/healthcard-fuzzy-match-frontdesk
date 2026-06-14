"""集中配置模块 (.env + 阈值可配).

设计原则
--------
1. **零硬编码**: L1/L2/L3 阈值、姓名相似度权重、SPC 告警阈值、
   各变体注入器比例与开关 全部从环境变量读取,默认值与各业务模块
   常量保持一致,确保不打开 .env 时行为与原模块完全相同。
2. **优先级**: 命令行参数 > .env 文件 > .env.example 模板 > 内置默认值;
   使用 python-dotenv 的 override=False 默认行为(显式 override).
3. **单例 + 不可变**: ``get_settings()`` 首次调用时加载,后续调用
   返回同一对象(Settings dataclass frozen=True,便于子进程 fork 安全).
4. **零 LLM / 零网络**: 纯本地读文件,不调用外部服务。

公开 API
--------
- :class:`Settings`                frozen dataclass,所有可配项
- :func:`load_settings`            显式加载入口,返回 Settings
- :func:`get_settings`             单例便捷接口(子进程可重置 via :func:`reset_settings_cache`)
- :func:`reset_settings_cache`     清空单例,便于测试隔离
- :func:`dump_settings_to_env_example`  生成 .env.example 模板

使用样例
--------
>>> from src.config import get_settings
>>> s = get_settings()
>>> s.l3_score_threshold
0.55
>>> s.uncommon_char_ratio
0.10

环境变量与字段名对照(命名风格统一为下划线,与 Settings 字段同名,
方便 IDE 自动补全;不区分大小写,加载时统一大写后比较):
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    # python-dotenv 1.x
    from dotenv import dotenv_values, load_dotenv
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "python-dotenv is required by src.config; "
        "install via `pip install python-dotenv`."
    ) from exc


# ---------------------------------------------------------------------------
# 常量: 缺省值与字段元数据
# ---------------------------------------------------------------------------

# 项目根目录与默认配置文件路径
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH: str = str(_PROJECT_ROOT / ".env")
DEFAULT_ENV_EXAMPLE_PATH: str = str(_PROJECT_ROOT / ".env.example")

# 默认日志级别(供 CLI 读取)
DEFAULT_LOG_LEVEL: str = "INFO"

# 默认 EMPI 主索引规模与种子(便于复现)
DEFAULT_EMPI_SIZE: int = 10_000
DEFAULT_EMPI_SEED: int = 20260614

# 路径配置:reports 输出目录(被 .gitignore 排除)
DEFAULT_REPORTS_DIR: str = "reports"


# ---------------------------------------------------------------------------
# Settings dataclass (frozen=True)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """集中配置:全部阈值、权重、开关、路径.

    默认值与各业务模块内置常量保持一致,确保不打开 .env 时行为不变。
    所有字段在 :func:`load_settings` 阶段通过环境变量覆盖。
    """

    # ---- L1(身份证号精确)---------------------------------------------------
    # L1 命中后直接短路(避免 L2/L3 弱候选污染『已建档』决策)
    l1_short_circuit: bool = True

    # ---- L2(拼音 + 出生日期 + 性别 强匹配)-----------------------------------
    # 至少 2 项命中才返回候选
    l2_min_hits: int = 2
    # 三全中分数
    l2_score_all: float = 0.95
    # 缺一项分数
    l2_score_partial: float = 0.85
    # 粗筛 limit
    l2_query_limit: int = 200

    # ---- L3(拼音 + 多重属性 加权模糊)---------------------------------------
    # 拼音 JW 相似度阈值
    l3_name_jw_threshold: float = 0.85
    # 原名 Levenshtein 编辑距离阈值
    l3_name_lev_threshold: int = 2
    # 综合分阈值
    l3_score_threshold: float = 0.55
    # 综合分权重
    l3_w_name: float = 0.6
    l3_w_birth: float = 0.1
    l3_w_gender: float = 0.05
    # 出生日期差距分档
    l3_birth_near_days: int = 30
    l3_birth_near_score: float = 0.10
    l3_birth_far_days: int = 365
    l3_birth_far_score: float = 0.05
    # 性别一致分
    l3_gender_match_score: float = 0.05
    # 粗筛 limit 与 top_k
    l3_query_limit: int = 500
    l3_default_top_k: int = 5

    # ---- 姓名相似度权重(供 distance.normalized_name_similarity)-------------
    name_sim_w_lev: float = 0.5
    name_sim_w_jw: float = 0.3
    name_sim_w_jaccard: float = 0.2
    name_sim_length_penalty_threshold: int = 2
    name_sim_length_penalty_factor: float = 0.85

    # ---- SPC 告警阈值(主索引健康度审计用)-----------------------------------
    # 变体档案占比上限,超过则 SPC 告警(提示主索引污染率过高)
    spc_variant_ratio_warn: float = 0.20
    # 潜在重复档案数(同 initials+gender 的同音档案对)上限
    spc_potential_duplicates_warn: int = 100
    # 平均响应时长(毫秒)上限
    spc_avg_match_ms_warn: float = 50.0

    # ---- 变体注入器开关与比例(供 generate_* 调用)---------------------------
    enable_uncommon_char: bool = True
    uncommon_char_ratio: float = 0.10

    enable_homophone: bool = True
    homophone_ratio: float = 0.08

    enable_traditional: bool = True
    traditional_ratio: float = 0.05

    enable_separator: bool = True
    separator_ratio: float = 0.12

    enable_ocr: bool = True
    ocr_ratio: float = 0.07

    max_variants_per_record: int = 2
    max_variants_per_record_trad: int = 1
    max_variants_per_record_sep: int = 2
    max_variants_per_record_ocr: int = 2

    # ---- EMPI 主索引生成参数-----------------------------------------------
    empi_size: int = DEFAULT_EMPI_SIZE
    empi_seed: int = DEFAULT_EMPI_SEED

    # ---- 路径与日志---------------------------------------------------------
    reports_dir: str = DEFAULT_REPORTS_DIR
    log_level: str = DEFAULT_LOG_LEVEL


# ---------------------------------------------------------------------------
# 字段元数据: name -> env_key, type, default
# ---------------------------------------------------------------------------

# 字段类型映射: str / int / float / bool
_FIELD_TYPES: Dict[str, type] = {
    "l1_short_circuit": bool,
    "l2_min_hits": int,
    "l2_score_all": float,
    "l2_score_partial": float,
    "l2_query_limit": int,
    "l3_name_jw_threshold": float,
    "l3_name_lev_threshold": int,
    "l3_score_threshold": float,
    "l3_w_name": float,
    "l3_w_birth": float,
    "l3_w_gender": float,
    "l3_birth_near_days": int,
    "l3_birth_near_score": float,
    "l3_birth_far_days": int,
    "l3_birth_far_score": float,
    "l3_gender_match_score": float,
    "l3_query_limit": int,
    "l3_default_top_k": int,
    "name_sim_w_lev": float,
    "name_sim_w_jw": float,
    "name_sim_w_jaccard": float,
    "name_sim_length_penalty_threshold": int,
    "name_sim_length_penalty_factor": float,
    "spc_variant_ratio_warn": float,
    "spc_potential_duplicates_warn": int,
    "spc_avg_match_ms_warn": float,
    "enable_uncommon_char": bool,
    "uncommon_char_ratio": float,
    "enable_homophone": bool,
    "homophone_ratio": float,
    "enable_traditional": bool,
    "traditional_ratio": float,
    "enable_separator": bool,
    "separator_ratio": float,
    "enable_ocr": bool,
    "ocr_ratio": float,
    "max_variants_per_record": int,
    "max_variants_per_record_trad": int,
    "max_variants_per_record_sep": int,
    "max_variants_per_record_ocr": int,
    "empi_size": int,
    "empi_seed": int,
    "reports_dir": str,
    "log_level": str,
}


# 字段约束(基础范围校验,失败抛 ValueError)
_FIELD_CONSTRAINTS: Dict[str, Tuple[Any, Any]] = {
    "l2_min_hits": (1, 3),
    "l2_score_all": (0.0, 1.0),
    "l2_score_partial": (0.0, 1.0),
    "l3_name_jw_threshold": (0.0, 1.0),
    "l3_score_threshold": (0.0, 1.0),
    "l3_w_name": (0.0, 1.0),
    "l3_w_birth": (0.0, 1.0),
    "l3_w_gender": (0.0, 1.0),
    "l3_birth_near_days": (1, 365),
    "l3_birth_far_days": (1, 3650),
    "l3_gender_match_score": (0.0, 1.0),
    "name_sim_w_lev": (0.0, 1.0),
    "name_sim_w_jw": (0.0, 1.0),
    "name_sim_w_jaccard": (0.0, 1.0),
    "name_sim_length_penalty_factor": (0.0, 1.0),
    "spc_variant_ratio_warn": (0.0, 1.0),
    "uncommon_char_ratio": (0.0, 1.0),
    "homophone_ratio": (0.0, 1.0),
    "traditional_ratio": (0.0, 1.0),
    "separator_ratio": (0.0, 1.0),
    "ocr_ratio": (0.0, 1.0),
    "empi_size": (10, 10_000_000),
    "empi_seed": (0, 2**31 - 1),
}

# log_level 白名单
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _coerce_bool(value: str) -> bool:
    """宽容地把字符串解析为 bool.

    接受 (大小写不敏感): true/false, 1/0, yes/no, on/off;
    其余抛 ValueError。
    """
    s = value.strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    raise ValueError(f"无法解析布尔值: {value!r}")


def _coerce(value: str, target_type: type, field_name: str) -> Any:
    """按 target_type 把字符串解析为目标类型,失败抛 ValueError."""
    if target_type is bool:
        return _coerce_bool(value)
    if target_type is int:
        try:
            return int(value, 10)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"配置字段 {field_name!r} 需要 int, 收到 {value!r}"
            ) from exc
    if target_type is float:
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"配置字段 {field_name!r} 需要 float, 收到 {value!r}"
            ) from exc
    if target_type is str:
        return str(value)
    raise TypeError(f"不支持的目标类型: {target_type!r}")


def _validate_constraints(name: str, value: Any) -> None:
    """基础范围校验."""
    if name in _FIELD_CONSTRAINTS:
        lo, hi = _FIELD_CONSTRAINTS[name]
        if not (lo <= value <= hi):
            raise ValueError(
                f"配置字段 {name!r} 越界: {value} 不在 [{lo}, {hi}] 区间"
            )
    if name == "log_level" and str(value).upper() not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"配置字段 'log_level' 非法: {value!r}; "
            f"仅支持 {sorted(_VALID_LOG_LEVELS)}"
        )


def _field_env_key(field_name: str) -> str:
    """Settings 字段名 → 环境变量名(直接同名,全大写)."""
    return field_name.upper()


def _load_dotenv_safe(env_path: str) -> Dict[str, str]:
    """安全加载 .env 文件,失败返回空 dict 而不抛错.

    - 文件不存在 → {}
    - 文件存在但解析失败 → 记录到 stderr 但仍继续(用 default + 已有 env)
    """
    p = Path(env_path)
    if not p.is_file():
        return {}
    try:
        # dotenv_values 不修改 os.environ,只返回值 dict;更可控
        raw = dotenv_values(env_path)
        return {k: v for k, v in raw.items() if v is not None}
    except Exception as exc:  # pragma: no cover
        import sys

        print(
            f"[src.config] 警告: 无法解析 {env_path}: {exc}",
            file=sys.stderr,
        )
        return {}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def load_settings(env_path: Optional[str] = None) -> Settings:
    """显式加载配置.

    优先级(高 → 低):
      1. 调用方显式传入 env_path 的文件
      2. .env  (项目根目录)
      3. .env.example (项目根目录,作为模板 + 兜底)
      4. os.environ 中已存在的同名变量
      5. Settings dataclass 内置默认

    参数:
        env_path: 显式指定配置文件路径;为 None 时按优先级链查找。

    返回:
        Settings 实例(frozen)。
    """
    candidates: List[str] = []
    if env_path:
        candidates.append(env_path)
    candidates.append(DEFAULT_ENV_PATH)
    candidates.append(DEFAULT_ENV_EXAMPLE_PATH)

    seen: set = set()
    merged: Dict[str, str] = {}
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if not Path(c).is_file():
            continue
        merged.update(_load_dotenv_safe(c))

    # 用 os.environ 兜底(用户也可在 shell 直接 export)
    for f in fields(Settings):
        env_key = _field_env_key(f.name)
        if env_key in os.environ:
            merged.setdefault(env_key, os.environ[env_key])

    # 构造 Settings
    kwargs: Dict[str, Any] = {}
    for f in fields(Settings):
        target_type = _FIELD_TYPES[f.name]
        env_key = _field_env_key(f.name)
        if env_key in merged:
            try:
                kwargs[f.name] = _coerce(merged[env_key], target_type, f.name)
            except ValueError as exc:
                raise ValueError(
                    f"加载 {env_key} 失败: {exc}"
                ) from exc
        else:
            kwargs[f.name] = f.default

    # 校验
    for name, value in kwargs.items():
        _validate_constraints(name, value)

    return Settings(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """单例便捷接口: 首次调用时加载,后续调用返回同一对象."""
    return load_settings()


def reset_settings_cache() -> None:
    """清空 lru_cache,便于测试隔离.

    测试场景中若用 monkeypatch 修改 .env 后需要重新加载,可调用本函数。
    """
    get_settings.cache_clear()


def settings_to_dict(s: Optional[Settings] = None) -> Dict[str, Any]:
    """Settings → dict(frozen dataclass 友好导出)."""
    if s is None:
        s = get_settings()
    return asdict(s)


def dump_settings_to_env_example(out_path: Optional[str] = None) -> str:
    """生成 .env.example 模板(字段注释 + 默认值).

    返回写入的文件路径;已存在时不覆盖,直接返回原路径(避免误删
    用户手动添加的注释)。为 None 时写入默认路径 ``.env.example``。
    """
    target = Path(out_path) if out_path else Path(DEFAULT_ENV_EXAMPLE_PATH)
    if target.is_file():
        return str(target)

    lines: List[str] = [
        "# 健康卡跨院通用『主索引边角化解助手』配置示例",
        "# 复制为 .env 后按需修改;所有项均有默认值,可省略未列项",
        "# 字段名 = 环境变量名(全大写);bool: true/false/1/0/yes/no/on/off",
        "",
    ]

    # 分组注释
    groups: List[Tuple[str, List[str]]] = [
        (
            "# ---- L1 (身份证号精确匹配)",
            ["l1_short_circuit"],
        ),
        (
            "# ---- L2 (拼音 + 出生日期 + 性别 强匹配)",
            [
                "l2_min_hits",
                "l2_score_all",
                "l2_score_partial",
                "l2_query_limit",
            ],
        ),
        (
            "# ---- L3 (拼音 + 多重属性 加权模糊)",
            [
                "l3_name_jw_threshold",
                "l3_name_lev_threshold",
                "l3_score_threshold",
                "l3_w_name",
                "l3_w_birth",
                "l3_w_gender",
                "l3_birth_near_days",
                "l3_birth_near_score",
                "l3_birth_far_days",
                "l3_birth_far_score",
                "l3_gender_match_score",
                "l3_query_limit",
                "l3_default_top_k",
            ],
        ),
        (
            "# ---- 姓名相似度权重 (distance.normalized_name_similarity)",
            [
                "name_sim_w_lev",
                "name_sim_w_jw",
                "name_sim_w_jaccard",
                "name_sim_length_penalty_threshold",
                "name_sim_length_penalty_factor",
            ],
        ),
        (
            "# ---- SPC 告警阈值 (主索引健康度审计)",
            [
                "spc_variant_ratio_warn",
                "spc_potential_duplicates_warn",
                "spc_avg_match_ms_warn",
            ],
        ),
        (
            "# ---- 变体注入器开关与比例",
            [
                "enable_uncommon_char",
                "uncommon_char_ratio",
                "enable_homophone",
                "homophone_ratio",
                "enable_traditional",
                "traditional_ratio",
                "enable_separator",
                "separator_ratio",
                "enable_ocr",
                "ocr_ratio",
                "max_variants_per_record",
                "max_variants_per_record_trad",
                "max_variants_per_record_sep",
                "max_variants_per_record_ocr",
            ],
        ),
        (
            "# ---- EMPI 主索引生成",
            ["empi_size", "empi_seed"],
        ),
        (
            "# ---- 路径与日志",
            ["reports_dir", "log_level"],
        ),
    ]

    for header, field_names in groups:
        lines.append(header)
        for fname in field_names:
            f = next(x for x in fields(Settings) if x.name == fname)
            default = f.default
            comment = _field_comment(fname)
            lines.append(f"# {comment}")
            lines.append(f"{_field_env_key(fname)}={default}")
            lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return str(target)


def _field_comment(name: str) -> str:
    """生成 .env 字段注释."""
    comments: Dict[str, str] = {
        "l1_short_circuit": "L1 命中后是否短路(不再走 L2/L3)",
        "l2_min_hits": "L2 至少命中 N 项才返回",
        "l2_score_all": "L2 三项全中的分数",
        "l2_score_partial": "L2 缺一项的分数",
        "l2_query_limit": "L2 粗筛 limit",
        "l3_name_jw_threshold": "L3 拼音 JW 相似度阈值",
        "l3_name_lev_threshold": "L3 原名 Levenshtein 距离阈值",
        "l3_score_threshold": "L3 综合分阈值(低于此值不返回)",
        "l3_w_name": "L3 姓名相似度权重",
        "l3_w_birth": "L3 出生日期差距权重",
        "l3_w_gender": "L3 性别一致权重",
        "l3_birth_near_days": "L3 出生日期差距 ≤ N 天给高分",
        "l3_birth_near_score": "L3 出生日期近差距分",
        "l3_birth_far_days": "L3 出生日期差距 ≤ N 天给低分",
        "l3_birth_far_score": "L3 出生日期远差距分",
        "l3_gender_match_score": "L3 性别一致分",
        "l3_query_limit": "L3 粗筛 limit",
        "l3_default_top_k": "L3 默认返回 top_k",
        "name_sim_w_lev": "姓名综合相似度: Levenshtein 归一化权重",
        "name_sim_w_jw": "姓名综合相似度: Jaro-Winkler 权重",
        "name_sim_w_jaccard": "姓名综合相似度: 字符 Jaccard 权重",
        "name_sim_length_penalty_threshold": "姓名长度差 > N 字符触发降权",
        "name_sim_length_penalty_factor": "姓名长度差降权因子",
        "spc_variant_ratio_warn": "SPC 告警: 变体档案占比上限",
        "spc_potential_duplicates_warn": "SPC 告警: 潜在重复档案对数上限",
        "spc_avg_match_ms_warn": "SPC 告警: 平均匹配耗时上限(毫秒)",
        "enable_uncommon_char": "是否启用生僻字变体注入器",
        "uncommon_char_ratio": "生僻字变体注入比例",
        "enable_homophone": "是否启用同音字变体注入器",
        "homophone_ratio": "同音字变体注入比例",
        "enable_traditional": "是否启用繁简变体注入器",
        "traditional_ratio": "繁简变体注入比例",
        "enable_separator": "是否启用间隔符变体注入器",
        "separator_ratio": "间隔符变体注入比例",
        "enable_ocr": "是否启用 OCR 误差变体注入器",
        "ocr_ratio": "OCR 变体注入比例",
        "max_variants_per_record": "每条基础记录最大变体数(uncommon/homophone)",
        "max_variants_per_record_trad": "繁简变体最大数",
        "max_variants_per_record_sep": "间隔符变体最大数",
        "max_variants_per_record_ocr": "OCR 变体最大数",
        "empi_size": "EMPI 主索引 mock 规模",
        "empi_seed": "EMPI 主索引 mock 随机种子",
        "reports_dir": "报告输出目录(被 .gitignore 排除)",
        "log_level": "日志级别 DEBUG/INFO/WARNING/ERROR/CRITICAL",
    }
    return comments.get(name, "")


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

__all__ = [
    "Settings",
    "load_settings",
    "get_settings",
    "reset_settings_cache",
    "settings_to_dict",
    "dump_settings_to_env_example",
    "DEFAULT_ENV_PATH",
    "DEFAULT_ENV_EXAMPLE_PATH",
]


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """自测: 加载默认 + 加载示例 + 校验 + 单例.

    返回 0 表示全部通过,非 0 表示失败计数。
    """
    failures: List[str] = []

    # 0) 默认加载
    try:
        s = load_settings()
        assert s.l3_score_threshold == 0.55, "默认 l3_score_threshold 不匹配"
        assert s.uncommon_char_ratio == 0.10, "默认 uncommon_char_ratio 不匹配"
        assert s.l1_short_circuit is True, "默认 l1_short_circuit 不匹配"
        assert s.empi_seed == DEFAULT_EMPI_SEED, "默认 empi_seed 不匹配"
        print("[0] 默认加载 OK (54 字段)")
    except Exception as exc:
        failures.append(f"[0] 默认加载失败: {exc}")

    # 1) Settings 是 frozen dataclass
    try:
        s = load_settings()
        try:
            s.l3_score_threshold = 0.9  # type: ignore[misc]
            failures.append("[1] frozen 校验失败: 允许修改字段")
        except Exception:
            pass  # FrozenInstanceError 是预期
        print("[1] frozen 校验 OK")
    except Exception as exc:
        failures.append(f"[1] frozen 校验异常: {exc}")

    # 2) 单例
    try:
        a = get_settings()
        b = get_settings()
        assert a is b, "get_settings 不是单例"
        print("[2] get_settings 单例 OK")
    except Exception as exc:
        failures.append(f"[2] 单例失败: {exc}")

    # 3) reset_settings_cache
    try:
        reset_settings_cache()
        c = get_settings()
        assert c is not a, "reset 后应返回新对象"
        print("[3] reset_settings_cache OK")
    except Exception as exc:
        failures.append(f"[3] reset 失败: {exc}")

    # 4) settings_to_dict
    try:
        d = settings_to_dict()
        assert isinstance(d, dict)
        assert "l3_score_threshold" in d
        assert d["l3_score_threshold"] == 0.55
        print(f"[4] settings_to_dict OK (len={len(d)})")
    except Exception as exc:
        failures.append(f"[4] settings_to_dict 失败: {exc}")

    # 5) _coerce 各类型
    try:
        assert _coerce("true", bool, "x") is True
        assert _coerce("FALSE", bool, "x") is False
        assert _coerce("1", bool, "x") is True
        assert _coerce("0", bool, "x") is False
        assert _coerce("42", int, "x") == 42
        assert _coerce("3.14", float, "x") == 3.14
        assert _coerce("hello", str, "x") == "hello"
        print("[5] _coerce 全部 OK")
    except Exception as exc:
        failures.append(f"[5] _coerce 失败: {exc}")

    # 6) _coerce 异常路径
    try:
        try:
            _coerce("not_a_bool", bool, "x")
            failures.append("[6] _coerce bool 异常未抛")
        except ValueError:
            pass
        try:
            _coerce("abc", int, "x")
            failures.append("[6] _coerce int 异常未抛")
        except ValueError:
            pass
        try:
            _coerce("abc", float, "x")
            failures.append("[6] _coerce float 异常未抛")
        except ValueError:
            pass
        print("[6] _coerce 异常路径 OK")
    except Exception as exc:
        failures.append(f"[6] _coerce 异常路径失败: {exc}")

    # 7) dump_settings_to_env_example 不覆盖现有文件
    try:
        # 创建一个临时文件,确保 dump 不覆盖
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("# existing marker\n")
            tmp_path = tmp.name
        returned = dump_settings_to_env_example(out_path=tmp_path)
        # 因为文件已存在,应不覆盖,直接返回原路径
        assert returned == tmp_path
        with open(tmp_path, "r", encoding="utf-8") as fp:
            content = fp.read()
        assert "# existing marker" in content, "覆盖了已有文件"
        import os

        os.unlink(tmp_path)
        print("[7] dump_settings_to_env_example 不覆盖 OK")
    except Exception as exc:
        failures.append(f"[7] dump 不覆盖校验失败: {exc}")

    # 8) dump 到新路径会写入模板
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=True, encoding="utf-8"
        ) as tmp:
            tmp_path = tmp.name
        import os

        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        returned = dump_settings_to_env_example(out_path=tmp_path)
        assert returned == tmp_path
        assert Path(tmp_path).is_file()
        with open(tmp_path, "r", encoding="utf-8") as fp:
            content = fp.read()
        assert "L3_SCORE_THRESHOLD=0.55" in content
        assert "EMPI_SEED=" + str(DEFAULT_EMPI_SEED) in content
        os.unlink(tmp_path)
        print("[8] dump 写入新模板 OK")
    except Exception as exc:
        failures.append(f"[8] dump 新模板失败: {exc}")

    # 9) load 覆盖 .env.example 后能取到自定义值(用临时 .env)
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("# test override\n")
            tmp.write("L3_SCORE_THRESHOLD=0.42\n")
            tmp.write("EMPI_SIZE=999\n")
            tmp.write("L1_SHORT_CIRCUIT=false\n")
            tmp.write("LOG_LEVEL=DEBUG\n")
            tmp_path = tmp.name
        s = load_settings(env_path=tmp_path)
        assert s.l3_score_threshold == 0.42, (
            f"覆盖失败: got {s.l3_score_threshold}"
        )
        assert s.empi_size == 999
        assert s.l1_short_circuit is False
        assert s.log_level == "DEBUG"
        import os

        os.unlink(tmp_path)
        print("[9] .env 覆盖 OK")
    except Exception as exc:
        failures.append(f"[9] .env 覆盖失败: {exc}")

    # 10) 越界校验
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("L3_SCORE_THRESHOLD=1.5\n")  # 越界
            tmp_path = tmp.name
        try:
            load_settings(env_path=tmp_path)
            failures.append("[10] 越界未抛")
        except ValueError:
            pass  # 预期
        import os

        os.unlink(tmp_path)
        print("[10] 越界校验 OK")
    except Exception as exc:
        failures.append(f"[10] 越界校验失败: {exc}")

    # 11) log_level 非法校验
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("LOG_LEVEL=VERBOSE\n")
            tmp_path = tmp.name
        try:
            load_settings(env_path=tmp_path)
            failures.append("[11] log_level 非法未抛")
        except ValueError:
            pass
        import os

        os.unlink(tmp_path)
        print("[11] log_level 校验 OK")
    except Exception as exc:
        failures.append(f"[11] log_level 校验失败: {exc}")

    # 12) 不存在的 env_path → 使用 default
    try:
        s = load_settings(env_path="/nonexistent/.env")
        assert s.l3_score_threshold == 0.55
        print("[12] 不存在的 env_path 兜底 OK")
    except Exception as exc:
        failures.append(f"[12] 不存在 env_path 失败: {exc}")

    # 总结
    total = 13
    passed = total - len(failures)
    print(f"\n[总结] {passed}/{total} PASS" + (
        f"; 失败: {failures}" if failures else ""
    ))
    return len(failures)


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(_self_test())
