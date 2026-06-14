"""前台场景子包.

封装前台典型场景的生成:建档/读卡/手工输入,分 easy/medium/hard 难度。

主要 API:
    * :class:`ScenarioType`         场景类型(ENROLL/CARD_READ/MANUAL_INPUT)
    * :class:`ScenarioDifficulty`   难度(EASY/MEDIUM/HARD)
    * :class:`Scenario`             单个场景数据类
    * :class:`ScenarioStats`        生成统计
    * :func:`generate_easy_scenarios`   全字段完整, L1 即可定位
    * :func:`generate_medium_scenarios` 缺关键字段, L2 强匹配兜底
    * :func:`generate_hard_scenarios`   触发边角化(OCR/同音/繁简/间隔符), L3 兜底
    * :func:`generate_scenarios`        一体化入口
    * :func:`scenario_generator_stats`  配置摘要
"""

from __future__ import annotations

from .generator import (
    DEFAULT_EASY_RATIO,
    DEFAULT_HARD_RATIO,
    DEFAULT_MEDIUM_RATIO,
    DEFAULT_TYPE_DISTRIBUTION,
    Scenario,
    ScenarioDifficulty,
    ScenarioStats,
    ScenarioType,
    generate_easy_scenarios,
    generate_hard_scenarios,
    generate_medium_scenarios,
    generate_scenarios,
    scenario_generator_stats,
)

__all__ = [
    # 枚举
    "ScenarioType",
    "ScenarioDifficulty",
    # 数据类
    "Scenario",
    "ScenarioStats",
    # 常量
    "DEFAULT_EASY_RATIO",
    "DEFAULT_MEDIUM_RATIO",
    "DEFAULT_HARD_RATIO",
    "DEFAULT_TYPE_DISTRIBUTION",
    # 函数
    "generate_easy_scenarios",
    "generate_medium_scenarios",
    "generate_hard_scenarios",
    "generate_scenarios",
    "scenario_generator_stats",
    # 子模块
    "generator",
]

__version_sub__ = "0.1.0"
