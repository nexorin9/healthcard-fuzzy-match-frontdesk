"""企业级主索引(EMPI)子包.

主索引数据模型、Mock 数据生成器、变体注入器、SQLite 存储。
"""

from __future__ import annotations

# 已实现的子模块: 实际 import
from . import schema
from .schema import (
    GENDER_VALUES,
    ID_CARD_PATTERN,
    MatchCandidate,
    MatchLevel,
    PatientRecord,
    PHONE_PATTERN,
    SchemaError,
    new_pid,
    utc_now,
    validate_id_card_checksum,
)

# 已实现的子模块: 实际 import
from . import generator
from .generator import (
    DEFAULT_BIRTH_DATE_RANGE,
    GENDERS,
    ID_CARD_PROBABILITY,
    MINORITY_NAME_PROBABILITY,
    PHONE_PREFIXES,
    PHONE_PROBABILITY,
    REGION_CODES,
    SOURCE_SYSTEMS,
    generate_base_patients,
    generate_base_patients_streaming,
    generator_stats,
    name_pool_stats,
)

# 已实现的子模块: 实际 import
from . import generator_variants
from .generator_variants import (
    HOMOPHONE_RATIO,
    MAX_VARIANTS_PER_RECORD,
    UNCOMMON_CHAR_RATIO,
    VARIANT_SOURCE_SYSTEM,
    inject_homophone_variants,
    inject_uncommon_char_variants,
    inject_variants,
    variant_injection_stats,
)

# 已实现的子模块: 实际 import
from . import generator_traditional
from .generator_traditional import (
    MAX_VARIANTS_PER_RECORD_SEP,
    MAX_VARIANTS_PER_RECORD_TRAD,
    SEP_SOURCE_SYSTEM,
    SEPARATOR_RATIO,
    TRADITIONAL_RATIO,
    TRAD_SOURCE_SYSTEM,
    convert_name_to_simplified,
    convert_name_to_traditional,
    inject_separator_variants,
    inject_traditional_and_separator,
    inject_traditional_variants,
    make_separator_variant,
    traditional_injection_stats,
)

# 已实现的子模块: 实际 import
from . import generator_ocr
from .generator_ocr import (
    MAX_VARIANTS_PER_RECORD_OCR,
    OCR_CONFUSION_GROUPS,
    OCR_CONFUSION_TABLE,
    OCR_RATIO,
    OCR_SOURCE_SYSTEM,
    compute_ocr_options,
    count_ocr_confusables,
    has_ocr_confusable,
    inject_ocr_variants,
    make_ocr_confusion_name,
    ocr_injection_stats,
)

# 已实现的子模块: 实际 import
from . import store
from .store import (
    DEFAULT_BATCH_SIZE,
    EMPIStats,
    EMPIStore,
)


def __getattr__(name: str):
    """惰性加载未实现的子模块,首次访问时才尝试 import。"""
    if name in _LAZY_SUBMODULES:
        from importlib import import_module

        full = f"{__name__}.{name}"
        mod = import_module(full)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_SUBMODULES))


__all__ = [
    # 子模块
    "schema",
    "generator",
    "generator_variants",
    "generator_traditional",
    "generator_ocr",
    "store",
    # schema 对外 API
    "MatchLevel",
    "MatchCandidate",
    "PatientRecord",
    "SchemaError",
    "ID_CARD_PATTERN",
    "PHONE_PATTERN",
    "GENDER_VALUES",
    "new_pid",
    "utc_now",
    "validate_id_card_checksum",
    # generator 对外 API
    "REGION_CODES",
    "PHONE_PREFIXES",
    "SOURCE_SYSTEMS",
    "GENDERS",
    "DEFAULT_BIRTH_DATE_RANGE",
    "ID_CARD_PROBABILITY",
    "PHONE_PROBABILITY",
    "MINORITY_NAME_PROBABILITY",
    "generate_base_patients",
    "generate_base_patients_streaming",
    "generator_stats",
    "name_pool_stats",
    # generator_variants 对外 API
    "UNCOMMON_CHAR_RATIO",
    "HOMOPHONE_RATIO",
    "VARIANT_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD",
    "inject_uncommon_char_variants",
    "inject_homophone_variants",
    "inject_variants",
    "variant_injection_stats",
    # generator_traditional 对外 API
    "TRADITIONAL_RATIO",
    "SEPARATOR_RATIO",
    "TRAD_SOURCE_SYSTEM",
    "SEP_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD_TRAD",
    "MAX_VARIANTS_PER_RECORD_SEP",
    "convert_name_to_traditional",
    "convert_name_to_simplified",
    "make_separator_variant",
    "inject_traditional_variants",
    "inject_separator_variants",
    "inject_traditional_and_separator",
    "traditional_injection_stats",
    # generator_ocr 对外 API
    "OCR_RATIO",
    "OCR_SOURCE_SYSTEM",
    "MAX_VARIANTS_PER_RECORD_OCR",
    "OCR_CONFUSION_TABLE",
    "OCR_CONFUSION_GROUPS",
    "compute_ocr_options",
    "has_ocr_confusable",
    "count_ocr_confusables",
    "make_ocr_confusion_name",
    "inject_ocr_variants",
    "ocr_injection_stats",
    # store 对外 API
    "EMPIStore",
    "EMPIStats",
    "DEFAULT_BATCH_SIZE",
]

__version_sub__ = "0.1.0"
