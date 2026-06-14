"""拼音处理子包.

负责汉字→拼音/声母、姓氏多音字锁定、同音字反向索引。

对外接口
--------

- :func:`name_to_pinyin`  全拼+首字母+候选集
- :func:`name_to_pinyin_initials`  仅返回首字母
- :func:`char_pinyin_options`  单字 base 拼音候选
- :func:`detect_surname`  姓氏识别
- :func:`get_surname_base` / :func:`get_surname_with_tone`  姓氏查表
- :func:`is_known_surname` / :func:`list_known_surnames`  姓氏表查询
- :func:`build_homophone_table`  构建同音字表 ``{pinyin: [chars]}``
- :func:`expand_homophones`  给定拼音/汉字查同音字
- :func:`get_char_pinyins`  单字 → 所有 base 拼音
- :func:`phonetic_neighbors`  给定姓名生成近音/近形候选
- :func:`add_ocr_confusion`  运行时注入 OCR 误差字对
"""

from __future__ import annotations

from . import converter
from . import homophone
from . import surname_pronunciation
from .converter import (
    char_pinyin_options,
    detect_surname,
    name_to_pinyin,
    name_to_pinyin_initials,
)
from .homophone import (
    add_ocr_confusion,
    build_homophone_table,
    expand_homophones,
    get_char_pinyins,
    homophone_table_stats,
    phonetic_neighbors,
)
from .surname_pronunciation import (
    COMPOUND_SURNAME_BASE,
    SURNAME_BASE_LOCK,
    SURNAME_PINYIN_LOCK,
    get_surname_base,
    get_surname_with_tone,
    is_known_surname,
    list_compound_surnames,
    list_known_surnames,
    stats as surname_stats,
)

__all__ = [
    # 子模块
    "converter",
    "surname_pronunciation",
    "homophone",
    # converter 接口
    "name_to_pinyin",
    "name_to_pinyin_initials",
    "char_pinyin_options",
    "detect_surname",
    # surname_pronunciation 接口
    "get_surname_base",
    "get_surname_with_tone",
    "is_known_surname",
    "list_known_surnames",
    "list_compound_surnames",
    "surname_stats",
    "COMPOUND_SURNAME_BASE",
    "SURNAME_BASE_LOCK",
    "SURNAME_PINYIN_LOCK",
    # homophone 接口
    "build_homophone_table",
    "expand_homophones",
    "get_char_pinyins",
    "phonetic_neighbors",
    "add_ocr_confusion",
    "homophone_table_stats",
]

__version_sub__ = "0.1.0"
