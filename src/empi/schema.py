"""主索引(EMPI)数据模型.

本模块定义前台/自助机端『健康卡跨院主索引』所需的核心数据模型:

    * :class:`MatchLevel`          匹配等级枚举(L1 精确 / L2 强 / L3 模糊)
    * :class:`PatientRecord`       主索引档案记录(Pydantic BaseModel)
    * :class:`MatchCandidate`      候选匹配结果(轻量 dataclass)
    * :class:`SchemaError`         业务字段校验失败异常

设计原则:
    * **零运行时副作用** —— 纯数据类,不在构造时打数据库/打网络。
    * **校验集中在 Pydantic** —— 身份证号、出生日期、姓名长度等
      在 BaseModel 校验期就被拦截,降低下游模块失败率。
    * **可序列化** —— 提供 ``to_storage_dict()`` / ``from_storage_row()``
      两个 SQLite 行/字典互转方法,供 :mod:`src.empi.store` 直接使用。
    * **不依赖 LLM** —— 全部为确定性规则 + 类型约束。

字段约定:
    * ``pid``            UUID4 字符串主键(主索引唯一 ID,跨院/跨系统不变)
    * ``id_card``        18 位身份证号(可含末尾大小写 'X',存储时归一为大写)
    * ``name``           原始姓名(未做归一化,前端展示/审计用)
    * ``name_pinyin``    姓名全拼(无声调、base 形式),列表便于按 token 比较
    * ``name_initials``  姓名前缀首字母串(空串允许)
    * ``birth_date``     出生日期(可缺失,如港澳/外籍)
    * ``gender``         'M' / 'F' / 'U'(unknown) / '' (未填)
    * ``phone``          11 位手机号(可缺失)
    * ``source_system``  来源系统标签(如 'his_central'、'variant_injector'、'ocr_injector')
    * ``created_at``     记录创建时间(UTC,带时区)
    * ``is_active``      是否有效档案(被合并/注销后置 False)
    * ``linked_pid``     变体注入/合并时指向原档案(主索引无变体时为 None)
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

__all__ = [
    "MatchLevel",
    "PatientRecord",
    "MatchCandidate",
    "SchemaError",
    "ID_CARD_PATTERN",
    "PHONE_PATTERN",
    "GENDER_VALUES",
    "new_pid",
    "utc_now",
]


# ---------------------------------------------------------------------------
# 常量 / 工具
# ---------------------------------------------------------------------------

# 18 位身份证号:前 17 位数字 + 末位数字或 X
ID_CARD_PATTERN = re.compile(r"^\d{17}[\dXx]$")

# 11 位手机号(国内 1 开头)
PHONE_PATTERN = re.compile(r"^1\d{10}$")

# 合法性别枚举(空串表示未填)
GENDER_VALUES = frozenset({"", "M", "F", "U"})

# 姓名长度边界(纯 CJK 姓名 2–6 字,极少数民族姓名可长至 12+;给出宽容范围)
NAME_MIN_LEN = 1
NAME_MAX_LEN = 32

# 出生日期合理区间(主索引为活人,1900-01-01 ~ 当天,给一点未来宽容)
BIRTH_DATE_MIN = date(1900, 1, 1)
BIRTH_DATE_MAX = date.today().replace(year=date.today().year + 1) if False else date.today()


def new_pid() -> str:
    """生成新主键(UUID4 字符串)。

    主索引的 pid 跨院/跨系统保持稳定,这里用 UUID4 避免对真实姓名/身份证
    散列泄露,又保证分布式下零冲突。
    """
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """返回带 UTC 时区的当前时间(供 ``created_at`` 默认值)。"""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class SchemaError(ValueError):
    """数据模型业务校验失败。

    与 Pydantic ``ValidationError`` 区分:本异常表示『业务口径』违规
    (如姓名长度、身份证号校验位),通常在 ``model_validator``/``field_validator``
    之外被 :func:`validate_id_card_checksum` 等工具函数抛出。
    """


# ---------------------------------------------------------------------------
# 匹配等级
# ---------------------------------------------------------------------------


class MatchLevel(str, Enum):
    """匹配等级,字符串值便于序列化到 SQLite / JSON / Markdown。

    等级越高表示越确定:
        * ``L1_EXACT``  身份证号完全一致(置信度最高,直接接受)
        * ``L2_STRONG`` 拼音+出生日期+性别三项强匹配(置信度高,需前台二次确认)
        * ``L3_FUZZY``  模糊匹配(置信度中,需前台人工复核)
    """

    L1_EXACT = "L1"
    L2_STRONG = "L2"
    L3_FUZZY = "L3"

    def __str__(self) -> str:  # noqa: D401
        return self.value


# ---------------------------------------------------------------------------
# 身份证号校验位算法
# ---------------------------------------------------------------------------

# 加权因子(GB 11643-1999)
_ID_CARD_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
# 校验码映射
_ID_CARD_CHECK_CODES = ("1", "0", "X", "9", "8", "7", "6", "5", "4", "3", "2")


def validate_id_card_checksum(id_card: str) -> bool:
    """校验 18 位身份证号最后一位校验位是否正确。

    严格按 GB 11643-1999 计算:
        1. 前 17 位数字分别乘以权重 [7,9,10,5,8,4,2,1,6,3,7,9,10,5,8,4,2]
        2. 求和后 mod 11
        3. 以查表得到校验位(0→'1', 1→'0', ..., 10→'2')

    Args:
        id_card: 18 位身份证号字符串(末位大小写均可)。

    Returns:
        True 表示校验位正确;False 表示不合法。
    """
    if not isinstance(id_card, str):
        return False
    s = id_card.strip().upper()
    if not ID_CARD_PATTERN.match(s):
        return False
    digits = s[:17]
    expected = s[17]
    if not digits.isdigit():
        return False
    total = sum(int(d) * w for d, w in zip(digits, _ID_CARD_WEIGHTS))
    return _ID_CARD_CHECK_CODES[total % 11] == expected


# ---------------------------------------------------------------------------
# PatientRecord
# ---------------------------------------------------------------------------


class PatientRecord(BaseModel):
    """主索引档案记录。

    使用 Pydantic v2 BaseModel,提供强类型字段 + 校验器 + 序列化辅助。

    字段语义:
        * ``pid``             全局唯一主键(UUID4 字符串),由 :func:`new_pid` 生成
        * ``id_card``         18 位身份证号(末位 X 接受大小写,会归一为大写)
        * ``name``            原始姓名(未归一化,保留少数民族中点/全角字符)
        * ``name_pinyin``     姓名全拼 base 形式(无声调,空格分隔或 list 元素)
        * ``name_initials``   姓名拼音首字母串(无音调、无空格)
        * ``birth_date``      出生日期(可缺失,港澳/外籍)
        * ``gender``          'M' / 'F' / 'U' / '' (空)
        * ``phone``           11 位手机号(可缺失)
        * ``source_system``   来源系统标签
        * ``created_at``      记录创建时间(UTC,带时区)
        * ``is_active``       档案是否有效
        * ``linked_pid``      变体档案指向原档案(主索引无变体时为 None)
    """

    model_config = ConfigDict(
        # 允许从 ORM/dict 直接构造
        from_attributes=True,
        # 字段赋值时验证
        validate_assignment=True,
        # 允许任意 str 字段被裁剪
        str_strip_whitespace=True,
        # 禁止未知字段(早期发现问题)
        extra="forbid",
    )

    pid: str = Field(default_factory=new_pid, description="UUID4 主键")
    id_card: Optional[str] = Field(default=None, description="18 位身份证号")
    name: str = Field(..., min_length=NAME_MIN_LEN, max_length=NAME_MAX_LEN)
    name_pinyin: List[str] = Field(
        default_factory=list,
        description="姓名全拼 base 形式(无声调),按 token 列表",
    )
    name_initials: str = Field(default="", description="姓名拼音首字母串")
    birth_date: Optional[date] = Field(default=None, description="出生日期")
    gender: str = Field(default="", description="性别: M/F/U/空")
    phone: Optional[str] = Field(default=None, description="11 位手机号")
    source_system: str = Field(default="unknown", min_length=1, max_length=64)
    created_at: datetime = Field(default_factory=utc_now, description="创建时间(UTC)")
    is_active: bool = Field(default=True, description="档案是否有效")
    linked_pid: Optional[str] = Field(
        default=None,
        description="变体档案指向原档案(主索引无变体时为 None)",
    )

    # ------------------------------------------------------------------
    # 字段校验器
    # ------------------------------------------------------------------

    @field_validator("id_card")
    @classmethod
    def _check_id_card(cls, v: Optional[str]) -> Optional[str]:
        """身份证号校验: 必填时须严格 18 位 + 校验位正确,归一为大写。"""
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("id_card must be str or None")
        s = v.strip()
        if not s:
            return None
        if not ID_CARD_PATTERN.match(s.upper()):
            raise ValueError(f"id_card 格式不合法(需 18 位数字+X): {v!r}")
        if not validate_id_card_checksum(s):
            raise ValueError(f"id_card 校验位不正确: {v!r}")
        return s.upper()

    @field_validator("phone")
    @classmethod
    def _check_phone(cls, v: Optional[str]) -> Optional[str]:
        """手机号校验: 必填时须严格 11 位且以 1 开头。"""
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("phone must be str or None")
        s = v.strip()
        if not s:
            return None
        if not PHONE_PATTERN.match(s):
            raise ValueError(f"phone 格式不合法(需 11 位 1 开头): {v!r}")
        return s

    @field_validator("gender")
    @classmethod
    def _check_gender(cls, v: str) -> str:
        """性别枚举校验。"""
        if v is None:
            return ""
        if not isinstance(v, str):
            raise ValueError("gender must be str")
        sv = v.strip().upper()
        if sv not in GENDER_VALUES:
            raise ValueError(
                f"gender 必须是 {sorted(GENDER_VALUES)} 之一, 得到 {v!r}"
            )
        return sv

    @field_validator("name_pinyin", mode="before")
    @classmethod
    def _check_name_pinyin(cls, v: Any) -> List[str]:
        """姓名全拼列表: 允许 str / list / None,统一转为 list[str]。

        接受情形:
            * None / []        → []
            * "wang xiao ming" → ["wang", "xiao", "ming"]  (按空白拆)
            * ["wang", "xiao"] → ["wang", "xiao"]
        """
        if v is None:
            return []
        if isinstance(v, str):
            parts = [p for p in v.strip().split() if p]
            return [p.lower() for p in parts]
        if isinstance(v, list):
            out: List[str] = []
            for item in v:
                if not isinstance(item, str):
                    raise ValueError(f"name_pinyin 元素必须为 str, 得到 {type(item).__name__}")
                s = item.strip().lower()
                if s:
                    out.append(s)
            return out
        raise ValueError(f"name_pinyin 类型不支持: {type(v).__name__}")

    @field_validator("name_initials")
    @classmethod
    def _check_name_initials(cls, v: str) -> str:
        """姓名首字母: 自动转小写、去空白、限制长度。"""
        if v is None:
            return ""
        if not isinstance(v, str):
            raise ValueError("name_initials must be str")
        s = "".join(ch for ch in v.strip().lower() if ch.isalnum())
        if len(s) > NAME_MAX_LEN + 4:
            # 留 4 字符余量(复姓首字母可能比姓名长度+1)
            raise ValueError(f"name_initials 长度异常: {len(s)}")
        return s

    @field_validator("source_system")
    @classmethod
    def _check_source_system(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("source_system must be str")
        s = v.strip()
        if not s:
            raise ValueError("source_system 不能为空")
        if len(s) > 64:
            raise ValueError("source_system 长度不能超过 64")
        return s

    @field_validator("birth_date")
    @classmethod
    def _check_birth_date(cls, v: Optional[date]) -> Optional[date]:
        """出生日期合理范围: 1900-01-01 ~ 当天(不接受明显未来日期)。"""
        if v is None:
            return None
        if not isinstance(v, date):
            raise ValueError("birth_date must be date or None")
        if v < BIRTH_DATE_MIN:
            raise ValueError(f"birth_date 早于合理范围 {BIRTH_DATE_MIN}: {v}")
        if v > BIRTH_DATE_MAX:
            raise ValueError(f"birth_date 晚于今天: {v}")
        return v

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, v: datetime) -> datetime:
        """created_at 必填且为带时区 datetime;无时区时按 UTC 补全。"""
        if not isinstance(v, datetime):
            raise ValueError("created_at must be datetime")
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v

    @field_validator("pid", "linked_pid")
    @classmethod
    def _check_pid(cls, v: Optional[str]) -> Optional[str]:
        """pid 格式(粗校验): UUID4 36 字符。"""
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("pid must be str or None")
        s = v.strip()
        if not s:
            return None
        if len(s) > 64:
            raise ValueError("pid 长度异常")
        return s

    # ------------------------------------------------------------------
    # 模型级校验
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def _check_consistency(self) -> "PatientRecord":
        """整体一致性检查: linked_pid 不能等于自身 pid(防止自指)。"""
        if self.linked_pid is not None and self.linked_pid == self.pid:
            raise ValueError("linked_pid 不能等于自身 pid")
        return self

    # ------------------------------------------------------------------
    # 序列化(供 SQLite 落库 / 跨进程通信)
    # ------------------------------------------------------------------

    def to_storage_dict(self) -> dict:
        """序列化为可写入 SQLite 的 dict。

        关键转换:
            * ``name_pinyin`` (list) → 空格分隔字符串
            * ``birth_date`` (date) → ISO 'YYYY-MM-DD'
            * ``created_at`` (datetime) → ISO 'YYYY-MM-DDTHH:MM:SS.fff+00:00'
        """
        return {
            "pid": self.pid,
            "id_card": self.id_card,
            "name": self.name,
            "name_pinyin": " ".join(self.name_pinyin) if self.name_pinyin else "",
            "name_initials": self.name_initials,
            "birth_date": self.birth_date.isoformat() if self.birth_date else None,
            "gender": self.gender,
            "phone": self.phone,
            "source_system": self.source_system,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "is_active": 1 if self.is_active else 0,
            "linked_pid": self.linked_pid,
        }

    @classmethod
    def from_storage_row(cls, row: dict) -> "PatientRecord":
        """从 SQLite 行(已 SELECT *)还原为 PatientRecord。

        Args:
            row: 列名 → 取值的 dict,需含 ``to_storage_dict`` 输出的全部键。
        """
        kwargs: dict[str, Any] = {}
        for k, v in row.items():
            if k == "name_pinyin":
                kwargs[k] = "" if v is None else str(v)
            elif k == "birth_date":
                kwargs[k] = None if v in (None, "") else date.fromisoformat(str(v))
            elif k == "created_at":
                if v in (None, ""):
                    kwargs[k] = utc_now()
                else:
                    kwargs[k] = datetime.fromisoformat(str(v))
            elif k == "is_active":
                kwargs[k] = bool(int(v)) if v not in (None, "") else True
            else:
                kwargs[k] = v
        return cls(**kwargs)

    def short_id(self, n: int = 4) -> str:
        """返回 pid 末尾 n 个字符,便于前台提示(避免暴露完整 UUID)。"""
        if not self.pid:
            return ""
        return self.pid[-n:] if len(self.pid) >= n else self.pid


# ---------------------------------------------------------------------------
# MatchCandidate
# ---------------------------------------------------------------------------


@dataclass
class MatchCandidate:
    """匹配候选(轻量 dataclass,不强制 Pydantic 以便热路径高效构造)。

    Attributes:
        patient:        命中的主索引记录
        score:          综合相似度(0.0 ~ 1.0)
        level:          匹配等级(:class:`MatchLevel`)
        reasons:        命中原因列表,如 ``['id_card_exact']``、
                        ``['pinyin_exact','birth_date_match','gender_match']``
        name_pinyin_sim: 姓名拼音相似度(0.0 ~ 1.0,L3 命中时供调试)
        birth_date_proximity: 出生日期差距分(0.0 ~ 0.10)
        gender_match:   性别是否一致
    """

    patient: PatientRecord
    score: float = 0.0
    level: MatchLevel = MatchLevel.L3_FUZZY
    reasons: List[str] = field(default_factory=list)
    name_pinyin_sim: float = 0.0
    birth_date_proximity: float = 0.0
    gender_match: bool = False

    def __post_init__(self) -> None:
        # 夹紧 score 到 [0, 1]
        if self.score < 0.0:
            self.score = 0.0
        elif self.score > 1.0:
            self.score = 1.0
        # reasons 统一为 list
        if self.reasons is None:
            self.reasons = []
        if not isinstance(self.reasons, list):
            self.reasons = [str(self.reasons)]
        # 强制 level 为 MatchLevel 枚举
        if not isinstance(self.level, MatchLevel):
            try:
                self.level = MatchLevel(self.level)
            except Exception as e:  # noqa: BLE001
                raise SchemaError(
                    f"level 必须是 MatchLevel 枚举, 得到 {self.level!r}"
                ) from e

    def short_pid(self, n: int = 4) -> str:
        return self.patient.short_id(n)

    def short_name(self, max_len: int = 4) -> str:
        """返回脱敏姓名(保留姓,余下用 * 代替)。"""
        if not self.patient.name:
            return ""
        if len(self.patient.name) <= 1:
            return self.patient.name
        return self.patient.name[0] + "*" * min(max_len - 1, len(self.patient.name) - 1)


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组 Pydantic / dataclass 自测,全部通过返回 True。"""
    from pydantic import ValidationError

    print("--- PatientRecord 字段校验 ---")
    ok = True

    # 合法记录
    try:
        rec = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1949, 12, 31),
            gender="M",
            phone="13800000000",
            source_system="his_central",
        )
        print(f"  [PASS] 合法记录构造成功: pid={rec.short_id()} 姓名={rec.name}")
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] 合法记录构造失败: {e}")
        ok = False

    # 合法:无身份证号
    try:
        rec2 = PatientRecord(name="买买提艾力", source_system="ocr_injector")
        print(f"  [PASS] 无身份证号记录合法: pid={rec2.short_id()}")
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] 无身份证号记录应合法: {e}")
        ok = False

    # 合法:不合法身份证号应失败
    try:
        PatientRecord(name="张三", id_card="110105194912310020")  # 校验位错
        print("  [FAIL] 不合法身份证号校验位应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 不合法身份证号(校验位错)被拦截")

    # 合法:格式不对身份证号应失败
    try:
        PatientRecord(name="张三", id_card="12345")
        print("  [FAIL] 短身份证号应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 短身份证号被拦截")

    # 合法:身份证号大小写归一
    try:
        rec3 = PatientRecord(name="张三", id_card="11010519491231002x")
        if rec3.id_card == "11010519491231002X":
            print("  [PASS] 身份证号大小写归一为 X")
        else:
            print(f"  [FAIL] 身份证号大小写未归一: {rec3.id_card!r}")
            ok = False
    except ValidationError as e:
        print(f"  [FAIL] 大写 X 身份证号应合法: {e}")
        ok = False

    # 合法:出生日期未来应失败
    try:
        PatientRecord(name="张三", birth_date=date(2999, 1, 1))
        print("  [FAIL] 未来出生日期应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 未来出生日期被拦截")

    # 合法:出生日期过远过去应失败
    try:
        PatientRecord(name="张三", birth_date=date(1800, 1, 1))
        print("  [FAIL] 1800 出生日期应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 1800 出生日期被拦截")

    # 合法:姓名过长应失败
    try:
        PatientRecord(name="x" * 100)
        print("  [FAIL] 100 字符姓名应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 100 字符姓名被拦截")

    # 合法:姓名空应失败
    try:
        PatientRecord(name="")
        print("  [FAIL] 空姓名应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 空姓名被拦截")

    # 合法:手机号格式不对应失败
    try:
        PatientRecord(name="张三", phone="12345")
        print("  [FAIL] 短手机号应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 短手机号被拦截")

    # 合法:手机号以非 1 开头应失败
    try:
        PatientRecord(name="张三", phone="23800000000")
        print("  [FAIL] 2 开头手机号应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 2 开头手机号被拦截")

    # 合法:性别异常应失败
    try:
        PatientRecord(name="张三", gender="X")
        print("  [FAIL] 性别 X 应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 性别 X 被拦截")

    # 合法:性别小写归一
    try:
        rec4 = PatientRecord(name="张三", gender="m")
        if rec4.gender == "M":
            print("  [PASS] 性别小写 m 归一为 M")
        else:
            print(f"  [FAIL] 性别小写未归一: {rec4.gender!r}")
            ok = False
    except ValidationError as e:
        print(f"  [FAIL] 小写 m 性别应合法: {e}")
        ok = False

    # 合法:source_system 空应失败
    try:
        PatientRecord(name="张三", source_system="")
        print("  [FAIL] 空 source_system 应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] 空 source_system 被拦截")

    # 合法:linked_pid 自指应失败
    fixed_pid = "00000000-0000-4000-8000-000000000001"
    try:
        PatientRecord(name="张三", pid=fixed_pid, linked_pid=fixed_pid)
        print("  [FAIL] linked_pid 自指应抛 ValidationError")
        ok = False
    except ValidationError:
        print("  [PASS] linked_pid 自指被拦截")

    # 合法:name_pinyin 接受 str / list
    try:
        rec5 = PatientRecord(name="王晓明", name_pinyin="wang xiao ming")
        if rec5.name_pinyin == ["wang", "xiao", "ming"]:
            print("  [PASS] name_pinyin 接受空格分隔字符串")
        else:
            print(f"  [FAIL] name_pinyin 字符串解析: {rec5.name_pinyin!r}")
            ok = False
    except ValidationError as e:
        print(f"  [FAIL] name_pinyin 字符串应合法: {e}")
        ok = False

    print()
    print("--- to_storage_dict / from_storage_row 往返 ---")
    rec_a = PatientRecord(
        name="陈大文",
        id_card="11010519491231002X",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=date(1949, 12, 31),
        gender="F",
        phone="13900000000",
        source_system="his_central",
    )
    d = rec_a.to_storage_dict()
    if d["name_pinyin"] == "chen da wen" and d["birth_date"] == "1949-12-31" and d["is_active"] == 1:
        print("  [PASS] to_storage_dict 字段正确")
    else:
        print(f"  [FAIL] to_storage_dict: {d}")
        ok = False

    rec_b = PatientRecord.from_storage_row(d)
    if (
        rec_b.pid == rec_a.pid
        and rec_b.name == rec_a.name
        and rec_b.name_pinyin == rec_a.name_pinyin
        and rec_b.birth_date == rec_a.birth_date
        and rec_b.gender == rec_a.gender
        and rec_b.is_active == rec_a.is_active
    ):
        print("  [PASS] from_storage_row 往返一致")
    else:
        print(
            f"  [FAIL] 往返不一致: a={rec_a.model_dump()} b={rec_b.model_dump()}"
        )
        ok = False

    print()
    print("--- MatchCandidate ---")
    cand = MatchCandidate(
        patient=rec_a,
        score=0.92,
        level=MatchLevel.L2_STRONG,
        reasons=["pinyin_exact", "birth_date_match", "gender_match"],
    )
    if cand.score == 0.92 and cand.level is MatchLevel.L2_STRONG and len(cand.reasons) == 3:
        print(f"  [PASS] MatchCandidate 构造: level={cand.level} score={cand.score}")
    else:
        print(f"  [FAIL] MatchCandidate 异常: {cand}")
        ok = False

    # 夹紧 score
    cand2 = MatchCandidate(patient=rec_a, score=1.5, level="L3")
    if cand2.score == 1.0 and cand2.level is MatchLevel.L3_FUZZY:
        print(f"  [PASS] score 夹紧 + level 字符串归一: {cand2.score} {cand2.level}")
    else:
        print(f"  [FAIL] 夹紧/归一异常: {cand2.score} {cand2.level}")
        ok = False

    if cand2.short_pid() == rec_a.pid[-4:]:
        print(f"  [PASS] short_pid: {cand2.short_pid()}")
    else:
        print(f"  [FAIL] short_pid: {cand2.short_pid()!r} vs {rec_a.pid[-4:]!r}")
        ok = False

    if cand2.short_name() == "陈**":
        print(f"  [PASS] short_name: {cand2.short_name()}")
    else:
        print(f"  [FAIL] short_name: {cand2.short_name()!r} vs '陈**'")
        ok = False

    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys

    print("=== src.empi.schema self-test ===")
    success = _self_test()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)
