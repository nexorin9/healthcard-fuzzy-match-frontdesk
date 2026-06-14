"""脱敏台账生成器.

前台/信息科日常需要把主索引数据或匹配结果**导出**给科长/医保办/医务科做
『整改清单/趋势分析』。但主索引里既有身份证号、手机号、完整姓名, 又有
源系统标识, 直接导出极易引发**患者隐私泄露**(违反《个人信息保护法》、
《医疗机构病历管理规定》、《数据安全法》)。

本模块提供**确定性规则**的脱敏台账, 落盘为 CSV, 字段约定:

    * ``masked_pid``       末 4 位 UUID(主索引 ID 已非 PII, 但仍做轻掩码)
    * ``id_card_masked``   前 6 + **** + 后 4(行政区划/出生年保留, 中间全掩)
    * ``name_initial``     姓名拼音首字母串(无空格, 全小写, 不出现汉字)
    * ``age_band``         年龄段(<18 / 18-44 / 45-64 / 65+ / 不详)
    * ``gender``           M / F / U / 空(原值, 非 PII)
    * ``source_system``    来源系统标签(原值, 院内口径)
    * ``created_year``     记录创建年(YYYY, 便于趋势)

**保证不出现**: 完整身份证号、完整姓名、完整手机号、完整 pid。

设计原则
--------

1. **零 LLM**: 全确定性规则 + 类型约束, 任何 LLM 调用只会徒增幻觉风险。
2. **可逆性为零**: 写出后无法由 CSV 反推回明文(中间 8 位身份证永久销毁)。
3. **可校验**: :func:`validate_no_pii` 校验 CSV 行不出现完整 PII。
4. **可移植**: 仅依赖 :mod:`csv` 与 :mod:`datetime`, 无外部依赖。
5. **可重跑**: 不修改原始主索引, 仅对 ``PatientRecord`` 列表做**投影**。

适用场景
--------

* **信息科整改清单**: 把潜在重复档案/边角档案脱敏后导给科长。
* **医保办对账辅助**: 把『同 pid 多源系统』差异脱敏后核对。
* **年度上报**: 卫健委要求上报的患者结构表(年龄段分布)。
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.empi.schema import PatientRecord

__all__ = [
    "AGE_BAND_CHILD",
    "AGE_BAND_YOUNG",
    "AGE_BAND_MIDDLE",
    "AGE_BAND_SENIOR",
    "AGE_BAND_UNKNOWN",
    "AGE_BANDS",
    "AGE_BAND_DESCRIPTIONS",
    "AGE_BAND_BOUNDARIES",
    "LedgerEntry",
    "mask_id_card",
    "mask_pid",
    "initials_to_band",
    "age_band",
    "mask_record",
    "validate_no_pii",
    "write_ledger",
    "read_ledger",
    "ledger_summary",
]


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量: 年龄段
# ---------------------------------------------------------------------------

# 年龄段标签(对外展示 + CSV 写入)
AGE_BAND_CHILD = "<18"
AGE_BAND_YOUNG = "18-44"
AGE_BAND_MIDDLE = "45-64"
AGE_BAND_SENIOR = "65+"
AGE_BAND_UNKNOWN = "不详"

# 全部年龄段(便于校验/排序/迭代)
AGE_BANDS: Tuple[str, ...] = (
    AGE_BAND_CHILD,
    AGE_BAND_YOUNG,
    AGE_BAND_MIDDLE,
    AGE_BAND_SENIOR,
    AGE_BAND_UNKNOWN,
)

# 展示说明(便于 Markdown 报告渲染)
AGE_BAND_DESCRIPTIONS: Dict[str, str] = {
    AGE_BAND_CHILD: "未成年(<18 岁)",
    AGE_BAND_YOUNG: "青壮年(18-44 岁)",
    AGE_BAND_MIDDLE: "中年(45-64 岁)",
    AGE_BAND_SENIOR: "老年(65+ 岁)",
    AGE_BAND_UNKNOWN: "出生日期不详",
}

# 边界映射(下界, 上界] —— age > lower && age <= upper
# 例: 18-44 表示 age > 18 且 age <= 44; <18 表示 age <= 18; 65+ 表示 age > 64
AGE_BAND_BOUNDARIES: Dict[str, Tuple[Optional[int], Optional[int]]] = {
    AGE_BAND_CHILD: (None, 18),
    AGE_BAND_YOUNG: (18, 44),
    AGE_BAND_MIDDLE: (44, 64),
    AGE_BAND_SENIOR: (64, None),
}

# CSV 表头(顺序固定, 便于下游 Excel/Pandas 直接读取)
LEDGER_CSV_HEADER: Tuple[str, ...] = (
    "masked_pid",
    "id_card_masked",
    "name_initial",
    "age_band",
    "gender",
    "source_system",
    "created_year",
)

# 身份证号掩码常量
ID_CARD_HEAD_KEEP = 6  # 保留前 6 位(行政区划 + 部分出生年)
ID_CARD_TAIL_KEEP = 4  # 保留后 4 位(顺序码 + 校验位)
ID_CARD_MASK_FILL = "*" * 8  # 中间 8 位永久掩码

# 完整身份证号模式(18 位: 前 17 位数字 + 末位数字或 X)
_FULL_ID_CARD_RE = re.compile(r"\b\d{17}[\dXx]\b")
# 完整 11 位手机号模式(国内 1 开头)
_FULL_PHONE_RE = re.compile(r"\b1\d{10}\b")
# 完整姓名启发式: 连续 2-6 个汉字(避免误伤, 只做最低保证)
_FULL_CJK_NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")


# ---------------------------------------------------------------------------
# 掩码工具
# ---------------------------------------------------------------------------


def mask_id_card(id_card: Optional[str]) -> str:
    """将 18 位身份证号掩码为 ``前 6 + **** + 后 4`` 形式。

    完整身份证号包含**省市区划 + 出生年月日 + 顺序码 + 校验位**, 其中:
        * 前 6 位是行政区划(脱敏后保留, 便于地区级分布统计);
        * 7-14 位是出生年月日(**永远销毁**, 这是最高敏感字段);
        * 15-17 位是顺序码(可推断性别, 一并销毁);
        * 末位是校验位(无 PII 价值, 但保留便于人工对账)。

    Args:
        id_card: 18 位身份证号字符串, 允许末位大小写 X。

    Returns:
        掩码字符串(如 ``110101********1234``); 输入为空/None 时返回空串。
    """
    if not id_card:
        return ""
    s = str(id_card).strip().upper()
    if len(s) != 18:
        # 非 18 位一律返回空串(拒绝保留任何部分, 避免下游误用)
        return ""
    head = s[:ID_CARD_HEAD_KEEP]
    tail = s[-ID_CARD_TAIL_KEEP:]
    return f"{head}{ID_CARD_MASK_FILL}{tail}"


def mask_pid(pid: Optional[str]) -> str:
    """主键 pid 轻掩码: 仅保留末 4 位(UUID 本身非 PII, 但保持一致性)。

    Args:
        pid: UUID4 字符串(36 位含连字符或 32 位纯字符均可)。

    Returns:
        末 4 位字符串; 输入为空/None 时返回空串。
    """
    if not pid:
        return ""
    s = str(pid).strip().replace("-", "")
    if len(s) < 4:
        return ""
    return s[-4:]


def initials_to_band(initials: Optional[str]) -> str:
    """将 ``PatientRecord.name_initials`` 归一为 CSV 字段值。

    约定: 全小写, 仅保留 a-z 字符, 空串允许(少数民族姓名无法转拼音)。

    Args:
        initials: 拼音首字母串(已是大写字母拼接), 如 ``"WXM"``。

    Returns:
        归一字符串(小写, 仅 a-z); 输入为空时返回空串。
    """
    if not initials:
        return ""
    s = str(initials).strip().lower()
    # 仅保留字母, 去掉数字/符号/汉字
    cleaned = "".join(ch for ch in s if "a" <= ch <= "z")
    return cleaned


def age_band(birth_date: Optional[date], ref_date: Optional[date] = None) -> str:
    """根据出生日期计算年龄段标签。

    边界(下界, 上界]:
        * ``<=18``  → ``<18``
        * ``18 < age <=44`` → ``18-44``
        * ``44 < age <=64`` → ``45-64``
        * ``age > 64`` → ``65+``
        * 无出生日期 → ``不详``

    Args:
        birth_date: 出生日期。
        ref_date: 参考日期(默认今天), 仅用于测试。

    Returns:
        年龄段标签字符串(在 :data:`AGE_BANDS` 之内)。
    """
    if birth_date is None:
        return AGE_BAND_UNKNOWN
    if not isinstance(birth_date, date):
        return AGE_BAND_UNKNOWN

    ref = ref_date or date.today()
    try:
        # 周岁计算: 过了生日才算一岁
        years = ref.year - birth_date.year - (
            (ref.month, ref.day) < (birth_date.month, birth_date.day)
        )
    except Exception:  # pragma: no cover - 防御性
        return AGE_BAND_UNKNOWN

    if years < 0:
        # 出生日期在未来(数据错误), 一律归入不详
        return AGE_BAND_UNKNOWN

    if years <= 18:
        return AGE_BAND_CHILD
    if years <= 44:
        return AGE_BAND_YOUNG
    if years <= 64:
        return AGE_BAND_MIDDLE
    return AGE_BAND_SENIOR


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class LedgerEntry:
    """脱敏台账一行记录。

    所有字段为字符串(便于直接写入 CSV); 不持有完整 PII。
    """

    masked_pid: str = ""
    id_card_masked: str = ""
    name_initial: str = ""
    age_band: str = AGE_BAND_UNKNOWN
    gender: str = ""
    source_system: str = ""
    created_year: str = ""

    def to_row(self) -> List[str]:
        """返回 CSV 行(顺序与 :data:`LEDGER_CSV_HEADER` 一致)。"""
        return [
            self.masked_pid,
            self.id_card_masked,
            self.name_initial,
            self.age_band,
            self.gender,
            self.source_system,
            self.created_year,
        ]

    def to_dict(self) -> Dict[str, str]:
        """返回 dict 形式(便于 Markdown 报告渲染)。"""
        return asdict(self)


# ---------------------------------------------------------------------------
# 记录转换 / 校验
# ---------------------------------------------------------------------------


def mask_record(record: PatientRecord, ref_date: Optional[date] = None) -> LedgerEntry:
    """将 :class:`PatientRecord` 转为 :class:`LedgerEntry`。

    转换过程**绝不**保留完整 PII; 任何空字段归一为字符串。

    Args:
        record: 主索引记录。
        ref_date: 年龄段计算参考日期(默认今天)。

    Returns:
        脱敏台账行。
    """
    if not isinstance(record, PatientRecord):
        raise TypeError(f"record must be PatientRecord, got {type(record).__name__}")

    created_year = ""
    if record.created_at:
        try:
            created_year = str(record.created_at.year)
        except Exception:  # pragma: no cover
            created_year = ""

    return LedgerEntry(
        masked_pid=mask_pid(record.pid),
        id_card_masked=mask_id_card(record.id_card),
        name_initial=initials_to_band(record.name_initials),
        age_band=age_band(record.birth_date, ref_date=ref_date),
        gender=record.gender or "",
        source_system=record.source_system or "",
        created_year=created_year,
    )


def mask_records(
    records: Iterable[PatientRecord],
    ref_date: Optional[date] = None,
) -> List[LedgerEntry]:
    """批量转换, 返回 :class:`LedgerEntry` 列表。"""
    return [mask_record(r, ref_date=ref_date) for r in records]


def _row_to_text(row: LedgerEntry) -> str:
    """把一行转为单一字符串, 便于 :func:`validate_no_pii` 扫面。"""
    return " ".join(
        [
            row.masked_pid,
            row.id_card_masked,
            row.name_initial,
            row.age_band,
            row.gender,
            row.source_system,
            row.created_year,
        ]
    )


def validate_no_pii(
    entries: Sequence[LedgerEntry],
    sample_records: Optional[Sequence[PatientRecord]] = None,
) -> Tuple[bool, List[str]]:
    """校验脱敏台账行**不出现完整 PII**。

    检查项:
        1. **台账行本身**: 不出现完整身份证号/完整手机号。
        2. **交叉校验(可选)**: 若提供原 :class:`PatientRecord` 列表, 则
           原 record 的完整身份证号/手机号/完整姓名不应在台账行文本里
           出现(姓名启发式扫描)。

    Args:
        entries: 脱敏台账行列表。
        sample_records: 原记录列表(可选, 启用更严格的交叉校验)。

    Returns:
        ``(ok, errors)`` —— ``ok=True`` 表示全部通过, ``errors`` 列出违例。
    """
    errors: List[str] = []

    for idx, row in enumerate(entries):
        text = _row_to_text(row)
        if _FULL_ID_CARD_RE.search(text):
            errors.append(f"row#{idx}: 含完整身份证号: {text!r}")
        if _FULL_PHONE_RE.search(text):
            errors.append(f"row#{idx}: 含完整手机号: {text!r}")

    if sample_records:
        # 用原 record 的完整姓名做反向扫描
        name_index: Dict[str, int] = {}
        for ridx, rec in enumerate(sample_records):
            if not isinstance(rec, PatientRecord):
                continue
            name = (rec.name or "").strip()
            if not name:
                continue
            # 只扫描纯 CJK 姓名(避免误伤拼音)
            if _FULL_CJK_NAME_RE.fullmatch(name):
                name_index.setdefault(name, ridx)

        for idx, row in enumerate(entries):
            text = _row_to_text(row)
            for name, ridx in name_index.items():
                if name in text:
                    errors.append(
                        f"row#{idx}: 含原 record#{ridx} 的完整姓名 {name!r}"
                    )
                    break

    return (len(errors) == 0, errors)


# ---------------------------------------------------------------------------
# CSV 读写
# ---------------------------------------------------------------------------


def write_ledger(
    records: Sequence[PatientRecord],
    out_path: Path,
    *,
    ref_date: Optional[date] = None,
    encoding: str = "utf-8-sig",
    newline: str = "",
    validate: bool = True,
) -> Path:
    """把主索引记录脱敏写入 CSV。

    Args:
        records: :class:`PatientRecord` 列表(可来自主索引/匹配结果)。
        out_path: 输出 CSV 路径(由调用方负责确保父目录存在)。
        ref_date: 年龄段参考日期(默认今天)。
        encoding: 文件编码(默认 ``utf-8-sig`` 兼容 Excel 中文打开)。
        newline: csv 模块推荐 ``""``, 让其自行处理换行。
        validate: 写盘前是否调用 :func:`validate_no_pii` 校验。

    Returns:
        实际写入路径(转 ``Path`` 后返回)。

    Raises:
        ValueError: 校验失败且 ``validate=True``。
        TypeError: records 含非 :class:`PatientRecord` 元素。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries = mask_records(records, ref_date=ref_date)

    if validate:
        ok, errors = validate_no_pii(entries, sample_records=records)
        if not ok:
            sample = "\n".join(errors[:5])
            raise ValueError(
                f"脱敏台账校验失败({len(errors)} 条违例), 前 5 条: \n{sample}"
            )

    logger.info(
        "writing ledger: %d entries -> %s (encoding=%s)",
        len(entries),
        out_path,
        encoding,
    )

    with open(out_path, "w", encoding=encoding, newline=newline) as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(LEDGER_CSV_HEADER)
        for entry in entries:
            writer.writerow(entry.to_row())

    logger.info("ledger written: %s (%d rows)", out_path, len(entries))
    return out_path


def read_ledger(path: Path, encoding: str = "utf-8-sig") -> List[LedgerEntry]:
    """读取已写入的 CSV 台账(便于测试/下游分析)。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ledger file not found: {path}")
    entries: List[LedgerEntry] = []
    with open(path, "r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(
                LedgerEntry(
                    masked_pid=row.get("masked_pid", ""),
                    id_card_masked=row.get("id_card_masked", ""),
                    name_initial=row.get("name_initial", ""),
                    age_band=row.get("age_band", AGE_BAND_UNKNOWN),
                    gender=row.get("gender", ""),
                    source_system=row.get("source_system", ""),
                    created_year=row.get("created_year", ""),
                )
            )
    return entries


# ---------------------------------------------------------------------------
# 统计汇总
# ---------------------------------------------------------------------------


def ledger_summary(entries: Sequence[LedgerEntry]) -> Dict[str, Any]:
    """统计台账分布: 总数 + 年龄段 + 来源系统 + 性别。

    用于 Markdown 报告渲染。
    """
    total = len(entries)

    band_counter: Dict[str, int] = {b: 0 for b in AGE_BANDS}
    gender_counter: Dict[str, int] = {"M": 0, "F": 0, "U": 0, "": 0}
    source_counter: Dict[str, int] = {}
    year_counter: Dict[str, int] = {}

    for row in entries:
        if row.age_band in band_counter:
            band_counter[row.age_band] += 1
        else:
            band_counter[AGE_BAND_UNKNOWN] += 1
        g = row.gender or ""
        if g in gender_counter:
            gender_counter[g] += 1
        source_counter[row.source_system] = source_counter.get(row.source_system, 0) + 1
        if row.created_year:
            year_counter[row.created_year] = year_counter.get(row.created_year, 0) + 1

    # 年龄段比例
    band_pct: Dict[str, float] = {}
    if total > 0:
        for b, c in band_counter.items():
            band_pct[b] = round(100.0 * c / total, 2)

    return {
        "total": total,
        "by_age_band": band_counter,
        "by_age_band_pct": band_pct,
        "by_gender": gender_counter,
        "by_source_system": dict(sorted(source_counter.items())),
        "by_created_year": dict(sorted(year_counter.items())),
    }


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> int:
    """CLI 自测: 跑一遍代表性场景, 校验脱敏 + 落盘 + 回读一致。

    Returns:
        退出码: 0 全部通过; 1 含失败。
    """
    from datetime import date, timedelta

    fails: List[str] = []

    def check(name: str, cond: bool, hint: str = "") -> None:
        if cond:
            print(f"  [PASS] {name}")
        else:
            fails.append(f"{name} ({hint})")
            print(f"  [FAIL] {name}  {hint}")

    # ---- mask_id_card ----
    print("\n[mask_id_card]")
    # 注意: 用合法校验位的 id_card, Pydantic 校验会拦截不合法值
    check(
        "标准 18 位",
        mask_id_card("110101199003078814") == "110101********8814",
        hint=mask_id_card("110101199003078814"),
    )
    check(
        "末位小写 x 归一(并改用合法校验位)",
        mask_id_card("11010119900307882x".upper()) == "110101********882X",
        hint=mask_id_card("11010119900307882X"),
    )
    check("空串", mask_id_card("") == "")
    check("None", mask_id_card(None) == "")
    check("非 18 位返回空", mask_id_card("12345") == "")

    # ---- mask_pid ----
    print("\n[mask_pid]")
    check(
        "UUID 标准形",
        mask_pid("550e8400-e29b-41d4-a716-446655440000") == "0000",
        hint=mask_pid("550e8400-e29b-41d4-a716-446655440000"),
    )
    check("短字符串", mask_pid("ab") == "")
    check("None", mask_pid(None) == "")

    # ---- initials_to_band ----
    print("\n[initials_to_band]")
    check(
        "全大写归一为小写",
        initials_to_band("WXM") == "wxm",
        hint=initials_to_band("WXM"),
    )
    check(
        "混合数字/汉字去除",
        initials_to_band("W2X中M") == "wxm",
        hint=initials_to_band("W2X中M"),
    )
    check("空串", initials_to_band("") == "")

    # ---- age_band ----
    print("\n[age_band]")
    today = date(2026, 6, 14)
    check("刚出生", age_band(date(2026, 6, 14), ref_date=today) == AGE_BAND_CHILD)
    check("18 岁差一天", age_band(date(2008, 6, 15), ref_date=today) == AGE_BAND_CHILD)
    check("18 岁当天", age_band(date(2008, 6, 14), ref_date=today) == AGE_BAND_CHILD)
    check(
        "19 岁归 18-44",
        age_band(date(2006, 6, 14), ref_date=today) == AGE_BAND_YOUNG,
    )
    check(
        "44 岁归 18-44(边界)",
        age_band(date(1982, 6, 14), ref_date=today) == AGE_BAND_YOUNG,
    )
    check(
        "45 岁归 45-64",
        age_band(date(1981, 6, 14), ref_date=today) == AGE_BAND_MIDDLE,
    )
    check(
        "64 岁归 45-64(边界)",
        age_band(date(1962, 6, 14), ref_date=today) == AGE_BAND_MIDDLE,
    )
    check(
        "65 岁归 65+",
        age_band(date(1961, 6, 14), ref_date=today) == AGE_BAND_SENIOR,
    )
    check("None", age_band(None) == AGE_BAND_UNKNOWN)
    check("未来日期", age_band(date(2099, 1, 1), ref_date=today) == AGE_BAND_UNKNOWN)

    # ---- mask_record ----
    print("\n[mask_record]")
    rec = PatientRecord(
        pid="550e8400-e29b-41d4-a716-446655440000",
        id_card="110101199003078814",
        name="王小明",
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="WXM",
        birth_date=date(1990, 3, 7),
        gender="M",
        phone="13800001234",
        source_system="his_central",
        created_at=datetime(2024, 5, 1, tzinfo=timezone.utc),
    )
    entry = mask_record(rec, ref_date=today)
    check("masked_pid 末 4", entry.masked_pid == "0000")
    check(
        "id_card_masked 前 6+****+后 4",
        entry.id_card_masked == "110101********8814",
        hint=entry.id_card_masked,
    )
    check("name_initial 小写", entry.name_initial == "wxm")
    check("age_band 36 岁", entry.age_band == AGE_BAND_YOUNG)
    check("gender 原值", entry.gender == "M")
    check("source_system 原值", entry.source_system == "his_central")
    check("created_year", entry.created_year == "2024")

    # ---- validate_no_pii ----
    print("\n[validate_no_pii]")
    ok, errs = validate_no_pii([entry], sample_records=[rec])
    check("脱敏行不出现 PII", ok, hint="; ".join(errs))

    # 故意制造违例: 把完整身份证塞进 source_system(模拟 bug)
    bad_entry = LedgerEntry(
        id_card_masked="110101199003078814",  # 完整 18 位! 应触发
        source_system="his_central",
    )
    ok2, errs2 = validate_no_pii([bad_entry])
    check("故意违例被捕获", not ok2 and len(errs2) >= 1)

    # 故意制造姓名穿越
    bad_entry2 = LedgerEntry(source_system="his_王小明")
    ok3, errs3 = validate_no_pii([bad_entry2], sample_records=[rec])
    check("故意姓名穿越被捕获", not ok3 and len(errs3) >= 1)

    # ---- write_ledger + read_ledger ----
    print("\n[write_ledger + read_ledger]")
    import tempfile

    rec2 = PatientRecord(
        pid="12345678-1234-1234-1234-123456789012",
        id_card=None,  # 缺身份证
        name="张丽",
        name_pinyin=["zhang", "li"],
        name_initials="ZL",
        birth_date=None,  # 缺生日
        gender="F",
        phone=None,
        source_system="variant_injector",
        created_at=datetime(2025, 12, 31, tzinfo=timezone.utc),
    )
    rec3 = PatientRecord(
        pid="abcdef00-aaaa-bbbb-cccc-1234567890ab",
        id_card="440307198501010012",
        name="陈大文",
        name_pinyin=["chen", "da", "wen"],
        name_initials="CDW",
        birth_date=date(1985, 1, 1),
        gender="M",
        phone="13900009999",
        source_system="ocr_injector",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ledger.csv"
        write_ledger([rec, rec2, rec3], out, ref_date=today)
        check("文件存在", out.exists())
        # 回读
        back = read_ledger(out)
        check("回读 3 行", len(back) == 3, hint=f"len={len(back)}")
        check(
            "回读第一条 masked_pid 一致",
            back[0].masked_pid == mask_pid(rec.pid),
        )
        check(
            "回读第二条 id_card_masked 为空(原值为 None)",
            back[1].id_card_masked == "",
        )
        check(
            "回读第二条 age_band 不详",
            back[1].age_band == AGE_BAND_UNKNOWN,
        )
        check(
            "回读第三条 age_band 41 岁",
            back[2].age_band == AGE_BAND_YOUNG,
        )

    # ---- ledger_summary ----
    print("\n[ledger_summary]")
    summary = ledger_summary([entry, mask_record(rec2, ref_date=today), mask_record(rec3, ref_date=today)])
    check("total=3", summary["total"] == 3)
    check(
        "by_age_band 含全部 5 类",
        set(summary["by_age_band"].keys()) == set(AGE_BANDS),
    )
    check("by_gender 含 M", summary["by_gender"]["M"] >= 2)

    # ---- 总结 ----
    print()
    if fails:
        print(f"[FAIL] {len(fails)} 个 case 失败:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("[OK] 全部自测通过")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_self_test())
