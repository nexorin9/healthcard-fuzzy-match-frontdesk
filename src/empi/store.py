"""主索引(EMPI) SQLite 内存存储与查询.

设计要点:
    * **内存数据库** (:memory:), 测试与 demo 全程无副作用,退出即销毁。
    * **建索引** (name_pinyin / name_initials / birth_date / gender /
      id_card), 主索引 10 万级规模下查询 < 100ms。
    * **批量插入** (executemany + 分批 1000), 流式 generator 输入友好。
    * **粗筛接口**: query_by_pinyin 在拼音/首字母/出生日期/性别上做
      初筛, 不做精确匹配, 供 :mod:`src.match.level2/3` 二次精筛。
    * **可切换落盘**: db_path 不为空时落盘 (file::memory:?cache=shared)
      或真文件, 用于 demo / audit 报告持久化。

不做:
    * 不做模糊匹配 (留给 match 引擎, 保持 store 层职责单一)
    * 不做并发控制 (单进程模型足够, 多线程场景交由调用方加锁)
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import PatientRecord

__all__ = [
    "EMPIStore",
    "EMPIStats",
    "DEFAULT_BATCH_SIZE",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_BATCH_SIZE = 1000

# 表 / 索引 DDL (集中维护, 便于后期做迁移)
_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS patients (
    pid             TEXT PRIMARY KEY,
    id_card         TEXT,
    name            TEXT NOT NULL,
    name_pinyin     TEXT,
    name_initials   TEXT,
    birth_date      TEXT,
    gender          TEXT,
    phone           TEXT,
    source_system   TEXT NOT NULL,
    created_at      TEXT,
    is_active       INTEGER NOT NULL DEFAULT 1,
    linked_pid      TEXT
);
"""

_INDEX_DDL = [
    "CREATE INDEX IF NOT EXISTS idx_patients_id_card       ON patients(id_card);",
    "CREATE INDEX IF NOT EXISTS idx_patients_name_pinyin    ON patients(name_pinyin);",
    "CREATE INDEX IF NOT EXISTS idx_patients_name_initials  ON patients(name_initials);",
    "CREATE INDEX IF NOT EXISTS idx_patients_birth_date     ON patients(birth_date);",
    "CREATE INDEX IF NOT EXISTS idx_patients_gender         ON patients(gender);",
    "CREATE INDEX IF NOT EXISTS idx_patients_source_system  ON patients(source_system);",
    "CREATE INDEX IF NOT EXISTS idx_patients_linked_pid     ON patients(linked_pid);",
    "CREATE INDEX IF NOT EXISTS idx_patients_is_active      ON patients(is_active);",
]

# 列表字段
_ALL_COLUMNS: Tuple[str, ...] = (
    "pid",
    "id_card",
    "name",
    "name_pinyin",
    "name_initials",
    "birth_date",
    "gender",
    "phone",
    "source_system",
    "created_at",
    "is_active",
    "linked_pid",
)

_INSERT_SQL = f"""
INSERT OR REPLACE INTO patients ({", ".join(_ALL_COLUMNS)})
VALUES ({", ".join("?" for _ in _ALL_COLUMNS)})
"""


# ---------------------------------------------------------------------------
# EMPIStats
# ---------------------------------------------------------------------------


class EMPIStats:
    """主索引统计信息快照(纯数据类, 便于 audit 模块输出报告)。"""

    __slots__ = (
        "total",
        "active",
        "inactive",
        "with_id_card",
        "without_id_card",
        "variants",
        "non_variants",
        "by_source_system",
        "by_gender",
    )

    def __init__(self) -> None:
        self.total: int = 0
        self.active: int = 0
        self.inactive: int = 0
        self.with_id_card: int = 0
        self.without_id_card: int = 0
        self.variants: int = 0
        self.non_variants: int = 0
        # {source_system: count}
        self.by_source_system: Dict[str, int] = {}
        # {gender: count}
        self.by_gender: Dict[str, int] = {}

    def variant_ratio(self) -> float:
        """变体档案占比 (0.0~1.0)。"""
        if self.total == 0:
            return 0.0
        return self.variants / self.total

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "active": self.active,
            "inactive": self.inactive,
            "with_id_card": self.with_id_card,
            "without_id_card": self.without_id_card,
            "variants": self.variants,
            "non_variants": self.non_variants,
            "variant_ratio": round(self.variant_ratio(), 4),
            "by_source_system": dict(self.by_source_system),
            "by_gender": dict(self.by_gender),
        }


# ---------------------------------------------------------------------------
# EMPIStore
# ---------------------------------------------------------------------------


class EMPIStore:
    """主索引 SQLite 存储 (默认 :memory:)。

    用法::

        store = EMPIStore()
        store.insert_many(records)
        rows = store.query_by_id_card("11010519491231002X")
        rows = store.query_by_pinyin(
            "wang xiao ming", "wxm",
            birth_date=date(1949, 12, 31), gender="M",
        )
        stats = store.get_stats()

    Args:
        db_path:           SQLite 连接串。None / ":memory:" → 内存库;
                           其他如 ``"/tmp/empi.db"`` 或 ``"file::memory:?cache=shared"``
                           → 落盘/共享缓存。
        batch_size:        executemany 批大小。
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if db_path is None or db_path == ":memory:":
            self._db_path = ":memory:"
        else:
            self._db_path = db_path
        self._batch_size = max(1, int(batch_size))
        # check_same_thread=False 允许跨线程共享 (demo 时给 CLI 用)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # 适度性能开关
        try:
            self._conn.execute("PRAGMA temp_store = MEMORY;")
        except sqlite3.DatabaseError:
            pass
        self._create_schema()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def _create_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(_SCHEMA_DDL)
        for ddl in _INDEX_DDL:
            cur.execute(ddl)
        self._conn.commit()

    def close(self) -> None:
        """关闭连接 (内存库立即释放)。"""
        try:
            self._conn.close()
        except sqlite3.ProgrammingError:
            pass

    def __enter__(self) -> "EMPIStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def db_path(self) -> str:
        return self._db_path

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def insert(self, record: PatientRecord) -> None:
        """插入单条 PatientRecord; 重复 pid 用 INSERT OR REPLACE 覆盖。"""
        self.insert_many([record])

    def insert_many(self, records: Iterable[PatientRecord]) -> int:
        """批量插入, 按 batch_size 分批 executemany。返回写入条数。"""
        rows: List[Tuple[Any, ...]] = []
        for r in records:
            d = r.to_storage_dict()
            rows.append(tuple(d[col] for col in _ALL_COLUMNS))

        if not rows:
            return 0

        cur = self._conn.cursor()
        n_written = 0
        for i in range(0, len(rows), self._batch_size):
            chunk = rows[i:i + self._batch_size]
            cur.executemany(_INSERT_SQL, chunk)
            n_written += len(chunk)
        self._conn.commit()
        return n_written

    def delete_by_pid(self, pid: str) -> int:
        """按 pid 删除; 返回受影响行数 (0 或 1)。"""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM patients WHERE pid = ?", (pid,))
        self._conn.commit()
        return cur.rowcount

    def set_active(self, pid: str, is_active: bool) -> int:
        """更新 is_active 字段 (合并后置 False)。"""
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE patients SET is_active = ? WHERE pid = ?",
            (1 if is_active else 0, pid),
        )
        self._conn.commit()
        return cur.rowcount

    # ------------------------------------------------------------------
    # 查询 (单记录)
    # ------------------------------------------------------------------

    def get_by_pid(self, pid: str) -> Optional[PatientRecord]:
        """按 pid 取单条记录; 不存在返回 None。"""
        cur = self._conn.cursor()
        cur.execute(f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients WHERE pid = ?", (pid,))
        row = cur.fetchone()
        if row is None:
            return None
        return PatientRecord.from_storage_row(dict(row))

    def query_by_id_card(self, id_card: str) -> List[PatientRecord]:
        """按 18 位身份证号精确查询 (自动归一大小写)。

        Args:
            id_card: 身份证号;允许末尾 x → X。
        Returns:
            匹配 PatientRecord 列表 (空表示无命中)。
        """
        if not id_card:
            return []
        normalized = id_card.strip().upper()
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients "
            "WHERE id_card = ? AND is_active = 1",
            (normalized,),
        )
        return [PatientRecord.from_storage_row(dict(r)) for r in cur.fetchall()]

    def query_by_pid_list(self, pids: Sequence[str]) -> List[PatientRecord]:
        """按 pid 集合批量查询; 用于 L3 排序后回填候选档案。"""
        if not pids:
            return []
        placeholders = ",".join("?" for _ in pids)
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients "
            f"WHERE pid IN ({placeholders})",
            list(pids),
        )
        return [PatientRecord.from_storage_row(dict(r)) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # 查询 (粗筛, 供 L2/L3 二次精筛)
    # ------------------------------------------------------------------

    def query_by_pinyin(
        self,
        name_pinyin: str,
        name_initials: str = "",
        *,
        birth_date: Optional[date] = None,
        gender: Optional[str] = None,
        fuzzy: bool = True,
        limit: int = 200,
        only_active: bool = True,
    ) -> List[PatientRecord]:
        """按拼音/首字母/出生日期/性别粗筛。

        **不**做精确匹配,仅做初筛以缩小候选集合 (供 L2/L3 二次精筛)。

        Args:
            name_pinyin:    完整拼音字符串 (空格分隔),空串跳过此条件
            name_initials:  拼音首字母串,空串跳过此条件
            birth_date:     出生日期,None 跳过此条件
            gender:         性别,None / '' 跳过此条件
            fuzzy:          True 时 name_pinyin / name_initials 用 LIKE 包含匹配;
                            False 时用完全相等
            limit:          返回上限 (避免极多候选拖慢下游)
            only_active:    True 仅查 is_active=1

        Returns:
            PatientRecord 列表 (按 pid 升序, 截断到 limit)
        """
        clauses: List[str] = []
        params: List[Any] = []

        if only_active:
            clauses.append("is_active = 1")

        if name_pinyin:
            col = "name_pinyin"
            if fuzzy:
                clauses.append(f"{col} LIKE ?")
                params.append(f"%{name_pinyin}%")
            else:
                clauses.append(f"{col} = ?")
                params.append(name_pinyin)

        if name_initials:
            col = "name_initials"
            if fuzzy:
                clauses.append(f"{col} LIKE ?")
                params.append(f"{name_initials}%")
            else:
                clauses.append(f"{col} = ?")
                params.append(name_initials)

        if birth_date is not None:
            clauses.append("birth_date = ?")
            params.append(birth_date.isoformat())

        if gender:
            clauses.append("gender = ?")
            params.append(gender)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients "
            f"{where_sql} ORDER BY pid LIMIT ?"
        )
        params.append(int(limit))

        cur = self._conn.cursor()
        cur.execute(sql, params)
        return [PatientRecord.from_storage_row(dict(r)) for r in cur.fetchall()]

    def find_potential_duplicates(
        self,
        *,
        initials: str = "",
        gender: Optional[str] = None,
        min_initials_len: int = 2,
        limit: int = 500,
    ) -> List[PatientRecord]:
        """查找潜在重复 (按 name_initials 前缀 + 可选 gender 粗筛)。

        用于 audit 报告里『可能需人工合并』的初筛 (供 L3 进一步比对)。
        筛选条件:
            * 仅 is_active = 1
            * name_initials 长度 ≥ min_initials_len
            * initials 非空时首字母前缀匹配
            * gender 非空时性别一致
        """
        clauses = ["is_active = 1"]
        params: List[Any] = []
        if initials:
            clauses.append("name_initials LIKE ?")
            params.append(f"{initials}%")
        else:
            clauses.append("LENGTH(name_initials) >= ?")
            params.append(int(min_initials_len))
        if gender:
            clauses.append("gender = ?")
            params.append(gender)

        sql = (
            f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients "
            f"WHERE {' AND '.join(clauses)} ORDER BY name_initials, pid LIMIT ?"
        )
        params.append(int(limit))

        cur = self._conn.cursor()
        cur.execute(sql, params)
        return [PatientRecord.from_storage_row(dict(r)) for r in cur.fetchall()]

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def count(self, *, only_active: bool = False) -> int:
        cur = self._conn.cursor()
        if only_active:
            cur.execute("SELECT COUNT(*) FROM patients WHERE is_active = 1")
        else:
            cur.execute("SELECT COUNT(*) FROM patients")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def get_stats(self) -> EMPIStats:
        """统计主索引健康度指标。"""
        stats = EMPIStats()
        cur = self._conn.cursor()

        cur.execute("SELECT COUNT(*) FROM patients")
        stats.total = int(cur.fetchone()[0])

        cur.execute("SELECT COUNT(*) FROM patients WHERE is_active = 1")
        stats.active = int(cur.fetchone()[0])
        stats.inactive = stats.total - stats.active

        cur.execute("SELECT COUNT(*) FROM patients WHERE id_card IS NOT NULL AND id_card != ''")
        stats.with_id_card = int(cur.fetchone()[0])
        stats.without_id_card = stats.total - stats.with_id_card

        cur.execute("SELECT COUNT(*) FROM patients WHERE linked_pid IS NOT NULL")
        stats.variants = int(cur.fetchone()[0])
        stats.non_variants = stats.total - stats.variants

        cur.execute("SELECT source_system, COUNT(*) FROM patients GROUP BY source_system")
        for source, n in cur.fetchall():
            stats.by_source_system[source] = int(n)

        cur.execute("SELECT gender, COUNT(*) FROM patients GROUP BY gender")
        for gender, n in cur.fetchall():
            stats.by_gender[gender] = int(n)

        return stats

    # ------------------------------------------------------------------
    # 调试 / 工具
    # ------------------------------------------------------------------

    def list_all(
        self,
        *,
        only_active: bool = True,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[PatientRecord]:
        """全表导出 (用于测试 / 报告;limit 默认 None 表示无限制)。"""
        clauses = []
        params: List[Any] = []
        if only_active:
            clauses.append("is_active = 1")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT {', '.join(_ALL_COLUMNS)} FROM patients {where_sql} ORDER BY pid"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])

        cur = self._conn.cursor()
        cur.execute(sql, params)
        return [PatientRecord.from_storage_row(dict(r)) for r in cur.fetchall()]


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------


def _self_test() -> bool:
    """运行一组基础 + 集成自测。"""
    from datetime import date, datetime, timezone

    from .schema import new_pid, PatientRecord
    from .generator import generate_base_patients

    print("=== src.empi.store self-test ===")
    ok = True

    # 构造若干测试记录
    recs = [
        PatientRecord(
            pid=new_pid(),
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1949, 12, 31),
            gender="M",
            phone="13800000001",
            source_system="his_central",
        ),
        PatientRecord(
            pid=new_pid(),
            name="王小明",
            id_card=None,
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1949, 12, 31),
            gender="M",
            phone=None,
            source_system="his_branch",
        ),
        PatientRecord(
            pid=new_pid(),
            name="陈大文",
            id_card="110105195008150026",
            name_pinyin=["chen", "da", "wen"],
            name_initials="cdw",
            birth_date=date(1950, 8, 15),
            gender="F",
            phone="13900000002",
            source_system="his_central",
        ),
        PatientRecord(
            pid=new_pid(),
            name="张丽",
            id_card=None,
            name_pinyin=["zhang", "li"],
            name_initials="zl",
            birth_date=date(1990, 5, 20),
            gender="F",
            phone=None,
            source_system="variant_injector",
            linked_pid="some-other-pid",
        ),
    ]

    store = EMPIStore()
    try:
        # 1. 批量插入
        n = store.insert_many(recs)
        if n == len(recs):
            print(f"  [PASS] insert_many 写入 {n} 条")
        else:
            print(f"  [FAIL] insert_many 期望 {len(recs)}, 得到 {n}")
            ok = False

        # 2. 按 pid 查
        first = recs[0]
        got = store.get_by_pid(first.pid)
        if got is not None and got.name == first.name and got.id_card == first.id_card:
            print(f"  [PASS] get_by_pid 命中: {got.name}")
        else:
            print(f"  [FAIL] get_by_pid 失败: {got}")
            ok = False

        # 3. 按身份证号查 (大小写)
        got2 = store.query_by_id_card("11010519491231002x")  # 小写 x
        if len(got2) == 1 and got2[0].pid == first.pid:
            print(f"  [PASS] query_by_id_card 大小写归一 OK")
        else:
            print(f"  [FAIL] query_by_id_card 期望 1 条, 得到 {len(got2)}")
            ok = False

        # 4. 按拼音粗筛 (LIKE 包含匹配)
        got3 = store.query_by_pinyin("wang xiao ming", "wxm",
                                     birth_date=date(1949, 12, 31), gender="M")
        # 王晓明 / 王小明 都应命中
        if len(got3) == 2:
            names = sorted(r.name for r in got3)
            if names == ["王小明", "王晓明"]:
                print(f"  [PASS] query_by_pinyin 粗筛命中 2 条: {names}")
            else:
                print(f"  [FAIL] query_by_pinyin 姓名不符: {names}")
                ok = False
        else:
            print(f"  [FAIL] query_by_pinyin 期望 2 条, 得到 {len(got3)}")
            ok = False

        # 5. 精确模式 (fuzzy=False)
        got4 = store.query_by_pinyin("wang xiao ming", "wxm", fuzzy=False)
        if len(got4) == 2:
            print(f"  [PASS] query_by_pinyin 精确模式命中 2 条")
        else:
            print(f"  [FAIL] query_by_pinyin 精确模式期望 2 条, 得到 {len(got4)}")
            ok = False

        # 6. count / get_stats
        cnt = store.count()
        stats = store.get_stats()
        if cnt == 4 and stats.total == 4 and stats.active == 4 and \
           stats.with_id_card == 2 and stats.without_id_card == 2 and \
           stats.variants == 1 and stats.non_variants == 3 and \
           stats.by_source_system.get("his_central", 0) == 2 and \
           stats.by_source_system.get("variant_injector", 0) == 1:
            print(f"  [PASS] count={cnt} stats OK (variants={stats.variants})")
        else:
            print(f"  [FAIL] stats 异常: {stats.to_dict()}")
            ok = False

        # 7. delete_by_pid
        del_n = store.delete_by_pid(recs[-1].pid)
        if del_n == 1 and store.count() == 3:
            print(f"  [PASS] delete_by_pid 影响 {del_n} 行")
        else:
            print(f"  [FAIL] delete_by_pid 期望 1, 得到 {del_n}")
            ok = False

        # 8. set_active
        store.set_active(recs[1].pid, False)
        if store.count(only_active=True) == 2:
            print(f"  [PASS] set_active=False 后 active 数减 1")
        else:
            print(f"  [FAIL] set_active 异常: {store.count(only_active=True)}")
            ok = False

        # 9. 与 generator 集成 (10 条)
        base = generate_base_patients(n=10, seed=20260614, show_progress=False)
        store.insert_many(base)
        # 3(原-删除)+10(generator) = 13
        if store.count() == 13:
            print(f"  [PASS] 与 generator 集成 OK, 总数 {store.count()}")
        else:
            print(f"  [FAIL] generator 集成后总数异常: {store.count()}")
            ok = False

        # 10. list_all
        all_recs = store.list_all(only_active=False, limit=20)
        if len(all_recs) == store.count():
            print(f"  [PASS] list_all 一致: {len(all_recs)}")
        else:
            print(f"  [FAIL] list_all={len(all_recs)} vs count={store.count()}")
            ok = False

        # 11. find_potential_duplicates
        dups = store.find_potential_duplicates(initials="wxm", limit=20)
        if all(r.name_initials.startswith("wxm") for r in dups):
            print(f"  [PASS] find_potential_duplicates by initials 命中 {len(dups)} 条")
        else:
            print(f"  [FAIL] find_potential_duplicates 异常: {len(dups)}")
            ok = False

    finally:
        store.close()

    return ok


if __name__ == "__main__":  # pragma: no cover
    import sys

    success = _self_test()
    print("RESULT:", "OK" if success else "FAIL")
    sys.exit(0 if success else 1)