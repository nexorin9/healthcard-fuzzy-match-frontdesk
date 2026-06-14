"""EMPI 存储单元测试 (SQLite 内存库 + 索引 + 查询 + 统计).

覆盖范围:
    * 基础 CRUD
        - insert / insert_many / delete_by_pid / set_active
        - get_by_pid / query_by_id_card / query_by_pid_list
    * 粗筛 query_by_pinyin (fuzzy / exact / 仅 active)
    * 统计: count / get_stats / EMPIStats.variant_ratio
    * 边界: 空库 / 重名 / 一证多档 / 注销过滤
    * 索引存在性 (smoke test: SQL 查 sqlite_master)
    * 工具: list_all / context manager (__enter__/__exit__)

每个测试函数至少 3 个 case。
"""

from __future__ import annotations

from datetime import date
from typing import List

import pytest

from src.empi.schema import PatientRecord
from src.empi.store import DEFAULT_BATCH_SIZE, EMPIStats, EMPIStore


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_store() -> EMPIStore:
    """空内存主索引."""
    return EMPIStore()


@pytest.fixture
def sample_store() -> EMPIStore:
    """含 4 条记录的内存主索引 (含 1 注销 + 1 变体)."""
    s = EMPIStore()
    rec_a = PatientRecord(
        name="王晓明",
        id_card="11010519491231002X",
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="wxm",
        birth_date=date(1949, 12, 31),
        gender="M",
        phone="13800000000",
        source_system="his_central",
    )
    rec_b = PatientRecord(
        name="陈大文",
        id_card="110105195008150026",
        name_pinyin=["chen", "da", "wen"],
        name_initials="cdw",
        birth_date=date(1950, 8, 15),
        gender="F",
        phone="13900000001",
        source_system="his_central",
    )
    rec_c = PatientRecord(  # 变体 (linked_pid)
        name="王晓明",
        id_card=None,
        name_pinyin=["wang", "xiao", "ming"],
        name_initials="wxm",
        birth_date=date(1949, 12, 31),
        gender="M",
        source_system="variant_injector",
        linked_pid=rec_a.pid,
    )
    rec_d = PatientRecord(  # 注销
        name="李四",
        id_card="110101198001011232",  # 校验位合法的 18 位
        name_pinyin=["li", "si"],
        name_initials="ls",
        birth_date=date(1980, 1, 1),
        gender="M",
        source_system="his_branch",
        is_active=False,
    )
    s.insert_many([rec_a, rec_b, rec_c, rec_d])
    return s, [rec_a, rec_b, rec_c, rec_d]


# ---------------------------------------------------------------------------
# 基础 CRUD
# ---------------------------------------------------------------------------


class TestInsertAndQuery:
    """insert / get_by_pid / query_by_id_card."""

    def test_insert_single(self, empty_store: EMPIStore):
        """单条 insert 成功."""
        rec = PatientRecord(
            name="王晓明",
            id_card="11010519491231002X",
            name_pinyin=["wang", "xiao", "ming"],
            name_initials="wxm",
            birth_date=date(1949, 12, 31),
            gender="M",
            source_system="his_central",
        )
        empty_store.insert(rec)
        assert empty_store.count() == 1

    def test_insert_many_returns_count(self, empty_store: EMPIStore):
        """insert_many 返回写入条数."""
        records = [
            PatientRecord(
                name="A",
                name_pinyin=["a"],
                name_initials="a",
                source_system="t",
            )
            for _ in range(5)
        ]
        n = empty_store.insert_many(records)
        assert n == 5
        assert empty_store.count() == 5

    def test_insert_many_empty(self, empty_store: EMPIStore):
        """insert_many 空列表返回 0."""
        n = empty_store.insert_many([])
        assert n == 0
        assert empty_store.count() == 0

    def test_insert_replace(self, empty_store: EMPIStore):
        """同 pid 重复 insert 走 INSERT OR REPLACE."""
        rec = PatientRecord(
            name="A",
            id_card="11010519491231002X",
            name_pinyin=["a"],
            name_initials="a",
            source_system="t",
        )
        empty_store.insert(rec)
        # 构造一个同 pid 但 name 不同的 record
        rec2 = rec.model_copy(update={"name": "B"})
        empty_store.insert(rec2)
        assert empty_store.count() == 1
        # 读出来应是 B
        got = empty_store.get_by_pid(rec.pid)
        assert got is not None
        assert got.name == "B"

    def test_get_by_pid(self, sample_store):
        """get_by_pid 按主键查询."""
        store, recs = sample_store
        got = store.get_by_pid(recs[0].pid)
        assert got is not None
        assert got.name == "王晓明"
        assert got.id_card == "11010519491231002X"

    def test_get_by_pid_not_found(self, sample_store):
        """get_by_pid 不存在返回 None."""
        store, _ = sample_store
        assert store.get_by_pid("non-existent-pid") is None

    def test_query_by_id_card_hit(self, sample_store):
        """query_by_id_card 精确命中."""
        store, _ = sample_store
        res = store.query_by_id_card("11010519491231002X")
        assert len(res) == 1
        assert res[0].id_card == "11010519491231002X"

    def test_query_by_id_card_case_insensitive(self, sample_store):
        """query_by_id_card 大小写归一 (小写 x 也能命中)."""
        store, _ = sample_store
        res = store.query_by_id_card("11010519491231002x")
        assert len(res) == 1

    def test_query_by_id_card_no_hit(self, sample_store):
        """query_by_id_card 不存在返回空."""
        store, _ = sample_store
        assert store.query_by_id_card("999999999999999999") == []

    def test_query_by_id_card_empty(self, sample_store):
        """query_by_id_card 入参空返回空."""
        store, _ = sample_store
        assert store.query_by_id_card("") == []

    def test_query_by_id_card_excludes_inactive(self, sample_store):
        """query_by_id_card 过滤注销档案 (SQL 层 is_active=1)."""
        store, recs = sample_store
        # rec_d (李四) 已被注销
        res = store.query_by_id_card("110101198001011232")
        assert res == []  # 注销的不参与

    def test_query_by_pid_list(self, sample_store):
        """query_by_pid_list 批量回填."""
        store, recs = sample_store
        pids = [recs[0].pid, recs[1].pid, "non-existent"]
        res = store.query_by_pid_list(pids)
        assert len(res) == 2  # non-existent 不存在

    def test_query_by_pid_list_empty(self, sample_store):
        """query_by_pid_list 入参空返回空."""
        store, _ = sample_store
        assert store.query_by_pid_list([]) == []


# ---------------------------------------------------------------------------
# set_active / delete_by_pid
# ---------------------------------------------------------------------------


class TestActiveToggle:
    """set_active / delete_by_pid."""

    def test_set_active_false(self, sample_store):
        """set_active(pid, False) 软删除."""
        store, recs = sample_store
        n = store.set_active(recs[0].pid, False)
        assert n == 1
        # query_by_id_card 应过滤
        res = store.query_by_id_card("11010519491231002X")
        assert res == []
        # 但记录仍存在 (count 含 inactive)
        assert store.count(only_active=False) == 4
        # 此时 rec_a (王晓明) + rec_d (李四) 都被注销, 仅 rec_b + rec_c active
        assert store.count(only_active=True) == 2

    def test_set_active_true(self, sample_store):
        """set_active(pid, True) 恢复."""
        store, recs = sample_store
        store.set_active(recs[3].pid, True)
        # rec_d (李四) 恢复
        res = store.query_by_id_card("110101198001011232")
        assert len(res) == 1

    def test_set_active_no_pid(self, sample_store):
        """set_active 不存在的 pid 返回 0."""
        store, _ = sample_store
        assert store.set_active("non-existent", False) == 0

    def test_delete_by_pid(self, sample_store):
        """delete_by_pid 物理删除."""
        store, recs = sample_store
        n = store.delete_by_pid(recs[0].pid)
        assert n == 1
        assert store.count() == 3

    def test_delete_by_pid_not_found(self, sample_store):
        """delete_by_pid 不存在返回 0."""
        store, _ = sample_store
        assert store.delete_by_pid("non-existent") == 0


# ---------------------------------------------------------------------------
# 粗筛 query_by_pinyin
# ---------------------------------------------------------------------------


class TestQueryByPinyin:
    """query_by_pinyin 粗筛接口."""

    def test_fuzzy_match(self, sample_store):
        """fuzzy=True 时 LIKE 包含匹配."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "wang xiao ming", "wxm", fuzzy=True, limit=50
        )
        # 至少 rec_a + rec_c (王晓明变体, 同拼音)
        assert len(res) >= 1
        pids = {r.pid for r in res}
        assert recs[0].pid in pids or recs[2].pid in pids

    def test_exact_match(self, sample_store):
        """fuzzy=False 时完全相等."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "wang xiao ming", "wxm", fuzzy=False, limit=50
        )
        # rec_a + rec_c 命中
        assert len(res) >= 1

    def test_excludes_inactive(self, sample_store):
        """query_by_pinyin 默认 only_active=True, 过滤注销档案."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "li si", "ls", fuzzy=True, limit=50
        )
        # rec_d (李四) 注销, 不应出现
        pids = {r.pid for r in res}
        assert recs[3].pid not in pids

    def test_includes_inactive_when_only_active_false(self, sample_store):
        """only_active=False 时含注销档案."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "li si",
            "ls",
            fuzzy=True,
            limit=50,
            only_active=False,
        )
        pids = {r.pid for r in res}
        assert recs[3].pid in pids

    def test_filter_by_birth_date(self, sample_store):
        """加 birth_date 过滤."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "wang xiao ming", "wxm",
            fuzzy=True, limit=50, birth_date=date(1949, 12, 31),
        )
        # rec_a + rec_c 都生于 1949-12-31
        pids = {r.pid for r in res}
        assert recs[0].pid in pids
        assert recs[2].pid in pids

    def test_filter_by_gender(self, sample_store):
        """加 gender 过滤."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "wang xiao ming", "wxm",
            fuzzy=True, limit=50, gender="M",
        )
        # rec_a + rec_c 都是 M
        for r in res:
            assert r.gender == "M"

    def test_empty_pinyin_falls_back_to_initials(self, sample_store):
        """name_pinyin 为空时按 initials 粗筛."""
        store, recs = sample_store
        res = store.query_by_pinyin(
            "", "wxm", fuzzy=True, limit=50
        )
        # 仅按 initials 'wxm' LIKE 包含匹配
        assert len(res) >= 1

    def test_limit_truncates(self, sample_store):
        """limit 上限截断."""
        store, _ = sample_store
        res = store.query_by_pinyin(
            "", "", fuzzy=True, limit=1, only_active=False
        )
        assert len(res) <= 1


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


class TestStats:
    """count / get_stats / EMPIStats."""

    def test_count_empty(self, empty_store: EMPIStore):
        """空库 count=0."""
        assert empty_store.count() == 0
        assert empty_store.count(only_active=True) == 0

    def test_count_all(self, sample_store):
        """count() 默认含 inactive."""
        store, _ = sample_store
        assert store.count() == 4
        assert store.count(only_active=False) == 4

    def test_count_only_active(self, sample_store):
        """count(only_active=True) 仅统计 active."""
        store, _ = sample_store
        assert store.count(only_active=True) == 3  # rec_d 注销

    def test_get_stats_basic(self, sample_store):
        """get_stats 返回完整 EMPIStats."""
        store, _ = sample_store
        stats = store.get_stats()
        assert stats.total == 4
        assert stats.active == 3
        assert stats.inactive == 1
        # 3 条有 id_card (rec_d 也有, rec_c 没有 → 3)
        assert stats.with_id_card == 3
        assert stats.without_id_card == 1
        # rec_c 是变体 (linked_pid 非空)
        assert stats.variants == 1
        assert stats.non_variants == 3

    def test_get_stats_by_source_system(self, sample_store):
        """get_stats 按 source_system 分桶."""
        store, _ = sample_store
        stats = store.get_stats()
        # 2 个 source_system: his_central (2) + variant_injector (1) + his_branch (1)
        assert stats.by_source_system.get("his_central") == 2
        assert stats.by_source_system.get("variant_injector") == 1
        assert stats.by_source_system.get("his_branch") == 1

    def test_get_stats_by_gender(self, sample_store):
        """get_stats 按 gender 分桶."""
        store, _ = sample_store
        stats = store.get_stats()
        # M: 3 (王晓明 + 王晓明变体 + 李四), F: 1 (陈大文)
        assert stats.by_gender.get("M") == 3
        assert stats.by_gender.get("F") == 1

    def test_empi_stats_variant_ratio(self, sample_store):
        """EMPIStats.variant_ratio = variants / total."""
        store, _ = sample_store
        stats = store.get_stats()
        # 1 变体 / 4 总数 = 0.25
        assert stats.variant_ratio() == pytest.approx(0.25)

    def test_empi_stats_variant_ratio_empty(self, empty_store: EMPIStore):
        """空库 variant_ratio = 0.0."""
        stats = empty_store.get_stats()
        assert stats.variant_ratio() == 0.0

    def test_empi_stats_to_dict(self, sample_store):
        """EMPIStats.to_dict 含全部字段."""
        store, _ = sample_store
        stats = store.get_stats()
        d = stats.to_dict()
        for key in (
            "total",
            "active",
            "inactive",
            "with_id_card",
            "without_id_card",
            "variants",
            "non_variants",
            "variant_ratio",
            "by_source_system",
            "by_gender",
        ):
            assert key in d


# ---------------------------------------------------------------------------
# 索引 + 工具
# ---------------------------------------------------------------------------


class TestSchemaAndHelpers:
    """索引存在性 + list_all + context manager + 边界."""

    def test_indexes_created(self, sample_store):
        """关键索引应已建 (sqlite_master)."""
        store, _ = sample_store
        cur = store._conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name LIKE 'idx_patients_%'"
        )
        idx_names = {row[0] for row in cur.fetchall()}
        # 至少 8 个索引
        assert len(idx_names) >= 8
        # 关键索引都在
        for required in (
            "idx_patients_id_card",
            "idx_patients_name_pinyin",
            "idx_patients_name_initials",
            "idx_patients_birth_date",
            "idx_patients_gender",
            "idx_patients_source_system",
            "idx_patients_linked_pid",
            "idx_patients_is_active",
        ):
            assert required in idx_names

    def test_list_all_default_active_only(self, sample_store):
        """list_all 默认 only_active=True."""
        store, _ = sample_store
        res = store.list_all()
        assert len(res) == 3
        for r in res:
            assert r.is_active is True

    def test_list_all_includes_inactive(self, sample_store):
        """list_all(only_active=False) 含注销档案."""
        store, _ = sample_store
        res = store.list_all(only_active=False)
        assert len(res) == 4

    def test_list_all_with_limit(self, sample_store):
        """list_all + limit 截断."""
        store, _ = sample_store
        res = store.list_all(only_active=False, limit=2)
        assert len(res) == 2

    def test_list_all_with_offset(self, sample_store):
        """list_all + offset 跳过."""
        store, _ = sample_store
        res_all = store.list_all(only_active=False)
        res_offset = store.list_all(only_active=False, limit=2, offset=1)
        # offset=1 跳过第 1 条
        assert res_offset[0].pid == res_all[1].pid

    def test_context_manager(self):
        """with EMPIStore() as s: ... 正常退出."""
        with EMPIStore() as s:
            rec = PatientRecord(
                name="A",
                name_pinyin=["a"],
                name_initials="a",
                source_system="t",
            )
            s.insert(rec)
            assert s.count() == 1
        # 退出后连接应已关闭 (再操作会报错)
        # 注: SQLite 内存库关闭后, 不能直接访问 conn 属性
        # 这里不再做额外断言

    def test_default_batch_size_constant(self):
        """DEFAULT_BATCH_SIZE 常量合理性."""
        assert DEFAULT_BATCH_SIZE == 1000

    def test_empty_db_query(self, empty_store: EMPIStore):
        """空库查询返回空."""
        assert empty_store.query_by_id_card("any") == []
        assert empty_store.query_by_pinyin("any", "any") == []
        assert empty_store.list_all() == []
        assert empty_store.count() == 0

    def test_storage_dict_roundtrip(self, sample_store):
        """to_storage_dict / from_storage_row 往返一致."""
        store, recs = sample_store
        rec = store.get_by_pid(recs[0].pid)
        assert rec is not None
        d = rec.to_storage_dict()
        # 关键字段存在
        for k in (
            "pid", "id_card", "name", "name_pinyin", "name_initials",
            "birth_date", "gender", "phone", "source_system",
            "created_at", "is_active", "linked_pid",
        ):
            assert k in d
        # 列表字段应被序列化为字符串
        assert isinstance(d["name_pinyin"], str)
        # 重新构造
        rec2 = PatientRecord.from_storage_row(d)
        assert rec2.pid == rec.pid
        assert rec2.name == rec.name
        assert rec2.name_pinyin == rec.name_pinyin


# ---------------------------------------------------------------------------
# find_potential_duplicates
# ---------------------------------------------------------------------------


class TestFindPotentialDuplicates:
    """find_potential_duplicates 潜在重复查找."""

    def test_no_initials_no_gender(self, sample_store):
        """不传 initials / gender: 按 name_initials 长度过滤."""
        store, _ = sample_store
        res = store.find_potential_duplicates(min_initials_len=2, limit=50)
        # rec_a / rec_b / rec_c 都有 >= 2 字符的 initials
        assert len(res) >= 1

    def test_filter_by_initials(self, sample_store):
        """传 initials 时按前缀匹配."""
        store, _ = sample_store
        res = store.find_potential_duplicates(initials="wxm", limit=50)
        for r in res:
            assert r.name_initials.startswith("wxm")

    def test_filter_by_gender(self, sample_store):
        """传 gender 时按性别过滤."""
        store, _ = sample_store
        res = store.find_potential_duplicates(gender="F", limit=50)
        for r in res:
            assert r.gender == "F"

    def test_excludes_inactive(self, sample_store):
        """find_potential_duplicates 排除注销档案."""
        store, recs = sample_store
        res = store.find_potential_duplicates(initials="ls", limit=50)
        # rec_d (李四) 注销, 不在结果中
        pids = {r.pid for r in res}
        assert recs[3].pid not in pids

    def test_limit_truncates(self, sample_store):
        """limit 截断."""
        store, _ = sample_store
        res = store.find_potential_duplicates(limit=1)
        assert len(res) <= 1
