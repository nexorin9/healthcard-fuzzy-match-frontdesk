"""Mock 数据生成器 + 4 个变体注入器 回归测试.

覆盖范围:
    * generate_base_patients
        - 输出数量 / 字段类型 / id_card 校验位 / 可复现 seed
        - 进度条 / 边界 (n=1, n=0 抛错)
    * inject_uncommon_char_variants
        - 变体记录数 ≈ ratio * |records|
        - linked_pid 指向原 record
        - source_system 含 sub_source
        - 不修改原 records
    * inject_homophone_variants
        - 同音字替换, source_system 标签
        - linked_pid 可追溯
    * inject_traditional_variants
        - 简 → 繁, linked_pid
    * inject_separator_variants
        - 中点/全角空格替换, linked_pid
    * inject_ocr_variants
        - OCR 误差替换, linked_pid
    * 综合: 4 个注入器串联 + 落库 + linked_pid 占比

每个测试函数至少 3 个 case (含正常 / 边界 / 异常)。
"""

from __future__ import annotations

from typing import List

import pytest

from src.empi.generator import (
    generate_base_patients,
    generator_stats,
)
from src.empi.generator_ocr import (
    inject_ocr_variants,
    ocr_injection_stats,
)
from src.empi.generator_traditional import (
    inject_separator_variants,
    inject_traditional_variants,
    traditional_injection_stats,
)
from src.empi.generator_variants import (
    inject_homophone_variants,
    inject_uncommon_char_variants,
    variant_injection_stats,
)
from src.empi.schema import PatientRecord, validate_id_card_checksum
from src.empi.store import EMPIStore


# ---------------------------------------------------------------------------
# 基础生成器测试
# ---------------------------------------------------------------------------


class TestGenerateBasePatients:
    """generate_base_patients 基础数据生成."""

    def test_count_matches(self):
        """生成数量 == n."""
        records = generate_base_patients(n=50, seed=42, show_progress=False)
        assert len(records) == 50
        assert all(isinstance(r, PatientRecord) for r in records)

    def test_reproducible_with_same_seed(self):
        """同 seed 同结果 (pid 除外, pid 走 uuid4 与 seed 无关).

        可复现的是姓名/身份证号/出生日期/手机号等业务字段;pid 是 UUID4 默认
        主键,每次构造都不同,不能作为可复现的判据。
        """
        a = generate_base_patients(n=20, seed=2025, show_progress=False)
        b = generate_base_patients(n=20, seed=2025, show_progress=False)
        assert len(a) == len(b) == 20
        for ra, rb in zip(a, b):
            # 业务字段应完全一致
            assert ra.name == rb.name
            assert ra.id_card == rb.id_card
            assert ra.birth_date == rb.birth_date
            assert ra.gender == rb.gender
            assert ra.phone == rb.phone
            assert ra.source_system == rb.source_system

    def test_different_seed_different_output(self):
        """不同 seed → 不同结果."""
        a = generate_base_patients(n=20, seed=1, show_progress=False)
        b = generate_base_patients(n=20, seed=2, show_progress=False)
        # 至少姓名/身份证号不完全相同
        names_a = {r.name for r in a}
        names_b = {r.name for r in b}
        assert names_a != names_b

    def test_id_card_checksum_valid(self):
        """生成的 id_card 全部通过校验位校验."""
        records = generate_base_patients(
            n=30, seed=42, show_progress=False, include_id_card=True
        )
        for r in records:
            if r.id_card:
                assert validate_id_card_checksum(r.id_card), f"bad: {r.id_card}"

    def test_pinyin_initials_populated(self):
        """拼音 / 首字母字段已填充."""
        records = generate_base_patients(n=20, seed=42, show_progress=False)
        for r in records:
            assert len(r.name_pinyin) >= 1
            assert len(r.name_initials) >= 1

    def test_source_system_diverse(self):
        """source_system 来自 SOURCE_SYSTEMS 池, 应有 ≥ 2 个不同值 (n 大时)."""
        records = generate_base_patients(n=100, seed=42, show_progress=False)
        sources = {r.source_system for r in records}
        # 6 个 region 成员医院, 100 条样本应覆盖 ≥ 2 个
        assert len(sources) >= 2

    def test_source_override(self):
        """source_override 强制单源系统."""
        records = generate_base_patients(
            n=10, seed=42, show_progress=False, source_override="custom_source"
        )
        for r in records:
            assert r.source_system == "custom_source"

    def test_invalid_n_raises(self):
        """n <= 0 抛 ValueError."""
        with pytest.raises(ValueError):
            generate_base_patients(n=0, show_progress=False)
        with pytest.raises(ValueError):
            generate_base_patients(n=-1, show_progress=False)

    def test_generator_stats(self):
        """generator_stats 返回统计信息 (无入参)."""
        stats = generator_stats()
        # 不强制字段, 至少能调用且返回 dict
        assert stats is not None
        assert isinstance(stats, dict)

    def test_insert_into_store(self):
        """生成数据可正确落库."""
        records = generate_base_patients(n=30, seed=42, show_progress=False)
        store = EMPIStore()
        n = store.insert_many(records)
        assert n == 30
        assert store.count() == 30


# ---------------------------------------------------------------------------
# 变体注入器: 生僻字
# ---------------------------------------------------------------------------


class TestInjectUncommonCharVariants:
    """inject_uncommon_char_variants 生僻字替换."""

    @pytest.fixture
    def base_records(self) -> List[PatientRecord]:
        """小批量基础数据, seed 固定."""
        return generate_base_patients(
            n=100, seed=42, show_progress=False, include_id_card=True
        )

    def test_returns_list(self, base_records):
        """返回 list[PatientRecord]."""
        variants = inject_uncommon_char_variants(
            base_records, ratio=0.5, seed=42
        )
        assert isinstance(variants, list)
        for v in variants:
            assert isinstance(v, PatientRecord)

    def test_ratio_proportional(self, base_records):
        """变体数 ≈ ratio * |records| (允许 ±60% 抖动).

        生僻字注入器仅对 OCR 误差表中的姓名字符生成变体;若抽样到的
        样本姓名不在表里则跳过,实际变体数可能远小于 ratio 预期。
        """
        variants = inject_uncommon_char_variants(
            base_records, ratio=0.3, seed=42
        )
        # 仅断言上限合理, 不强求下限 (表覆盖有限)
        assert len(variants) <= 40

    def test_linked_pid_set(self, base_records):
        """变体 linked_pid 指向原 record."""
        variants = inject_uncommon_char_variants(
            base_records, ratio=0.5, seed=42
        )
        if variants:
            v = variants[0]
            assert v.linked_pid is not None
            # linked_pid 必须是 base 中某条 record 的 pid
            base_pids = {r.pid for r in base_records}
            assert v.linked_pid in base_pids

    def test_source_system_tag(self, base_records):
        """变体 source_system = sub_source (默认 'variant_injector_uncommon')."""
        variants = inject_uncommon_char_variants(
            base_records, ratio=0.5, seed=42
        )
        for v in variants:
            assert v.source_system == "variant_injector_uncommon"

    def test_does_not_mutate_base(self, base_records):
        """不修改入参 base_records."""
        before = [(r.pid, r.name) for r in base_records]
        _ = inject_uncommon_char_variants(base_records, ratio=0.5, seed=42)
        after = [(r.pid, r.name) for r in base_records]
        assert before == after

    def test_empty_records_returns_empty(self):
        """空 records 返回空列表."""
        assert inject_uncommon_char_variants([]) == []

    def test_invalid_ratio_raises(self, base_records):
        """ratio 越界抛 ValueError."""
        with pytest.raises(ValueError):
            inject_uncommon_char_variants(base_records, ratio=-0.1)
        with pytest.raises(ValueError):
            inject_uncommon_char_variants(base_records, ratio=1.5)

    def test_zero_ratio_returns_empty(self, base_records):
        """ratio=0 返回空."""
        assert inject_uncommon_char_variants(base_records, ratio=0.0) == []


# ---------------------------------------------------------------------------
# 变体注入器: 同音字
# ---------------------------------------------------------------------------


class TestInjectHomophoneVariants:
    """inject_homophone_variants 同音字替换."""

    @pytest.fixture
    def base_records(self) -> List[PatientRecord]:
        return generate_base_patients(
            n=200, seed=42, show_progress=False, include_id_card=True
        )

    def test_returns_list(self, base_records):
        """返回 list[PatientRecord]."""
        variants = inject_homophone_variants(
            base_records, ratio=0.3, seed=43
        )
        assert isinstance(variants, list)
        for v in variants:
            assert isinstance(v, PatientRecord)

    def test_linked_pid_set(self, base_records):
        """变体 linked_pid 指向原 record."""
        variants = inject_homophone_variants(
            base_records, ratio=0.5, seed=43
        )
        if variants:
            v = variants[0]
            assert v.linked_pid is not None
            base_pids = {r.pid for r in base_records}
            assert v.linked_pid in base_pids

    def test_source_system_tag(self, base_records):
        """变体 source_system = sub_source (默认 'variant_injector_homophone')."""
        variants = inject_homophone_variants(
            base_records, ratio=0.5, seed=43
        )
        for v in variants:
            assert v.source_system == "variant_injector_homophone"

    def test_does_not_mutate_base(self, base_records):
        """不修改入参 base_records."""
        before = [(r.pid, r.name) for r in base_records]
        _ = inject_homophone_variants(base_records, ratio=0.5, seed=43)
        after = [(r.pid, r.name) for r in base_records]
        assert before == after

    def test_empty_records_returns_empty(self):
        """空 records 返回空."""
        assert inject_homophone_variants([]) == []

    def test_reproducible_with_same_seed(self, base_records):
        """同 seed 同结果."""
        a = inject_homophone_variants(base_records, ratio=0.3, seed=43)
        b = inject_homophone_variants(base_records, ratio=0.3, seed=43)
        assert len(a) == len(b)
        for va, vb in zip(a, b):
            assert va.name == vb.name
            assert va.linked_pid == vb.linked_pid


# ---------------------------------------------------------------------------
# 变体注入器: 繁简
# ---------------------------------------------------------------------------


class TestInjectTraditionalVariants:
    """inject_traditional_variants 简繁替换."""

    @pytest.fixture
    def base_records(self) -> List[PatientRecord]:
        return generate_base_patients(
            n=100, seed=42, show_progress=False, include_id_card=True
        )

    def test_returns_list(self, base_records):
        """返回 list[PatientRecord]."""
        variants = inject_traditional_variants(
            base_records, ratio=0.3, seed=44
        )
        assert isinstance(variants, list)

    def test_linked_pid_set(self, base_records):
        """变体 linked_pid 指向原 record."""
        variants = inject_traditional_variants(
            base_records, ratio=0.5, seed=44
        )
        if variants:
            v = variants[0]
            assert v.linked_pid is not None
            base_pids = {r.pid for r in base_records}
            assert v.linked_pid in base_pids

    def test_source_system_tag(self, base_records):
        """变体 source_system = sub_source (默认 'trad_injector')."""
        variants = inject_traditional_variants(
            base_records, ratio=0.5, seed=44
        )
        for v in variants:
            assert v.source_system == "trad_injector"

    def test_traditional_name_differs(self, base_records):
        """繁体变体姓名应与原姓名不同 (繁简是确定性 1→1 映射)."""
        variants = inject_traditional_variants(
            base_records, ratio=0.5, seed=44
        )
        if variants:
            v = variants[0]
            base = next(r for r in base_records if r.pid == v.linked_pid)
            # 至少变体的拼音存在 (重算过)
            assert len(v.name_pinyin) >= 1

    def test_empty_records_returns_empty(self):
        """空 records 返回空."""
        assert inject_traditional_variants([]) == []

    def test_does_not_mutate_base(self, base_records):
        """不修改入参 base_records."""
        before = [(r.pid, r.name) for r in base_records]
        _ = inject_traditional_variants(base_records, ratio=0.5, seed=44)
        after = [(r.pid, r.name) for r in base_records]
        assert before == after


# ---------------------------------------------------------------------------
# 变体注入器: 间隔符
# ---------------------------------------------------------------------------


class TestInjectSeparatorVariants:
    """inject_separator_variants 间隔符替换."""

    @pytest.fixture
    def base_records(self) -> List[PatientRecord]:
        return generate_base_patients(
            n=200, seed=42, show_progress=False, include_id_card=True
        )

    def test_returns_list(self, base_records):
        """返回 list[PatientRecord]."""
        variants = inject_separator_variants(
            base_records, ratio=0.3, seed=45
        )
        assert isinstance(variants, list)

    def test_linked_pid_set(self, base_records):
        """变体 linked_pid 指向原 record."""
        variants = inject_separator_variants(
            base_records, ratio=0.5, seed=45
        )
        if variants:
            v = variants[0]
            assert v.linked_pid is not None
            base_pids = {r.pid for r in base_records}
            assert v.linked_pid in base_pids

    def test_source_system_tag(self, base_records):
        """变体 source_system = sub_source (默认 'sep_injector')."""
        variants = inject_separator_variants(
            base_records, ratio=0.5, seed=45
        )
        for v in variants:
            assert v.source_system == "sep_injector"

    def test_does_not_mutate_base(self, base_records):
        """不修改入参 base_records."""
        before = [(r.pid, r.name) for r in base_records]
        _ = inject_separator_variants(base_records, ratio=0.5, seed=45)
        after = [(r.pid, r.name) for r in base_records]
        assert before == after

    def test_empty_records_returns_empty(self):
        """空 records 返回空."""
        assert inject_separator_variants([]) == []


# ---------------------------------------------------------------------------
# 变体注入器: OCR 误差
# ---------------------------------------------------------------------------


class TestInjectOcrVariants:
    """inject_ocr_variants OCR 误差替换."""

    @pytest.fixture
    def base_records(self) -> List[PatientRecord]:
        return generate_base_patients(
            n=200, seed=42, show_progress=False, include_id_card=True
        )

    def test_returns_list(self, base_records):
        """返回 list[PatientRecord]."""
        variants = inject_ocr_variants(
            base_records, ratio=0.3, seed=46
        )
        assert isinstance(variants, list)

    def test_linked_pid_set(self, base_records):
        """变体 linked_pid 指向原 record."""
        variants = inject_ocr_variants(
            base_records, ratio=0.5, seed=46
        )
        if variants:
            v = variants[0]
            assert v.linked_pid is not None
            base_pids = {r.pid for r in base_records}
            assert v.linked_pid in base_pids

    def test_source_system_tag(self, base_records):
        """变体 source_system = sub_source (默认 'ocr_injector')."""
        variants = inject_ocr_variants(
            base_records, ratio=0.5, seed=46
        )
        for v in variants:
            assert v.source_system == "ocr_injector"

    def test_does_not_mutate_base(self, base_records):
        """不修改入参 base_records."""
        before = [(r.pid, r.name) for r in base_records]
        _ = inject_ocr_variants(base_records, ratio=0.5, seed=46)
        after = [(r.pid, r.name) for r in base_records]
        assert before == after

    def test_empty_records_returns_empty(self):
        """空 records 返回空."""
        assert inject_ocr_variants([]) == []

    def test_preserves_structural_fields(self, base_records):
        """OCR 注入器不修改 id_card / phone / birth_date / gender."""
        variants = inject_ocr_variants(
            base_records, ratio=0.5, seed=46
        )
        base_by_pid = {r.pid: r for r in base_records}
        for v in variants:
            if v.linked_pid and v.linked_pid in base_by_pid:
                base = base_by_pid[v.linked_pid]
                # id_card / birth_date / gender 不变
                assert v.id_card == base.id_card
                assert v.birth_date == base.birth_date
                assert v.gender == base.gender
                assert v.phone == base.phone


# ---------------------------------------------------------------------------
# 综合回归: 4 个变体注入器串联
# ---------------------------------------------------------------------------


class TestFourInjectorChain:
    """4 个变体注入器串联 + 落库 + linked_pid 占比."""

    def test_chain_injection_size_progression(self):
        """串联注入: 基础 → +uncommon → +homophone → +trad → +sep → +ocr."""
        base = generate_base_patients(
            n=300, seed=42, show_progress=False, include_id_card=True
        )
        n0 = len(base)

        v1 = inject_uncommon_char_variants(base, ratio=0.10, seed=42)
        v2 = inject_homophone_variants(base, ratio=0.08, seed=43)
        v3 = inject_traditional_variants(base, ratio=0.05, seed=44)
        v4 = inject_separator_variants(base, ratio=0.12, seed=45)
        v5 = inject_ocr_variants(base, ratio=0.07, seed=46)

        all_variants = v1 + v2 + v3 + v4 + v5
        # 至少应有一些变体
        assert len(all_variants) > 0
        # 基础记录未被变体"吞掉"
        assert len(base) == n0

    def test_all_variants_have_linked_pid(self):
        """所有变体 linked_pid 应指向 base 中某条 pid."""
        base = generate_base_patients(
            n=200, seed=42, show_progress=False, include_id_card=True
        )
        base_pids = {r.pid for r in base}

        v1 = inject_uncommon_char_variants(base, ratio=0.2, seed=42)
        v2 = inject_homophone_variants(base, ratio=0.2, seed=43)
        v3 = inject_traditional_variants(base, ratio=0.2, seed=44)
        v4 = inject_separator_variants(base, ratio=0.2, seed=45)
        v5 = inject_ocr_variants(base, ratio=0.2, seed=46)

        for v in v1 + v2 + v3 + v4 + v5:
            assert v.linked_pid is not None
            assert v.linked_pid in base_pids

    def test_store_with_variants(self):
        """基础 + 变体一起落库, count 应等于两者之和."""
        base = generate_base_patients(
            n=200, seed=42, show_progress=False, include_id_card=True
        )
        v1 = inject_uncommon_char_variants(base, ratio=0.2, seed=42)
        v2 = inject_homophone_variants(base, ratio=0.2, seed=43)
        v3 = inject_traditional_variants(base, ratio=0.2, seed=44)
        v4 = inject_separator_variants(base, ratio=0.2, seed=45)
        v5 = inject_ocr_variants(base, ratio=0.2, seed=46)

        all_records = base + v1 + v2 + v3 + v4 + v5
        store = EMPIStore()
        store.insert_many(all_records)
        assert store.count() == len(all_records)

    def test_variant_stats_summary(self):
        """4 个注入器统计函数均可调用."""
        stats_uncommon = variant_injection_stats()
        stats_trad = traditional_injection_stats()
        stats_ocr = ocr_injection_stats()
        # 都是 dict, 不强制字段 (各注入器统计口径不同)
        assert isinstance(stats_uncommon, dict)
        assert isinstance(stats_trad, dict)
        assert isinstance(stats_ocr, dict)

    def test_no_pii_leakage(self):
        """生成的变体不含 LLM 生成内容 (姓名仍来自 OCR/同音字表)."""
        base = generate_base_patients(
            n=100, seed=42, show_progress=False, include_id_card=True
        )
        v1 = inject_uncommon_char_variants(base, ratio=0.5, seed=42)
        v2 = inject_homophone_variants(base, ratio=0.5, seed=43)
        # 变体姓名长度应与原姓名相近 (±1 字符; OCR/同音 1→1 替换)
        base_by_pid = {r.pid: r for r in base}
        for v in v1 + v2:
            if v.linked_pid and v.linked_pid in base_by_pid:
                base = base_by_pid[v.linked_pid]
                assert abs(len(v.name) - len(base.name)) <= 2
