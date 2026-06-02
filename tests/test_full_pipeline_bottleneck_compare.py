from __future__ import annotations

from pathlib import Path

from scripts.compare_full_pipeline_bottleneck_audit import load_baseline_table
from scripts.run_full_pipeline_oracle_variants import ORACLE_VARIANTS


def test_common_prompt_native_baseline_parser() -> None:
    rows = load_baseline_table(Path("outputs/baseline_references/common_prompt_native_reference.csv"))

    assert len(rows) == 24
    assert len({row["dataset"] for row in rows}) == 4
    for dataset in {row["dataset"] for row in rows}:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        assert len(dataset_rows) == 6
        assert any(row["method"] == "ACE-RAG" for row in dataset_rows)
    for row in rows:
        assert isinstance(row["F1"], float)
        assert isinstance(row["retrieval_ms"], float)


def test_oracle_variants_are_not_method_candidates() -> None:
    assert "gold_support_oracle" in ORACLE_VARIANTS
    assert "answer_containing_oracle" in ORACLE_VARIANTS
    assert all(name.endswith("_oracle") for name in ORACLE_VARIANTS)
