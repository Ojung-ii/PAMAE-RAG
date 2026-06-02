from __future__ import annotations

from pathlib import Path

from scripts.compare_b2_context_format_gap import BASELINE_METHODS, load_baseline_table


def test_common_prompt_native_baseline_table_parses() -> None:
    rows = load_baseline_table(Path("outputs/baseline_references/common_prompt_native_reference.csv"))
    assert len(rows) == 24
    datasets = {row["dataset"] for row in rows}
    assert datasets == {"hotpotqa", "2wikimultihopqa", "musique", "popqa"}
    for dataset in datasets:
        methods = {row["method"] for row in rows if row["dataset"] == dataset}
        assert methods == set(BASELINE_METHODS)
        assert "ACE-RAG" in methods
    required_numeric = {
        "Recall@5",
        "EM",
        "F1",
        "avg_context_tokens",
        "avg_prompt_tokens",
        "F1_per_1k_ctx",
        "SF-P",
        "SF-R",
        "SF-F1",
        "retrieval_ms",
        "generation_ms",
        "total_ms",
    }
    for row in rows:
        assert required_numeric <= set(row)
        for key in required_numeric:
            assert isinstance(row[key], float)
