from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from pamae_rag.diagnostics import unified_failure_axis as axis
from pamae_rag.diagnostics.unified_failure_aggregation import (
    REQUIRED_BASELINE_COLUMNS,
    load_baseline_reference,
    reject_dataset_specific_recommendation,
    shared_failure_axis_analysis,
)


def _prompt_diagnostics() -> dict[str, object]:
    return {
        "qa_prompt_name": "common_qa",
        "qa_prompt_hash": axis.EXPECTED_COMMON_QA_HASH,
        "qa_prompt_text_exact_match": True,
    }


def _example() -> dict[str, object]:
    return {
        "query_id": "q1",
        "query": "Where did Alice live?",
        "answer": "Paris",
        "nodes": [
            {
                "node_id": "c_answer",
                "text": "Alice lived in Paris.",
                "metadata": {"title": "Alice"},
            },
            {
                "node_id": "c_wrong",
                "text": "Alice visited London.",
                "metadata": {"title": "London visit"},
            },
        ],
        "metadata": {"possible_answers": ["Paris"]},
    }


def _b2_row(context_node_ids: list[str], prediction: str = "London", f1: float = 0.0) -> dict[str, object]:
    return {
        "query_id": "q1",
        "prediction": prediction,
        "gold_answers": ["Paris"],
        "exact_match": 1.0 if f1 == 1.0 else 0.0,
        "f1": f1,
        "context_node_ids": context_node_ids,
        "context_recall": 0.5,
        "diagnostics": _prompt_diagnostics(),
    }


def test_prompt_hash_validator_requires_common_qa() -> None:
    assert axis.validate_prompt_hash([{"diagnostics": _prompt_diagnostics()}])
    bad = {"diagnostics": dict(_prompt_diagnostics(), qa_prompt_hash="bad")}
    assert not axis.validate_prompt_hash([bad])


def test_oracle_variants_are_excluded_from_method_comparison() -> None:
    assert axis.is_oracle_variant("answer_containing_oracle")
    assert axis.is_oracle_variant("b2_candidate_pool_answer_oracle")
    assert not axis.is_oracle_variant("tree_shell1_semantic_query_order")


def test_toy_case_maps_pool_not_rendered_to_rendering_order() -> None:
    trace = {
        "diagnostics": {
            "active_universe_node_ids": ["c_answer", "c_wrong"],
            "support_tree_chunk_ids": ["c_wrong"],
            "shell1_chunk_ids": ["c_answer"],
            "semantic_carrier_order_node_ids": ["c_wrong", "c_answer"],
            "budget_cutoff_node_ids": ["c_answer"],
        }
    }
    row = axis.classify_unified_failure_axis(
        dataset="toy",
        example=_example(),
        current_row={},
        b2_row=_b2_row(["c_wrong"]),
        diagnostic_trace_row=trace,
        b2_candidate_pool_answer_oracle_row={"f1": 1.0},
    )
    assert "A4_ANSWER_IN_POOL_NOT_RENDERED" in row["axis_labels"]
    assert "C0_IN_POOL_NOT_RENDERED" in row["axis_labels"]
    assert row["primary_bottleneck"] == "PRIMARY_RENDERING_ORDER"


def test_toy_case_maps_wrong_entity_to_context_use() -> None:
    trace = {
        "diagnostics": {
            "active_universe_node_ids": ["c_answer", "c_wrong"],
            "support_tree_chunk_ids": ["c_answer"],
            "shell1_chunk_ids": ["c_wrong"],
            "semantic_carrier_order_node_ids": ["c_answer", "c_wrong"],
        }
    }
    row = axis.classify_unified_failure_axis(
        dataset="toy",
        example=_example(),
        current_row={},
        b2_row=_b2_row(["c_answer", "c_wrong"]),
        diagnostic_trace_row=trace,
    )
    assert "D2_ANSWER_IN_CONTEXT_WRONG_ENTITY" in row["axis_labels"]
    assert row["primary_bottleneck"] == "PRIMARY_CONTEXT_USE"


def test_no_method_mutation_symbols_in_unified_diagnostics() -> None:
    source = inspect.getsource(axis)
    forbidden = (
        "render_semantic_carrier_indices",
        "global_dense",
        "bm25",
        "llm_rerank",
        "score = a * graph",
    )
    for token in forbidden:
        assert token not in source


def test_report_recommendation_rejects_dataset_specific_rules() -> None:
    with pytest.raises(ValueError):
        reject_dataset_specific_recommendation("Use a dataset-specific rule for retrieval.")
    with pytest.raises(ValueError):
        reject_dataset_specific_recommendation("For Hotpot only, change context use.")
    reject_dataset_specific_recommendation("UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC")


def test_shared_failure_axis_selects_unified_context_direction() -> None:
    summaries = [
        {"dataset": "a", "primary_context_use_rate": 0.30, "primary_candidate_coverage_rate": 0.05},
        {"dataset": "b", "primary_context_use_rate": 0.20, "primary_candidate_coverage_rate": 0.07},
    ]
    result = shared_failure_axis_analysis(summaries)
    assert result["shared_failure_axes"] == ["context_use"]
    assert result["unified_improvement_target_recommendation"] == "UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC"


def test_answer_not_in_context_takes_candidate_coverage_priority() -> None:
    summaries = [
        {
            "dataset": "a",
            "primary_context_use_rate": 0.30,
            "primary_candidate_coverage_rate": 0.05,
            "answer_not_in_context_rate": 0.27,
        },
        {
            "dataset": "b",
            "primary_context_use_rate": 0.20,
            "primary_candidate_coverage_rate": 0.07,
            "answer_not_in_context_rate": 0.49,
        },
    ]
    result = shared_failure_axis_analysis(summaries)
    assert result["unified_improvement_target_recommendation"] == "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC"


def test_baseline_reference_parser(tmp_path: Path) -> None:
    header = ",".join(REQUIRED_BASELINE_COLUMNS)
    row = "hotpotqa,ACE-RAG,0.9210,0.3090,0.3791,458.1940,593.4000,0.8274,0.3498,0.9630,0.5115,447.1669,92.0000,539.1000"
    table = tmp_path / "baseline.csv"
    table.write_text(f"{header}\n{row}\n", encoding="utf-8")
    rows = load_baseline_reference(table)
    assert len(rows) == 1
    assert rows[0]["method"] == "ACE-RAG"
    assert rows[0]["F1"] == pytest.approx(0.3791)


def test_repo_baseline_reference_has_expected_shape() -> None:
    table = Path("outputs/baseline_references/common_prompt_native_reference.csv")
    rows = load_baseline_reference(table)
    assert len(rows) == 24
    datasets = {row["dataset"] for row in rows}
    assert datasets == {"hotpotqa", "2wikimultihopqa", "musique", "popqa"}
    for dataset in datasets:
        methods = {row["method"] for row in rows if row["dataset"] == dataset}
        assert len(methods) == 6
        assert "ACE-RAG" in methods
