from __future__ import annotations

from pathlib import Path

import pytest

from pamae_rag.diagnostics.b2_candidate_coverage import (
    ANSWER_CONTAINING_ORACLE,
    ANSWER_COPY_ORACLE,
    B2_POOL_ANSWER_ORACLE,
    B2_RENDERER,
    EXPECTED_COMMON_QA_HASH,
    adoption_comparison_variants,
    aggregate_candidate_coverage,
    baseline_parser_status,
    classify_missed_carrier,
    graph_shell_and_semantic_profile,
    reject_dataset_specific_recommendation,
    shared_coverage_signal,
)
from pamae_rag.qa.generator import PROMPT_HASH


BASELINE = Path("outputs/baseline_references/common_prompt_native_reference.csv")


def _row(**kwargs):
    row = {
        "query_id": "q",
        "dataset": "toy",
        "answer_chunk_found_in_corpus": True,
        "answer_in_initial_candidate": True,
        "answer_in_active_or_projected": True,
        "answer_in_selected_basin": False,
        "answer_on_support_tree_Tq": False,
        "answer_in_shell1_S1": False,
        "answer_in_B2_candidate_pool": False,
        "answer_rendered_by_B2": False,
        "answer_in_shell2": False,
        "answer_in_shell3": False,
        "same_source_as_Tq_chunk": False,
        "same_source_as_B2_rendered_chunk": False,
        "answer_semantic_near_query_top10pct": False,
        "answer_semantic_near_Tq_top10pct": False,
        "current_b2_f1": 0.0,
    }
    row.update(kwargs)
    return row


def test_missed_carrier_categories_cover_toy_locations() -> None:
    assert classify_missed_carrier(_row(answer_chunk_found_in_corpus=False)) == "C0_NOT_FOUND_IN_CORPUS_MAPPING"
    assert classify_missed_carrier(
        _row(answer_in_initial_candidate=False, answer_in_active_or_projected=False)
    ) == "C1_OUTSIDE_ACTIVE_UNIVERSE"
    assert classify_missed_carrier(_row(answer_in_active_or_projected=False)) == "C2_ACTIVE_BUT_OUTSIDE_PROJECTED"
    assert classify_missed_carrier(_row(answer_in_selected_basin=True)) == "C4_IN_SELECTED_BASIN_BUT_NOT_ON_TQ_OR_S1"
    assert classify_missed_carrier(_row(answer_in_shell2=True, d_graph_to_Tq=2.0)) == "C5_GRAPH_SHELL2_CARRIER"
    assert classify_missed_carrier(_row(answer_in_B2_candidate_pool=True)) == "C9_IN_POOL_BUT_NOT_RENDERED"
    assert classify_missed_carrier(_row(answer_rendered_by_B2=True)) == "C10_RENDERED_BUT_NOT_USED"


def test_semantic_and_graph_shell_profile_is_diagnostic_only() -> None:
    profile = graph_shell_and_semantic_profile(
        [
            _row(query_id="q1", answer_in_shell2=True, semantic_embedding_available=True),
            _row(query_id="q2", answer_semantic_near_query_top10pct=True, semantic_embedding_available=True),
        ]
    )
    assert profile["missed_answer_shell2_rate"] == 0.5
    assert profile["missed_answer_semantic_near_query_rate"] == 0.5
    assert profile["semantic_proximity_is_diagnostic_only"] is True
    assert profile["graph_shells_are_diagnostic_only"] is True
    assert profile["candidate_pool_changed"] is False
    assert profile["rendered_s2"] is False


def test_aggregate_candidate_coverage_does_not_mutate_method_flags() -> None:
    aggregate = aggregate_candidate_coverage([_row(query_id="q1", answer_in_shell2=True)])
    assert aggregate["candidate_pool_changed"] is False
    assert aggregate["rendered_s2"] is False
    assert aggregate["missed_carrier_category_distribution"]["C5_GRAPH_SHELL2_CARRIER"] == 1


def test_common_qa_prompt_hash_is_fixed_for_candidate_coverage() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_oracles_are_excluded_from_adoption_comparison() -> None:
    adoptable = adoption_comparison_variants()
    assert B2_RENDERER in adoptable
    assert ANSWER_CONTAINING_ORACLE not in adoptable
    assert ANSWER_COPY_ORACLE not in adoptable
    assert B2_POOL_ANSWER_ORACLE not in adoptable


def test_report_recommendation_rejects_dataset_specific_method_text() -> None:
    with pytest.raises(ValueError):
        reject_dataset_specific_recommendation("Use S2 for 2Wiki only.")
    with pytest.raises(ValueError):
        reject_dataset_specific_recommendation('if dataset == "hotpotqa": change the method')


def test_shared_coverage_signal_returns_allowed_next_recommendation() -> None:
    payload = shared_coverage_signal(
        [
            {"dataset": "d1", "answer_in_shell2_rate": 0.2, "answer_same_source_as_Tq_rate": 0.1},
            {"dataset": "d2", "answer_in_shell2_rate": 0.3, "answer_same_source_as_Tq_rate": 0.1},
        ]
    )
    assert payload["shared_coverage_signal"] == "GRAPH_SHELL2"
    assert payload["next_recommendation"] == "DIAGNOSE_GRAPH_SHELL2_CORRIDOR"


def test_baseline_reference_parser_loads_common_prompt_native_table() -> None:
    status = baseline_parser_status(BASELINE)
    assert status["valid"] is True
    assert status["row_count"] == 24
    assert status["dataset_count"] == 4
    assert set(status["methods_per_dataset"].values()) == {6}
    assert status["ace_rag_rows_for_all_datasets"] is True
