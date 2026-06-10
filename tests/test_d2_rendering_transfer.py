from __future__ import annotations

import inspect

import numpy as np
import pytest

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.d2_rendering_transfer import (
    D0_VARIANT,
    D2_VARIANT,
    D5_VARIANT,
    EXPECTED_COMMON_QA_HASH,
    aggregate_transfer_rows,
    answer_token_offset,
    ensure_common_prompt,
    transfer_category,
    transfer_dataset_summary,
    validate_d2_transfer_recommendation,
)
from pamae_rag.diagnostics import d2_rendering_transfer
from pamae_rag.diagnostics.terminal_set_diagnostic import QueryGraphState, compute_pool, d2_residual_coverage_representative
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_ID


def _node(idx: int, *, text: str | None = None) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"n{idx}",
        text=text or f"Node {idx} text",
        embedding=np.asarray([1.0, 0.0], dtype=np.float64),
        relevance=1.0,
        token_count=1,
    )


def _state() -> QueryGraphState:
    matrix = np.asarray(
        [
            [0.0, 1.0, 2.0, 3.0],
            [1.0, 0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0, 1.0],
            [3.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return QueryGraphState(
        nodes=(_node(0), _node(1), _node(2), _node(3, text="The answer is blue.")),
        distance_matrix=matrix,
        phi_distance_matrix=matrix,
        disconnected_distance=9.0,
        rho=np.asarray([0.05, 0.15, 0.20, 0.60], dtype=np.float64),
        active_indices=(0, 1, 2, 3),
        projected_indices=(0, 1, 2, 3),
        selected_medoids=(1,),
        query_anchors=(0,),
        node_to_basin={0: 0, 1: 0, 2: 0, 3: 0},
        answer_indices=(3,),
        gold_indices=(3,),
    )


def test_common_prompt_hash_is_fixed() -> None:
    ensure_common_prompt()
    assert PROMPT_ID == "common_qa"
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_d2_terminal_selection_itself_does_not_use_answer_or_gold() -> None:
    source = inspect.getsource(d2_residual_coverage_representative)
    assert "answer_indices" not in source
    assert "gold_indices" not in source


def test_d2_render_probe_branch_does_not_construct_oracle_terminal() -> None:
    source = inspect.getsource(d2_rendering_transfer.render_terminal_variant)
    d2_branch = source.split("if terminal_variant == D2_VARIANT:", 1)[1].split("elif terminal_variant == D5_VARIANT:", 1)[0]
    assert "d2_residual_coverage_representative" in d2_branch
    assert "d5_oracle_answer_terminal" not in d2_branch


def test_diagnostic_pool_diff_is_not_a_production_mutation() -> None:
    state = _state()
    d0 = compute_pool(
        terminals=state.selected_medoids,
        query_anchors=state.query_anchors,
        active_indices=state.active_indices,
        distance_matrix=state.distance_matrix,
        rho=state.rho,
        disconnected_distance=state.disconnected_distance,
    )
    d2 = compute_pool(
        terminals=d2_residual_coverage_representative(state, d0.support_tree),
        query_anchors=state.query_anchors,
        active_indices=state.active_indices,
        distance_matrix=state.distance_matrix,
        rho=state.rho,
        disconnected_distance=state.disconnected_distance,
    )
    assert d0.pool == frozenset({0, 1, 2})
    assert d2.pool == frozenset({0, 1, 2, 3})
    assert state.selected_medoids == (1,)


def test_d2_latency_replaces_only_rendering_component() -> None:
    helper = d2_rendering_transfer._base_core_latency_ms
    assert helper({"latency_ms": 100.0, "diagnostics": {"time_semantic_renderer_total_ms": 15.0}}) == pytest.approx(85.0)
    assert helper({"latency_ms": 100.0, "diagnostics": {"runtime_profile": {"time_rendering_ms": 10.0}}}) == pytest.approx(90.0)


def test_answer_token_offset_is_report_only() -> None:
    assert answer_token_offset("Alpha beta. The answer is blue.", ("blue",)) == 4
    assert answer_token_offset("No answer here.", ("blue",)) is None


def test_transfer_category_pool_gain_not_rendered() -> None:
    d0 = {"answer_in_pool": False, "answer_rendered": False, "qa_f1": 0.0, "context_tokens": 10}
    d2 = {"answer_in_pool": True, "answer_rendered": False, "qa_f1": 0.0, "context_tokens": 10}
    assert transfer_category(d0=d0, d2=d2) == "T1_POOL_GAIN_NOT_RENDERED"


def test_transfer_category_render_gain_qa_improved() -> None:
    d0 = {"answer_in_pool": False, "answer_rendered": False, "qa_f1": 0.0, "context_tokens": 10}
    d2 = {"answer_in_pool": True, "answer_rendered": True, "qa_f1": 0.5, "context_tokens": 10}
    assert transfer_category(d0=d0, d2=d2) == "T3_POOL_GAIN_RENDERED_QA_IMPROVED"


def test_aggregates_and_summary_are_dataset_agnostic() -> None:
    rows = [
        {"dataset": "hotpotqa", "query_id": "q1", "variant": D0_VARIANT, "qa_f1": 0.0, "qa_em": 0.0, "answer_in_pool": False, "answer_in_context": False, "answer_rendered": False, "context_tokens": 10, "retrieval_ms": 1, "generation_ms": 1, "total_ms": 2, "candidate_pool_count": 3, "support_tree_chunk_count": 1, "shell1_chunk_count": 2, "rendered_recall": 0.0, "context_f1": 0.0},
        {"dataset": "hotpotqa", "query_id": "q1", "variant": D2_VARIANT, "qa_f1": 1.0, "qa_em": 1.0, "answer_in_pool": True, "answer_in_context": True, "answer_rendered": True, "context_tokens": 10, "retrieval_ms": 1, "generation_ms": 1, "total_ms": 2, "candidate_pool_count": 4, "support_tree_chunk_count": 2, "shell1_chunk_count": 2, "rendered_recall": 1.0, "context_f1": 1.0},
        {"dataset": "hotpotqa", "query_id": "q1", "variant": D5_VARIANT, "qa_f1": 1.0, "qa_em": 1.0, "answer_in_pool": True, "answer_in_context": True, "answer_rendered": True, "context_tokens": 10, "retrieval_ms": 1, "generation_ms": 1, "total_ms": 2, "candidate_pool_count": 4, "support_tree_chunk_count": 2, "shell1_chunk_count": 2, "rendered_recall": 1.0, "context_f1": 1.0},
    ]
    aggregates = aggregate_transfer_rows(rows)
    summary = transfer_dataset_summary(rows)
    assert next(row for row in aggregates if row["variant"] == D2_VARIANT)["answer_in_pool_rate"] == pytest.approx(1.0)
    assert summary[0]["pool_to_render_transfer_rate"] == pytest.approx(1.0)


def test_recommendation_rejects_dataset_specific_text() -> None:
    with pytest.raises(ValueError):
        validate_d2_transfer_recommendation("Use D2 for Hotpot only.")


def test_no_production_adoption_names_are_introduced() -> None:
    public = "\n".join(d2_rendering_transfer.__all__)
    assert "feature" not in public.lower()
    assert "adoption" not in public.lower()
    assert "mainline" not in public.lower()
    assert "default" not in public.lower()


def test_d2_rendering_transfer_does_not_define_dataset_branches() -> None:
    source = inspect.getsource(d2_rendering_transfer)
    assert 'if dataset == "2wikimultihopqa"' not in source
    assert 'if dataset == "hotpotqa"' not in source


def test_oracle_variant_is_explicitly_excluded_from_non_oracle_comparison() -> None:
    assert D5_VARIANT not in d2_rendering_transfer.NON_ORACLE_RENDER_VARIANTS
