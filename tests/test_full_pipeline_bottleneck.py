from __future__ import annotations

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.full_pipeline_bottleneck import (
    aggregate_full_pipeline_trace,
    full_pipeline_trace_row,
)
from pamae_rag.diagnostics.protocol_equivalence import EXPECTED_COMMON_QA_HASH, audit_common_prompt_protocol


def _node(node_id: str, text: str) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.zeros(2),
        token_count=max(1, len(text.split())),
        node_type="chunk",
    )


def _example() -> QueryExample:
    return QueryExample(
        query_id="q1",
        query="Where is the answer?",
        answer="answer phrase",
        nodes=(
            _node("c0", "phase one medoid"),
            _node("c1", "tree bridge"),
            _node("c2", "nearby evidence with answer phrase"),
        ),
        gold_node_ids=frozenset({"c1"}),
        metadata={"dataset": "unit"},
    )


def _retrieval_row() -> dict:
    return {
        "query_id": "q1",
        "anchor_node_ids": ["c0"],
        "context_node_ids": ["c0"],
        "diagnostics": {
            "active_universe_node_ids": ["c0", "c1", "c2"],
            "candidate_node_ids": ["c0", "c1", "c2"],
            "projected_node_ids": ["c0", "c1", "c2"],
            "pre_refinement_anchor_ids": ["c0"],
            "diagnostic_selected_basin_node_ids": ["c0", "c2"],
            "support_tree_chunk_ids": ["c0", "c1"],
            "shell1_chunk_ids": ["c2"],
            "semantic_carrier_order_node_ids": ["c0", "c1", "c2"],
            "budget_cutoff_node_ids": ["c2"],
        },
    }


def test_full_pipeline_trace_marks_stage_flags_and_budget_cutoff() -> None:
    row = full_pipeline_trace_row(
        example=_example(),
        retrieval_row=_retrieval_row(),
        qa_row={"query_id": "q1", "answer_coverage": 0.0, "f1": 0.0},
        dataset="unit",
    )

    assert row["answer_chunk_found_in_corpus"] is True
    assert row["answer_in_initial_candidate"] is True
    assert row["answer_in_projected_or_active"] is True
    assert row["answer_in_phase1_medoid"] is False
    assert row["answer_in_shell1_S1"] is True
    assert row["answer_in_B2_candidate_pool_Tq_union_S1"] is True
    assert row["answer_rendered_by_B2"] is False
    assert row["answer_cut_by_budget"] is True
    assert row["gold_in_support_tree_Tq"] is True


def test_full_pipeline_aggregate_conditional_loss_rates() -> None:
    lost = full_pipeline_trace_row(
        example=_example(),
        retrieval_row=_retrieval_row(),
        qa_row={"query_id": "q1", "answer_coverage": 0.0, "f1": 0.0},
        dataset="unit",
    )
    kept_row = _retrieval_row()
    kept_row["context_node_ids"] = ["c0", "c2"]
    kept_row["diagnostics"]["budget_cutoff_node_ids"] = []
    kept = full_pipeline_trace_row(
        example=_example(),
        retrieval_row=kept_row,
        qa_row={"query_id": "q1", "answer_coverage": 1.0, "f1": 0.5},
        dataset="unit",
    )

    aggregate = aggregate_full_pipeline_trace([lost, kept])

    assert aggregate["answer_B2_candidate_pool_rate"] == 1.0
    assert aggregate["answer_B2_rendered_rate"] == 0.5
    assert aggregate["loss_candidate_pool_to_rendered"] == 0.5
    assert aggregate["loss_rendered_to_QA"] == 0.0


def test_protocol_audit_marks_aggregate_baseline_comparison() -> None:
    metrics = {
        "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
        "qa_prompt_text_exact_match": True,
    }
    audit = audit_common_prompt_protocol(dataset="unit", current_metrics=metrics, b2_metrics=metrics)

    assert audit["prompt_hash_match"] is True
    assert audit["strict_paired_baseline_comparison_possible"] is False
    assert audit["aggregate_baseline_comparison_only"] is True
