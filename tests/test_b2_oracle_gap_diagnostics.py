import numpy as np
import pytest

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.b2_oracle_gap import (
    ORACLE_VARIANTS,
    adoption_candidate_variants,
    answer_containing_node_ids,
    classify_bottleneck,
    contains_normalized_answer,
    decompose_candidate_pool_gap,
    is_oracle_variant,
    oracle_closure,
    oracle_gap,
    same_query_id_order,
)
from pamae_rag.diagnostics.baseline_reference import load_baseline_reference
from pamae_rag.diagnostics.protocol_equivalence import audit_protocol_equivalence


def _node(node_id: str, text: str) -> EvidenceNode:
    return EvidenceNode(node_id=node_id, text=text, embedding=np.array([1.0, 0.0]), token_count=5)


def test_answer_containing_chunk_detection_is_diagnostic_only() -> None:
    example = QueryExample(
        query_id="q1",
        query="where?",
        nodes=(_node("c1", "The answer is Port of Spain."), _node("c2", "Other context.")),
        answer="Port of Spain",
    )
    assert contains_normalized_answer("the port, of spain!", "Port of Spain")
    assert answer_containing_node_ids(example) == {"c1"}


def test_oracle_variants_are_excluded_from_adoption_candidates() -> None:
    variants = ["current_renderer", "tree_shell1_semantic_query_order", *sorted(ORACLE_VARIANTS)]
    assert all(is_oracle_variant(variant) for variant in ORACLE_VARIANTS)
    assert adoption_candidate_variants(variants) == [
        "current_renderer",
        "tree_shell1_semantic_query_order",
    ]


def test_candidate_pool_oracle_decomposition() -> None:
    gap = decompose_candidate_pool_gap(
        [
            {
                "query_id": "q1",
                "answer_chunk_ids": ["c_answer"],
                "tq_chunk_ids": ["c_seed"],
                "s1_chunk_ids": ["c_answer"],
                "rendered_chunk_ids": ["c_seed"],
                "qa_f1": 0.0,
            },
            {
                "query_id": "q2",
                "answer_chunk_ids": ["c_answer2"],
                "tq_chunk_ids": ["c_answer2"],
                "s1_chunk_ids": [],
                "rendered_chunk_ids": ["c_answer2"],
                "qa_f1": 0.0,
            },
        ]
    )
    assert gap.query_count == 2
    assert gap.answer_in_Tq_rate == 0.5
    assert gap.answer_in_S1_rate == 0.5
    assert gap.answer_in_Tq_union_S1_rate == 1.0
    assert gap.answer_rendered_by_B2_rate == 0.5
    assert gap.answer_in_candidate_but_not_rendered_rate == 0.5
    assert gap.answer_rendered_but_qa_fail_rate == 0.5


def test_same_query_order_check() -> None:
    assert same_query_id_order(
        {
            "a": [{"query_id": "q1"}, {"query_id": "q2"}],
            "b": [{"query_id": "q1"}, {"query_id": "q2"}],
        }
    )
    assert not same_query_id_order(
        {
            "a": [{"query_id": "q1"}, {"query_id": "q2"}],
            "b": [{"query_id": "q2"}, {"query_id": "q1"}],
        }
    )


def test_gap_and_closure_metrics() -> None:
    assert oracle_gap(0.5, 0.2) == 0.3
    assert oracle_closure(method_f1=0.3, current_f1=0.2, answer_oracle_f1=0.6) == pytest.approx(0.25)
    assert oracle_closure(method_f1=0.3, current_f1=0.6, answer_oracle_f1=0.6) is None


def test_bottleneck_classification_protocol_first() -> None:
    gap = decompose_candidate_pool_gap(
        [
            {
                "answer_chunk_ids": ["a"],
                "tq_chunk_ids": [],
                "s1_chunk_ids": [],
                "rendered_chunk_ids": [],
                "qa_f1": 0.0,
            }
        ]
    )
    assert (
        classify_bottleneck(
            protocol_equivalent=False,
            candidate_gap=gap,
            b2_f1=0.1,
            answer_oracle_f1=0.4,
            gold_oracle_f1=0.2,
            answer_copy_f1=0.9,
        )
        == "PROTOCOL_MISMATCH"
    )
    assert (
        classify_bottleneck(
            protocol_equivalent=True,
            candidate_gap=gap,
            b2_f1=0.1,
            answer_oracle_f1=0.4,
            gold_oracle_f1=0.2,
            answer_copy_f1=0.9,
        )
        == "CANDIDATE_POOL_GAP"
    )


def test_protocol_audit_aggregate_only_when_baseline_query_ids_missing() -> None:
    baseline = load_baseline_reference("configs/baselines/common_prompt_native_reference.yaml")
    audit = audit_protocol_equivalence(dataset="hotpotqa", baseline=baseline)
    assert audit.strict_paired_baseline_comparison_possible is False
    assert audit.aggregate_baseline_comparison_only is True
    assert audit.aggregate_baseline_values_available is False
    assert audit.protocol_equivalent is False
