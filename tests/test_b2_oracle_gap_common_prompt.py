from __future__ import annotations

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.b2_oracle_gap import (
    adoption_comparison_variants,
    answer_containing_node_ids,
    b2_candidate_pool_answer_oracle_context,
    b2_candidate_pool_gap_metrics,
    is_oracle_variant,
    same_query_order,
)
from pamae_rag.diagnostics.baseline_reference import (
    COMMON_PROMPT_NATIVE_DATASETS,
    COMMON_PROMPT_NATIVE_METHODS,
    REQUIRED_COMMON_PROMPT_NATIVE_COLUMNS,
    load_common_prompt_native_reference,
)
from pamae_rag.diagnostics.protocol_equivalence import audit_common_prompt_native_protocol
from pamae_rag.qa.generator import PROMPT_HASH


BASELINE_PATH = "outputs/baseline_references/common_prompt_native_reference.csv"
EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _node(node_id: str, text: str) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.asarray([1.0, 0.0], dtype=np.float64),
        token_count=max(1, len(text.split())),
        metadata={"title": node_id},
    )


def _example() -> QueryExample:
    return QueryExample(
        query_id="q1",
        query="Who found the answer?",
        nodes=(
            _node("c_tree", "A bridge sentence."),
            _node("c_shell", "The hidden answer is Ada Lovelace."),
            _node("c_other", "No answer here."),
        ),
        gold_node_ids=frozenset({"c_tree"}),
        answer="Ada Lovelace",
    )


def test_common_prompt_native_reference_table_parses() -> None:
    reference = load_common_prompt_native_reference(BASELINE_PATH)
    assert len(reference.rows) == 24
    assert {row["dataset"] for row in reference.rows} == set(COMMON_PROMPT_NATIVE_DATASETS)
    for dataset in COMMON_PROMPT_NATIVE_DATASETS:
        rows = reference.rows_for_dataset(dataset)
        assert len(rows) == 6
        assert {row["method"] for row in rows} == set(COMMON_PROMPT_NATIVE_METHODS)
        assert any(row["method"] == "ACE-RAG" for row in rows)
    for row in reference.rows:
        for column in REQUIRED_COMMON_PROMPT_NATIVE_COLUMNS:
            assert column in row
        assert isinstance(row["F1"], float)


def test_common_qa_prompt_hash_is_fixed_for_oracle_gap() -> None:
    assert PROMPT_HASH == EXPECTED_PROMPT_HASH


def test_oracle_variants_are_excluded_from_adoption_comparison() -> None:
    variants = ("current_renderer", "answer_containing_oracle", "tree_shell1_semantic_query_order")
    assert is_oracle_variant("answer_containing_oracle")
    assert adoption_comparison_variants(variants) == (
        "current_renderer",
        "tree_shell1_semantic_query_order",
    )


def test_candidate_pool_oracle_detects_answer_without_changing_b2_context() -> None:
    example = _example()
    retrieval_row = {
        "query_id": "q1",
        "context_node_ids": ["c_tree"],
        "diagnostics": {
            "support_tree_chunk_ids": ["c_tree"],
            "shell1_chunk_ids": ["c_shell"],
        },
    }
    assert answer_containing_node_ids(example) == ("c_shell",)
    oracle = b2_candidate_pool_answer_oracle_context(example, retrieval_row)
    assert oracle.available
    assert [node.node_id for node in oracle.context_nodes] == ["c_shell"]
    assert retrieval_row["context_node_ids"] == ["c_tree"]


def test_b2_candidate_pool_gap_metrics() -> None:
    example = _example()
    rows = [
        {
            "query_id": "q1",
            "context_node_ids": ["c_tree"],
            "diagnostics": {
                "support_tree_chunk_ids": ["c_tree"],
                "shell1_chunk_ids": ["c_shell"],
            },
        }
    ]
    metrics = b2_candidate_pool_gap_metrics([example], rows)
    assert metrics["answer_in_Tq_rate"] == 0.0
    assert metrics["answer_in_S1_rate"] == 1.0
    assert metrics["answer_in_Tq_union_S1_rate"] == 1.0
    assert metrics["answer_rendered_by_B2_rate"] == 0.0
    assert metrics["answer_in_candidate_but_not_rendered_rate"] == 1.0


def test_same_query_order() -> None:
    assert same_query_order(
        {
            "a": [{"query_id": "q1"}, {"query_id": "q2"}],
            "b": [{"query_id": "q1"}, {"query_id": "q2"}],
        }
    )
    assert not same_query_order(
        {
            "a": [{"query_id": "q1"}, {"query_id": "q2"}],
            "b": [{"query_id": "q2"}, {"query_id": "q1"}],
        }
    )


def test_protocol_audit_marks_aggregate_when_baseline_query_ids_missing() -> None:
    audit = audit_common_prompt_native_protocol(
        dataset="hotpotqa",
        prompt_hash=EXPECTED_PROMPT_HASH,
        exact_baseline_query_ids_available=False,
    ).to_json()
    assert audit["prompt_hash_match"]
    assert audit["strict_paired_baseline_comparison_possible"] is False
    assert audit["aggregate_baseline_comparison_only"] is True

