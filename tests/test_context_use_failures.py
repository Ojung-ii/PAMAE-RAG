from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.context_use_failures import (
    EXPECTED_COMMON_QA_HASH,
    choose_context_use_decision,
    classify_context_use_failure,
    context_use_row,
    export_compact_examples,
)
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_TEXT_EXACT_MATCH


def _node(node_id: str, text: str, title: str = "Doc") -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.zeros(2, dtype=np.float64),
        token_count=max(1, len(text.split())),
        metadata={"title": title},
    )


def _example() -> QueryExample:
    return QueryExample(
        query_id="q1",
        query="Which city did Ada Lovelace visit?",
        answer="Paris",
        nodes=(
            _node("c1", "Ada Lovelace wrote notes about machines.", "Ada"),
            _node("c2", "Later, the visit happened in Paris.", "Travel"),
        ),
        gold_node_ids=frozenset({"c2"}),
        metadata={"dataset": "toy"},
    )


def _retrieval_row() -> dict:
    return {
        "query_id": "q1",
        "anchor_node_ids": ["c1"],
        "context_node_ids": ["c1", "c2"],
        "diagnostics": {
            "diagnostic_query_anchor_node_ids": ["c1"],
            "stage_diagnostics": {
                "context_rendering": {
                    "score_mixing_detected": False,
                    "oracle_leakage_count": 0,
                    "support_fact_surviving_count": 1,
                }
            },
        },
    }


def _qa_row(*, prediction: str, f1: float, answer_coverage: float = 1.0) -> dict:
    return {
        "query_id": "q1",
        "prediction": prediction,
        "exact_match": 0.0,
        "f1": f1,
        "context_node_ids": ["c1", "c2"],
        "context_recall": 1.0,
        "context_f1": 1.0,
        "context_tokens": 11.0,
        "answer_coverage": answer_coverage,
        "selected_answer_coverage": 0.0,
        "diagnostics": {
            "qa_prompt_name": "common_qa",
            "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
            "qa_prompt_text_exact_match": True,
        },
    }


def test_common_qa_prompt_hash_is_fixed_for_context_use_diagnostics() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH
    assert PROMPT_TEXT_EXACT_MATCH is True


def test_context_use_row_preserves_b2_rendered_ids_and_order() -> None:
    row = context_use_row(
        example=_example(),
        b2_retrieval_row=_retrieval_row(),
        b2_qa_row=_qa_row(prediction="London", f1=0.0),
    )

    assert row["b2_context_node_ids"] == ["c1", "c2"]
    assert row["b2_selected_chunk_order_preserved"] is True
    assert row["answer_in_context"] is True
    assert row["answer_chunk_id"] == "c2"
    assert row["answer_chunk_rank"] == 1
    assert row["oracle_renderer"] is False
    assert row["oracle_leakage_count"] == 0


def test_failure_taxonomy_maps_toy_cases() -> None:
    assert classify_context_use_failure({"answer_in_context": False, "qa_f1": 0.0}) == "A_ANSWER_NOT_IN_CONTEXT"
    assert (
        classify_context_use_failure(
            {
                "answer_in_context": True,
                "qa_f1": 0.0,
                "prediction": "insufficient information",
            }
        )
        == "C_ANSWER_IN_CONTEXT_INSUFFICIENT_OUTPUT"
    )
    assert (
        classify_context_use_failure(
            {
                "answer_in_context": True,
                "qa_f1": 0.0,
                "prediction": "London",
                "title_grouped_success_prior": True,
            }
        )
        == "H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY"
    )
    assert (
        classify_context_use_failure(
            {
                "answer_in_context": True,
                "qa_f1": 0.0,
                "prediction": "London",
                "answer_late_in_context": True,
            }
        )
        == "G_CONTEXT_TOO_LONG_OR_ANSWER_LATE"
    )
    assert (
        classify_context_use_failure(
            {
                "answer_in_context": True,
                "qa_f1": 0.0,
                "prediction": "London",
                "prediction_span_in_context": True,
                "has_multiple_plausible_answers": True,
            }
        )
        == "B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT"
    )


def test_decision_helper_stops_on_prompt_or_leakage_and_detects_generator_gap() -> None:
    assert choose_context_use_decision({"toy": {"prompt_hash_match_rate": 0.0}}) == "STOP"
    assert choose_context_use_decision({"toy": {"prompt_hash_match_rate": 1.0, "oracle_leakage_count": 1}}) == "STOP"
    assert (
        choose_context_use_decision(
            {
                "hotpotqa": {
                    "prompt_hash_match_rate": 1.0,
                    "oracle_leakage_count": 0,
                    "answer_in_context_but_f1_zero_rate": 0.2,
                    "failure_taxonomy_distribution": {"D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY": 10},
                },
                "2wikimultihopqa": {
                    "prompt_hash_match_rate": 1.0,
                    "oracle_leakage_count": 0,
                    "answer_in_context_but_f1_zero_rate": 0.3,
                    "failure_taxonomy_distribution": {"D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY": 11},
                },
            }
        )
        == "GENERATOR_CONTEXT_USE_GAP"
    )


def test_example_export_is_compact_and_omits_large_trace_payloads(tmp_path: Path) -> None:
    path = tmp_path / "examples.md"
    export_compact_examples(
        path,
        [
            {
                "query_id": "q1",
                "question": "Which city did Ada visit?",
                "answer": "Paris",
                "prediction": "London",
                "failure_category": "B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT",
                "answer_sentence_text": "Later, the visit happened in Paris.",
                "answer_chunk_rank": 1,
                "answer_containing_oracle_succeeded": True,
                "title_grouped_success_prior": False,
                "b2_context_node_ids": ["c1", "c2"],
                "diagnostics": {"large": "x" * 10000},
            }
        ],
    )

    text = path.read_text(encoding="utf-8")
    assert "Later, the visit happened in Paris." in text
    assert "b2_context_node_ids" not in text
    assert "large" not in text
    assert len(text) < 2000


def test_context_use_rows_are_json_serializable() -> None:
    row = context_use_row(
        example=_example(),
        b2_retrieval_row=_retrieval_row(),
        b2_qa_row=_qa_row(prediction="London", f1=0.0),
    )
    json.dumps(row)
