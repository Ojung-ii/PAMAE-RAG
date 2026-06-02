from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.title_boundary_attribution import aggregate_title_boundary_rows, query_title_boundary_row
from pamae_rag.qa.generator import PROMPT_HASH
from pamae_rag.rendering import b2_boundary_title_serializers as serializers

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _node(node_id: str, title: str, text: str) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.zeros(2),
        token_count=max(1, len(text.split())),
        metadata={"title": title},
    )


def _nodes() -> tuple[EvidenceNode, ...]:
    return (
        _node("c1", "Alpha Page", "first evidence about alpha"),
        _node("c2", "Alpha Page", "second evidence about alpha"),
        _node("c3", "Beta Page", "third evidence about beta"),
    )


def test_formatters_preserve_chunk_ids_and_order() -> None:
    nodes = _nodes()
    expected = [node.node_id for node in nodes]
    for format_name in serializers.BOUNDARY_TITLE_FORMATS:
        formatted = serializers.format_b2_context_nodes(nodes, format_name=format_name)
        assert [node.node_id for node in formatted.nodes] == expected
        assert formatted.diagnostics["selected_chunk_ids"] == expected
        assert formatted.diagnostics["selected_chunk_order"] == expected


def test_doc_boundary_grouped_has_no_actual_title_text_in_labels() -> None:
    formatted = serializers.format_b2_context_nodes(_nodes(), format_name=serializers.B2_DOC_BOUNDARY_GROUPED)
    context = "\n\n".join(node.text for node in formatted.nodes)
    assert "[Document 1]" in context
    assert "[Document 2]" in context
    assert "[Title]" not in context
    assert "Alpha Page" not in context
    assert "Beta Page" not in context


def test_title_masked_hides_actual_title_text() -> None:
    formatted = serializers.format_b2_context_nodes(_nodes(), format_name=serializers.B2_TITLE_MASKED)
    context = "\n\n".join(node.text for node in formatted.nodes)
    assert "[Title] [DOC_001]" in context
    assert "[Title] [DOC_002]" in context
    assert "Alpha Page" not in context
    assert "Beta Page" not in context


def test_title_grouped_and_metadata_expose_title_semantics() -> None:
    title_grouped = serializers.format_b2_context_nodes(_nodes(), format_name=serializers.B2_TITLE_GROUPED)
    metadata = serializers.format_b2_context_nodes(_nodes(), format_name=serializers.B2_TITLE_METADATA_SEPARATED)
    assert "Alpha Page" in "\n\n".join(node.text for node in title_grouped.nodes)
    assert "source_title=Alpha Page" in "\n\n".join(node.text for node in metadata.nodes)


def test_formatters_are_deterministic() -> None:
    nodes = _nodes()
    for format_name in serializers.BOUNDARY_TITLE_FORMATS:
        left = serializers.format_b2_context_nodes(nodes, format_name=format_name)
        right = serializers.format_b2_context_nodes(nodes, format_name=format_name)
        assert left.diagnostics["context_text_hash"] == right.diagnostics["context_text_hash"]


def test_serializers_do_not_call_retrieval_or_oracle_helpers() -> None:
    source = inspect.getsource(serializers)
    forbidden = [
        "run_query_pamae",
        "render_semantic_carrier_indices",
        "answer_containing_chunk_ids",
        "gold_answers",
        "support_facts",
    ]
    for token in forbidden:
        assert token not in source


def test_common_qa_prompt_hash_is_fixed_for_boundary_title_ablation() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_title_boundary_attribution_separates_boundary_and_title_effects() -> None:
    example = QueryExample(
        query_id="q1",
        query="Who is Alpha?",
        nodes=_nodes(),
        gold_node_ids=frozenset({"c1"}),
        answer="Alpha",
        metadata={"dataset": "toy"},
    )
    rows = {
        serializers.B2_FLAT: {"q1": {"f1": 0.1}},
        serializers.B2_DOC_BOUNDARY_GROUPED: {"q1": {"f1": 0.2}},
        serializers.B2_TITLE_GROUPED: {"q1": {"f1": 0.25}},
        serializers.B2_TITLE_MASKED: {"q1": {"f1": 0.15}},
    }
    row = query_title_boundary_row(example=example, selected_nodes=_nodes(), qa_rows_by_variant=rows)
    assert row["title_contains_answer"] is True
    assert row["delta_doc_boundary_minus_flat"] == 0.1
    assert row["delta_title_minus_doc_boundary"] == 0.04999999999999999
    aggregate = aggregate_title_boundary_rows([row])
    assert aggregate["boundary_generalization_score"] == 0.1
    assert aggregate["title_dependency_score"] == 0.04999999999999999


def test_common_prompt_native_baseline_reference_shape() -> None:
    path = Path("outputs/baseline_references/common_prompt_native_reference.csv")
    import csv

    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    assert len(rows) == 24
    assert {row["dataset"] for row in rows} == {"hotpotqa", "2wikimultihopqa", "musique", "popqa"}
    by_dataset: dict[str, set[str]] = {}
    numeric = [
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
    ]
    for row in rows:
        by_dataset.setdefault(row["dataset"], set()).add(row["method"])
        for key in numeric:
            float(row[key])
    assert all(len(methods) == 6 for methods in by_dataset.values())
    assert all("ACE-RAG" in methods for methods in by_dataset.values())
