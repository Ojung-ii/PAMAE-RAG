from __future__ import annotations

import csv
import inspect
from pathlib import Path

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.metadata_surface_attribution import (
    aggregate_metadata_surface_rows,
    query_metadata_surface_row,
)
from pamae_rag.qa.generator import PROMPT_HASH
from pamae_rag.rendering import b2_metadata_surface_serializers as serializers

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _node(node_id: str, title: str, text: str, **metadata: object) -> EvidenceNode:
    merged = {"title": title, **metadata}
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.zeros(2),
        token_count=max(1, len(text.split())),
        metadata=merged,
    )


def _nodes() -> tuple[EvidenceNode, ...]:
    return (
        _node("c1", "Metadata Trap", "Ada Lovelace met Charles Babbage in London.", corpus_index=7),
        _node("c2", "Grace Page", "Grace Hopper worked on COBOL with Howard Aiken.", source_path="source/path/2"),
        _node("c3", "Plain Title", "plain lower-case evidence only.", source_id="src-3"),
    )


def test_metadata_surface_formatters_preserve_chunk_ids_and_order() -> None:
    nodes = _nodes()
    expected = [node.node_id for node in nodes]
    for format_name in serializers.METADATA_SURFACE_FORMATS:
        formatted = serializers.format_b2_metadata_surface_context_nodes(nodes, format_name=format_name, graph_nodes=nodes)
        assert [node.node_id for node in formatted.nodes] == expected
        assert formatted.diagnostics["selected_chunk_ids"] == expected
        assert formatted.diagnostics["selected_chunk_order"] == expected


def test_entity_header_uses_text_graph_entities_not_title_metadata() -> None:
    nodes = _nodes()
    formatted = serializers.format_b2_metadata_surface_context_nodes(
        nodes,
        format_name=serializers.B2_CHUNK_ENTITY_HEADER,
        graph_nodes=nodes,
    )
    context = "\n\n".join(node.text for node in formatted.nodes)
    assert "Entities: Ada Lovelace; Charles Babbage; London" in context
    assert "Metadata Trap" not in context
    assert formatted.diagnostics["content_graph_title_metadata_used"] is False


def test_entity_header_caps_entities_and_logs_truncation() -> None:
    node = _node(
        "c1",
        "Trap",
        "Ada met Alpha. Beta met Gamma. Delta met Epsilon. Zeta met Eta.",
    )
    formatted = serializers.format_b2_metadata_surface_context_nodes(
        [node],
        format_name=serializers.B2_CHUNK_ENTITY_HEADER,
        graph_nodes=[node],
    )
    assert formatted.diagnostics["entity_header_truncated"] is True
    assert formatted.diagnostics["entity_header_truncation_count"] == 1
    assert formatted.nodes[0].text.count(";") == 4


def test_title_masked_does_not_expose_actual_title_text() -> None:
    formatted = serializers.format_b2_metadata_surface_context_nodes(
        _nodes(),
        format_name=serializers.B2_TITLE_MASKED,
        graph_nodes=_nodes(),
    )
    context = "\n\n".join(node.text for node in formatted.nodes)
    assert "[Title] [TITLE_MASKED]" in context
    assert "Metadata Trap" not in context
    assert "Grace Page" not in context


def test_source_path_header_uses_non_title_source_metadata_when_available() -> None:
    nodes = _nodes()
    formatted = serializers.format_b2_metadata_surface_context_nodes(
        nodes,
        format_name=serializers.B2_SOURCE_PATH_HEADER,
        graph_nodes=nodes,
    )
    context = "\n\n".join(node.text for node in formatted.nodes)
    assert "Source: 7" in context
    assert "Source: source/path/2" in context
    assert "Metadata Trap" not in context
    assert "Grace Page" not in context
    assert formatted.diagnostics["source_path_equals_title_rate"] == 0.0


def test_source_path_equal_to_title_is_logged() -> None:
    node = _node("c1", "Ada Page", "Ada Page text.", source_path="Ada Page")
    formatted = serializers.format_b2_metadata_surface_context_nodes(
        [node],
        format_name=serializers.B2_SOURCE_PATH_HEADER,
        graph_nodes=[node],
    )
    assert "Source: Ada Page" in formatted.nodes[0].text
    assert formatted.diagnostics["source_path_equals_title_rate"] == 1.0


def test_metadata_surface_formatters_are_deterministic() -> None:
    nodes = _nodes()
    for format_name in serializers.METADATA_SURFACE_FORMATS:
        left = serializers.format_b2_metadata_surface_context_nodes(nodes, format_name=format_name, graph_nodes=nodes)
        right = serializers.format_b2_metadata_surface_context_nodes(nodes, format_name=format_name, graph_nodes=nodes)
        assert left.diagnostics["context_text_hash"] == right.diagnostics["context_text_hash"]


def test_serializers_do_not_call_retrieval_or_oracle_helpers() -> None:
    source = inspect.getsource(serializers)
    forbidden = [
        "run_query_pamae",
        "render_semantic_carrier_indices",
        "answer_containing_chunk_ids",
        "gold_node_ids",
        "support_facts",
        ".answer",
        "rerank",
        "bm25",
    ]
    for token in forbidden:
        assert token not in source


def test_common_qa_prompt_hash_is_fixed_for_metadata_surface_ablation() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_metadata_surface_attribution_scores_entity_replacement() -> None:
    example = QueryExample(
        query_id="q1",
        query="Who worked with Charles Babbage?",
        nodes=_nodes(),
        gold_node_ids=frozenset({"c1"}),
        answer="Ada Lovelace",
        metadata={"dataset": "toy"},
    )
    rows = {
        serializers.B2_FLAT: {"q1": {"f1": 0.1}},
        serializers.B2_TITLE_GROUPED: {"q1": {"f1": 0.3}},
        serializers.B2_TITLE_MASKED: {"q1": {"f1": 0.1}},
        serializers.B2_CHUNK_ENTITY_HEADER: {"q1": {"f1": 0.2}},
        serializers.B2_SOURCE_PATH_HEADER: {"q1": {"f1": 0.1}},
        serializers.B2_ENTITY_PLUS_SOURCE_HEADER: {"q1": {"f1": 0.25}},
        serializers.B2_TITLE_PLUS_ENTITY_HEADER: {"q1": {"f1": 0.35}},
    }
    row = query_metadata_surface_row(example=example, selected_nodes=_nodes(), qa_rows_by_variant=rows)
    assert row["entity_header_contains_answer"] is True
    assert row["entity_header_contains_query_entity"] is True
    assert row["delta_entity_source_minus_flat"] == 0.15
    aggregate = aggregate_metadata_surface_rows([row])
    assert aggregate["entity_replacement_score"] == 0.1
    assert aggregate["metadata_generalization_score"] == 0.15
    assert aggregate["title_dependency_score"] == 0.04999999999999999


def test_common_prompt_native_baseline_reference_shape_for_metadata_surface() -> None:
    path = Path("outputs/baseline_references/common_prompt_native_reference.csv")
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
