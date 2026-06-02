from __future__ import annotations

import inspect

import numpy as np

import scripts.run_b2_context_format_variant as format_runner
from pamae_rag.data.schema import EvidenceNode
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_TEXT_EXACT_MATCH
from pamae_rag.rendering import context_format_serializers as serializers
from pamae_rag.rendering.context_format_serializers import (
    B2_COMPACT_EVIDENCE_BLOCKS,
    B2_CONTEXT_FORMATS,
    B2_FLAT_ORIGINAL,
    B2_NUMBERED_EVIDENCE_BLOCKS,
    B2_PATH_GROUPED,
    B2_TITLE_GROUPED,
    context_text_hash,
    serialize_b2_context_nodes,
)

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _nodes() -> tuple[EvidenceNode, ...]:
    return (
        EvidenceNode(
            node_id="d0",
            text="Alpha evidence.",
            embedding=np.zeros(2),
            token_count=2,
            metadata={"title": "Doc A"},
        ),
        EvidenceNode(
            node_id="d1",
            text="Beta evidence.",
            embedding=np.zeros(2),
            token_count=2,
            metadata={"title": "Doc A"},
        ),
        EvidenceNode(
            node_id="d2",
            text="Gamma evidence.",
            embedding=np.zeros(2),
            token_count=2,
            metadata={"title": "Doc B"},
        ),
    )


def test_all_b2_formatters_preserve_chunk_ids_and_order() -> None:
    ids = ["d0", "d1", "d2"]
    diagnostics = {
        "anchor_node_ids": ["d0"],
        "support_tree_chunk_ids": ["d0", "d1"],
        "shell1_chunk_ids": ["d2"],
    }
    for format_name in B2_CONTEXT_FORMATS:
        formatted = serialize_b2_context_nodes(
            nodes=_nodes(),
            context_node_ids=ids,
            format_name=format_name,
            diagnostics=diagnostics,
        )
        assert [node.node_id for node in formatted] == ids
        assert all(node.token_count >= 1 for node in formatted)


def test_formatters_are_deterministic() -> None:
    ids = ["d0", "d1", "d2"]
    diagnostics = {"anchor_node_ids": ["d0"], "support_tree_chunk_ids": ["d0", "d1"], "shell1_chunk_ids": ["d2"]}
    for format_name in B2_CONTEXT_FORMATS:
        left = serialize_b2_context_nodes(nodes=_nodes(), context_node_ids=ids, format_name=format_name, diagnostics=diagnostics)
        right = serialize_b2_context_nodes(nodes=_nodes(), context_node_ids=ids, format_name=format_name, diagnostics=diagnostics)
        assert [node.to_json() for node in left] == [node.to_json() for node in right]
        assert context_text_hash(node.text for node in left) == context_text_hash(node.text for node in right)


def test_expected_format_text_boundaries() -> None:
    ids = ["d0", "d1", "d2"]
    nodes = _nodes()
    assert serialize_b2_context_nodes(nodes=nodes, context_node_ids=ids, format_name=B2_FLAT_ORIGINAL)[0].text == "Alpha evidence."
    title_grouped = serialize_b2_context_nodes(nodes=nodes, context_node_ids=ids, format_name=B2_TITLE_GROUPED)
    assert title_grouped[0].text.startswith("[Title] Doc A\n")
    assert not title_grouped[1].text.startswith("[Title]")
    assert title_grouped[2].text.startswith("[Title] Doc B\n")
    assert serialize_b2_context_nodes(nodes=nodes, context_node_ids=ids, format_name=B2_COMPACT_EVIDENCE_BLOCKS)[0].text.startswith(
        "Document: Doc A\nEvidence:"
    )
    assert serialize_b2_context_nodes(nodes=nodes, context_node_ids=ids, format_name=B2_NUMBERED_EVIDENCE_BLOCKS)[1].text.startswith(
        "Evidence 2. (Doc A)"
    )
    path_grouped = serialize_b2_context_nodes(
        nodes=nodes,
        context_node_ids=ids,
        format_name=B2_PATH_GROUPED,
        diagnostics={"anchor_node_ids": ["d0"], "support_tree_chunk_ids": ["d0", "d1"], "shell1_chunk_ids": ["d2"]},
    )
    assert path_grouped[0].text.startswith("[Medoid]\n")
    assert path_grouped[1].text.startswith("[Support path]\n")
    assert path_grouped[2].text.startswith("[Nearby evidence]\n")


def test_context_format_paths_do_not_call_retrieval_or_oracles() -> None:
    source = inspect.getsource(format_runner)
    forbidden = [
        "run_query_pamae",
        "answer_containing_chunk_ids",
        "gold_answers",
        "oracle_context=True",
        "global dense",
        "bm25",
    ]
    lowered = source.lower()
    for token in forbidden:
        assert token.lower() not in lowered


def test_context_serializers_do_not_access_answer_or_gold_labels() -> None:
    source = inspect.getsource(serializers).lower()
    assert "answer" not in source
    assert "gold" not in source
    assert "supporting fact" not in source


def test_common_qa_prompt_hash_is_fixed() -> None:
    assert PROMPT_HASH == EXPECTED_PROMPT_HASH
    assert PROMPT_TEXT_EXACT_MATCH is True
