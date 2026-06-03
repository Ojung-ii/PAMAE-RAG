from __future__ import annotations

import inspect

import numpy as np

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.qa.generator import PROMPT_HASH
from pamae_rag.rendering import graph_grounded_surface as surface
from pamae_rag.rendering.graph_grounded_surface import (
    B2_FLAT,
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_TITLE_PLUS_GROUNDING_ENTITY,
    build_graph_grounding_cache,
    format_b2_graph_grounded_context_nodes,
)

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _node(node_id: str, text: str, title: str = "Forbidden Title") -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=np.asarray([1.0, 0.0], dtype=float),
        relevance=1.0,
        token_count=max(1, len(text.split())),
        node_type="chunk",
        is_anchor_candidate=True,
        metadata={"title": title},
    )


def test_graph_grounded_formatters_preserve_chunk_ids_and_order() -> None:
    nodes = (
        _node("tree", "Entity A connects to Entity B."),
        _node("shell", "Entity B supports the shell chunk."),
    )
    cache = build_graph_grounding_cache(
        nodes,
        support_tree_node_ids=["tree"],
        roles_by_node_id={"tree": {"role": "strict_tree"}, "shell": {"role": "shell1"}},
    )

    for name in surface.GRAPH_GROUNDED_FORMATS:
        formatted = format_b2_graph_grounded_context_nodes(nodes, format_name=name, grounding_cache=cache)
        assert [node.node_id for node in formatted.nodes] == ["tree", "shell"]
        assert formatted.diagnostics["selected_chunk_ids"] == ["tree", "shell"]
        assert formatted.diagnostics["selected_chunk_order"] == ["tree", "shell"]


def test_shell_grounding_selects_entity_connecting_shell_to_tree() -> None:
    nodes = (
        _node("anchor", "Entity Alpha starts the chain."),
        _node("tree", "Entity Alpha connects to Entity Beta."),
        _node("shell", "Entity Beta appears in the shell evidence."),
    )
    cache = build_graph_grounding_cache(
        nodes,
        support_tree_node_ids=["anchor", "tree"],
        roles_by_node_id={
            "anchor": {"role": "medoid", "role_priority": 0, "path_position": 0},
            "tree": {"role": "strict_tree", "role_priority": 3, "path_position": 1},
            "shell": {"role": "shell1", "role_priority": 4, "path_position": 10**9},
        },
        distance_matrix=np.asarray(
            [
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=float,
        ),
    )

    assert cache.headers["shell"].nearest_tree_node_id == "tree"
    assert cache.headers["shell"].entities[:1] == ("Entity Beta",)
    assert cache.headers["shell"].source == "shell_to_tree_shared_entity"


def test_grounding_only_variants_do_not_emit_actual_title_metadata() -> None:
    nodes = (_node("c1", "Chunk text with Entity B.", title="Do Not Emit"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    for name in (B2_GROUNDING_ENTITY_HEADER, B2_GROUNDING_ENTITY_PLUS_SOURCE_ID, B2_PATH_ROLE_GROUNDING_HEADER):
        formatted = format_b2_graph_grounded_context_nodes(nodes, format_name=name, grounding_cache=cache)
        assert "Do Not Emit" not in formatted.nodes[0].text
        assert formatted.diagnostics["grounding_only_title_leak_count"] == 0


def test_grounding_only_variants_filter_entity_surface_that_equals_title() -> None:
    nodes = (_node("c1", "Visible Title connects to Entity B.", title="Visible Title"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    formatted = format_b2_graph_grounded_context_nodes(
        nodes,
        format_name=B2_GROUNDING_ENTITY_HEADER,
        grounding_cache=cache,
    )

    header = formatted.nodes[0].text.splitlines()[0]
    assert "Visible Title" not in header
    assert formatted.diagnostics["grounding_only_title_leak_count"] == 0


def test_grounding_only_variants_do_not_reconstruct_title_from_multiple_entities() -> None:
    nodes = (_node("c1", "Dan Turner appears in Hollywood Detective.", title="Dan Turner, Hollywood Detective"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    formatted = format_b2_graph_grounded_context_nodes(
        nodes,
        format_name=B2_GROUNDING_ENTITY_HEADER,
        grounding_cache=cache,
    )

    header = formatted.nodes[0].text.splitlines()[0]
    assert "Dan Turner, Hollywood Detective" not in header
    assert formatted.diagnostics["grounding_only_title_leak_count"] == 0


def test_grounding_title_leak_detection_is_token_aware_and_header_only() -> None:
    nodes = (_node("c1", "Marthandan is an Indian director.\nG. Marthandan appears in body text.", title="G. Marthandan"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    formatted = format_b2_graph_grounded_context_nodes(
        nodes,
        format_name=B2_GROUNDING_ENTITY_HEADER,
        grounding_cache=cache,
    )

    assert formatted.diagnostics["grounding_only_title_leak_count"] == 0


def test_title_masked_hides_title_but_title_grouped_uses_it() -> None:
    nodes = (_node("c1", "Chunk text with Entity B.", title="Visible Title"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    masked = format_b2_graph_grounded_context_nodes(nodes, format_name=B2_TITLE_MASKED, grounding_cache=cache)
    grouped = format_b2_graph_grounded_context_nodes(nodes, format_name=B2_TITLE_GROUPED, grounding_cache=cache)

    assert "[TITLE_MASKED]" in masked.nodes[0].text
    assert "Visible Title" not in masked.nodes[0].text
    assert "Visible Title" in grouped.nodes[0].text


def test_token_accounting_and_determinism() -> None:
    nodes = (
        _node("tree", "Entity A connects to Entity B."),
        _node("shell", "Entity B supports the shell chunk."),
    )
    cache = build_graph_grounding_cache(
        nodes,
        support_tree_node_ids=["tree"],
        roles_by_node_id={"tree": {"role": "strict_tree"}, "shell": {"role": "shell1"}},
    )
    first = format_b2_graph_grounded_context_nodes(nodes, format_name=B2_GROUNDING_ENTITY_PLUS_SOURCE_ID, grounding_cache=cache)
    second = format_b2_graph_grounded_context_nodes(nodes, format_name=B2_GROUNDING_ENTITY_PLUS_SOURCE_ID, grounding_cache=cache)

    assert first.diagnostics["context_tokens"] > 0
    assert first.diagnostics["context_text_hash"] == second.diagnostics["context_text_hash"]


def test_no_retrieval_or_oracle_calls_in_formatter_source() -> None:
    source_text = inspect.getsource(surface)
    forbidden = (
        "run_query_pamae",
        "render_semantic_carrier_indices",
        "candidate_expansion",
        "gold_node_ids",
        "gold_answers",
        ".answer",
        "answer_containing",
        "oracle",
        "BM25",
        "dense",
    )
    for needle in forbidden:
        assert needle not in source_text


def test_common_qa_prompt_hash_is_fixed() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_title_plus_grounding_is_diagnostic_title_format() -> None:
    nodes = (_node("c1", "Chunk text with Entity B.", title="Visible Title"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    formatted = format_b2_graph_grounded_context_nodes(
        nodes,
        format_name=B2_TITLE_PLUS_GROUNDING_ENTITY,
        grounding_cache=cache,
    )

    assert "Title: Visible Title" in formatted.nodes[0].text
    assert formatted.diagnostics["uses_actual_title_text"] is True


def test_b2_flat_keeps_original_text() -> None:
    nodes = (_node("c1", "Original Entity B evidence.", title="Visible Title"),)
    cache = build_graph_grounding_cache(nodes, support_tree_node_ids=["c1"], roles_by_node_id={"c1": {"role": "medoid"}})

    formatted = format_b2_graph_grounded_context_nodes(nodes, format_name=B2_FLAT, grounding_cache=cache)

    assert formatted.nodes[0].text == "Original Entity B evidence."
