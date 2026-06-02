from __future__ import annotations

from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.graph.content_graph import normalize_content_text
from pamae_rag.rendering.b2_metadata_surface_serializers import (
    B2_CHUNK_ENTITY_HEADER,
    B2_ENTITY_PLUS_SOURCE_HEADER,
    B2_FLAT,
    B2_SOURCE_PATH_HEADER,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_TITLE_PLUS_ENTITY_HEADER,
    MetadataSurfaceCache,
    format_b2_metadata_surface_context_nodes,
    title_texts,
)


_STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}


def _tokens(text: object) -> set[str]:
    return {token for token in normalize_content_text(str(text)).split() if token and token not in _STOP}


def _contains(haystack: Iterable[str], needle: object) -> bool:
    normalized = normalize_content_text(str(needle))
    if not normalized:
        return False
    return any(normalized in normalize_content_text(text) for text in haystack)


def _overlap(left: Iterable[str], right: object) -> float:
    left_tokens = set().union(*(_tokens(text) for text in left)) if left else set()
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return float(len(left_tokens & right_tokens) / len(right_tokens))


def _qid_rows(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("query_id")): row for row in rows}


def qa_rows_by_variant(rows_by_variant: Mapping[str, Sequence[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    return {variant: _qid_rows(rows) for variant, rows in rows_by_variant.items()}


def _f1(rows_by_variant: Mapping[str, Mapping[str, dict[str, Any]]], variant: str, query_id: str) -> float:
    row = rows_by_variant.get(variant, {}).get(str(query_id), {})
    return float(row.get("f1", row.get("qa_f1", 0.0)) or 0.0)


def _entity_surfaces(
    *,
    selected_nodes: Sequence[EvidenceNode],
    graph_nodes: Sequence[EvidenceNode],
    surface_cache: MetadataSurfaceCache | None = None,
) -> tuple[list[str], float, bool]:
    formatted = format_b2_metadata_surface_context_nodes(
        selected_nodes,
        format_name=B2_CHUNK_ENTITY_HEADER,
        graph_nodes=graph_nodes,
        surface_cache=surface_cache,
    )
    surfaces: list[str] = []
    counts: list[int] = []
    truncated = False
    for node in formatted.nodes:
        node_surfaces = [str(value) for value in node.metadata.get("metadata_surface_entities", [])]
        surfaces.extend(node_surfaces)
        counts.append(len(node_surfaces))
        truncated = truncated or bool(node.metadata.get("metadata_surface_entity_truncated", False))
    return surfaces, float(sum(counts) / len(counts)) if counts else 0.0, truncated


def query_metadata_surface_row(
    *,
    example: QueryExample,
    selected_nodes: Sequence[EvidenceNode],
    qa_rows_by_variant: Mapping[str, Mapping[str, dict[str, Any]]],
    surface_cache: MetadataSurfaceCache | None = None,
) -> dict[str, Any]:
    titles = title_texts(selected_nodes)
    entity_surfaces, entity_count_mean, entity_header_truncated = _entity_surfaces(
        selected_nodes=selected_nodes,
        graph_nodes=example.nodes,
        surface_cache=surface_cache,
    )
    answer = example.answer or ""
    flat_f1 = _f1(qa_rows_by_variant, B2_FLAT, example.query_id)
    title_f1 = _f1(qa_rows_by_variant, B2_TITLE_GROUPED, example.query_id)
    entity_f1 = _f1(qa_rows_by_variant, B2_CHUNK_ENTITY_HEADER, example.query_id)
    source_f1 = _f1(qa_rows_by_variant, B2_SOURCE_PATH_HEADER, example.query_id)
    entity_source_f1 = _f1(qa_rows_by_variant, B2_ENTITY_PLUS_SOURCE_HEADER, example.query_id)
    masked_f1 = _f1(qa_rows_by_variant, B2_TITLE_MASKED, example.query_id)
    title_entity_f1 = _f1(qa_rows_by_variant, B2_TITLE_PLUS_ENTITY_HEADER, example.query_id)
    return {
        "query_id": example.query_id,
        "dataset": example.metadata.get("dataset"),
        "title_contains_answer": _contains(titles, answer),
        "title_contains_query_entity": _overlap(titles, example.query) > 0.0,
        "title_overlap_with_question": _overlap(titles, example.query),
        "title_overlap_with_answer": _overlap(titles, answer),
        "entity_header_contains_answer": _contains(entity_surfaces, answer),
        "entity_header_contains_query_entity": _overlap(entity_surfaces, example.query) > 0.0,
        "entity_header_overlap_with_question": _overlap(entity_surfaces, example.query),
        "entity_header_overlap_with_answer": _overlap(entity_surfaces, answer),
        "entity_count_mean": entity_count_mean,
        "entity_header_truncated": entity_header_truncated,
        "b2_flat_f1": flat_f1,
        "title_grouped_f1": title_f1,
        "title_masked_f1": masked_f1,
        "chunk_entity_header_f1": entity_f1,
        "source_path_header_f1": source_f1,
        "entity_plus_source_header_f1": entity_source_f1,
        "title_plus_entity_header_f1": title_entity_f1,
        "delta_title_minus_flat": title_f1 - flat_f1,
        "delta_entity_minus_flat": entity_f1 - flat_f1,
        "delta_source_minus_flat": source_f1 - flat_f1,
        "delta_entity_source_minus_flat": entity_source_f1 - flat_f1,
        "delta_title_minus_entity_source": title_f1 - entity_source_f1,
    }


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _group(rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "count": len(rows),
        "mean_b2_flat_f1": _mean([float(row["b2_flat_f1"]) for row in rows]),
        "mean_title_grouped_f1": _mean([float(row["title_grouped_f1"]) for row in rows]),
        "mean_chunk_entity_header_f1": _mean([float(row["chunk_entity_header_f1"]) for row in rows]),
        "mean_source_path_header_f1": _mean([float(row["source_path_header_f1"]) for row in rows]),
        "mean_entity_plus_source_header_f1": _mean([float(row["entity_plus_source_header_f1"]) for row in rows]),
        "mean_delta_title_minus_flat": _mean([float(row["delta_title_minus_flat"]) for row in rows]),
        "mean_delta_entity_minus_flat": _mean([float(row["delta_entity_minus_flat"]) for row in rows]),
        "mean_delta_entity_source_minus_flat": _mean([float(row["delta_entity_source_minus_flat"]) for row in rows]),
        "mean_delta_title_minus_entity_source": _mean([float(row["delta_title_minus_entity_source"]) for row in rows]),
    }


def aggregate_metadata_surface_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "num_queries": 0,
            "title_dependency_score": 0.0,
            "entity_replacement_score": 0.0,
            "source_boundary_score": 0.0,
            "metadata_generalization_score": 0.0,
            "groups": {},
        }

    title_question_overlaps = [float(row["title_overlap_with_question"]) for row in rows]
    entity_question_overlaps = [float(row["entity_header_overlap_with_question"]) for row in rows]
    title_threshold = median(title_question_overlaps)
    entity_threshold = median(entity_question_overlaps)
    groups: dict[str, list[dict[str, Any]]] = {
        "title_contains_answer=True": [row for row in rows if row["title_contains_answer"]],
        "title_contains_answer=False": [row for row in rows if not row["title_contains_answer"]],
        "title_contains_query_entity=True": [row for row in rows if row["title_contains_query_entity"]],
        "title_contains_query_entity=False": [row for row in rows if not row["title_contains_query_entity"]],
        "entity_header_contains_answer=True": [row for row in rows if row["entity_header_contains_answer"]],
        "entity_header_contains_answer=False": [row for row in rows if not row["entity_header_contains_answer"]],
        "entity_header_contains_query_entity=True": [row for row in rows if row["entity_header_contains_query_entity"]],
        "entity_header_contains_query_entity=False": [row for row in rows if not row["entity_header_contains_query_entity"]],
        "high_title_question_overlap": [row for row in rows if float(row["title_overlap_with_question"]) >= title_threshold],
        "low_title_question_overlap": [row for row in rows if float(row["title_overlap_with_question"]) < title_threshold],
        "high_entity_question_overlap": [row for row in rows if float(row["entity_header_overlap_with_question"]) >= entity_threshold],
        "low_entity_question_overlap": [row for row in rows if float(row["entity_header_overlap_with_question"]) < entity_threshold],
    }

    title_f1 = _mean([float(row["title_grouped_f1"]) for row in rows])
    flat_f1 = _mean([float(row["b2_flat_f1"]) for row in rows])
    entity_f1 = _mean([float(row["chunk_entity_header_f1"]) for row in rows])
    source_f1 = _mean([float(row["source_path_header_f1"]) for row in rows])
    entity_source_f1 = _mean([float(row["entity_plus_source_header_f1"]) for row in rows])

    return {
        "num_queries": len(rows),
        "title_contains_answer_rate": _mean([1.0 if row["title_contains_answer"] else 0.0 for row in rows]),
        "title_contains_query_entity_rate": _mean([1.0 if row["title_contains_query_entity"] else 0.0 for row in rows]),
        "entity_header_contains_answer_rate": _mean([1.0 if row["entity_header_contains_answer"] else 0.0 for row in rows]),
        "entity_header_contains_query_entity_rate": _mean([1.0 if row["entity_header_contains_query_entity"] else 0.0 for row in rows]),
        "mean_title_question_overlap": _mean([float(row["title_overlap_with_question"]) for row in rows]),
        "mean_title_answer_overlap": _mean([float(row["title_overlap_with_answer"]) for row in rows]),
        "mean_entity_question_overlap": _mean([float(row["entity_header_overlap_with_question"]) for row in rows]),
        "mean_entity_answer_overlap": _mean([float(row["entity_header_overlap_with_answer"]) for row in rows]),
        "entity_header_truncation_rate": _mean([1.0 if row["entity_header_truncated"] else 0.0 for row in rows]),
        "entity_count_mean": _mean([float(row["entity_count_mean"]) for row in rows]),
        "title_dependency_score": title_f1 - entity_source_f1,
        "entity_replacement_score": entity_f1 - flat_f1,
        "source_boundary_score": source_f1 - flat_f1,
        "metadata_generalization_score": entity_source_f1 - flat_f1,
        "groups": {name: _group(group_rows) for name, group_rows in groups.items() if group_rows},
    }
