from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Mapping, Sequence

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.graph.content_graph import normalize_content_text
from pamae_rag.qa.metrics import f1_score, gold_answers
from pamae_rag.rendering.graph_grounded_surface import (
    B2_FLAT,
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_GROUPED,
    GraphGroundingCache,
    grounding_entity_texts,
    title_texts,
)


def _tokens(text: object) -> set[str]:
    return set(normalize_content_text(str(text)).split())


def _overlap(left_values: Sequence[str], right: object) -> float:
    left_tokens = set()
    for value in left_values:
        left_tokens |= _tokens(value)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return float(len(left_tokens & right_tokens) / max(len(left_tokens), 1))


def _contains_any(values: Sequence[str], needles: Sequence[str]) -> bool:
    haystack = f" {' '.join(normalize_content_text(value) for value in values)} "
    for needle in needles:
        normalized = normalize_content_text(needle)
        if normalized and f" {normalized} " in haystack:
            return True
    return False


def _query_entity_present(values: Sequence[str], query: str) -> bool:
    query_tokens = _tokens(query)
    if not query_tokens:
        return False
    for value in values:
        if _tokens(value) & query_tokens:
            return True
    return False


def _qa_f1(qa_rows_by_variant: Mapping[str, Mapping[str, dict[str, Any]]], variant: str, query_id: str) -> float:
    row = qa_rows_by_variant.get(variant, {}).get(str(query_id), {})
    return float(row.get("f1", row.get("qa_f1", 0.0)) or 0.0)


def qa_rows_by_variant(rows_by_variant: Mapping[str, Sequence[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        variant: {str(row.get("query_id")): dict(row) for row in rows}
        for variant, rows in rows_by_variant.items()
    }


def query_grounding_entity_attribution_row(
    *,
    example: QueryExample,
    selected_nodes: Sequence[EvidenceNode],
    qa_rows_by_variant: Mapping[str, Mapping[str, dict[str, Any]]],
    grounding_cache: GraphGroundingCache,
) -> dict[str, Any]:
    query_id = str(example.query_id)
    answers = gold_answers(example)
    title_values = title_texts(selected_nodes)
    grounding_values = grounding_entity_texts(selected_nodes, grounding_cache=grounding_cache)
    title_norm = {normalize_content_text(value) for value in title_values if normalize_content_text(value)}
    grounding_norm = {normalize_content_text(value) for value in grounding_values if normalize_content_text(value)}
    b2_flat_f1 = _qa_f1(qa_rows_by_variant, B2_FLAT, query_id)
    title_grouped_f1 = _qa_f1(qa_rows_by_variant, B2_TITLE_GROUPED, query_id)
    grounding_entity_header_f1 = _qa_f1(qa_rows_by_variant, B2_GROUNDING_ENTITY_HEADER, query_id)
    grounding_entity_source_f1 = _qa_f1(qa_rows_by_variant, B2_GROUNDING_ENTITY_PLUS_SOURCE_ID, query_id)
    path_role_grounding_f1 = _qa_f1(qa_rows_by_variant, B2_PATH_ROLE_GROUNDING_HEADER, query_id)
    answer_text = " ".join(answers)
    return {
        "query_id": query_id,
        "dataset": str(example.metadata.get("dataset", "")),
        "title_contains_answer": _contains_any(title_values, answers),
        "title_contains_query_entity": _query_entity_present(title_values, example.query),
        "title_overlap_with_question": _overlap(title_values, example.query),
        "title_overlap_with_answer": _overlap(title_values, answer_text),
        "grounding_contains_answer": _contains_any(grounding_values, answers),
        "grounding_contains_query_entity": _query_entity_present(grounding_values, example.query),
        "grounding_overlap_with_question": _overlap(grounding_values, example.query),
        "grounding_overlap_with_answer": _overlap(grounding_values, answer_text),
        "grounding_matches_title": bool(title_norm & grounding_norm),
        "grounding_entity_count_mean": float(
            sum(len(grounding_cache.headers.get(node.node_id).entities) for node in selected_nodes if node.node_id in grounding_cache.headers)
            / max(len(selected_nodes), 1)
        ),
        "grounding_entity_truncated": any(
            bool(grounding_cache.headers.get(node.node_id).truncated)
            for node in selected_nodes
            if node.node_id in grounding_cache.headers
        ),
        "b2_flat_f1": b2_flat_f1,
        "title_grouped_f1": title_grouped_f1,
        "grounding_entity_header_f1": grounding_entity_header_f1,
        "grounding_entity_source_f1": grounding_entity_source_f1,
        "path_role_grounding_f1": path_role_grounding_f1,
        "delta_title_minus_flat": title_grouped_f1 - b2_flat_f1,
        "delta_grounding_minus_flat": grounding_entity_header_f1 - b2_flat_f1,
        "delta_grounding_source_minus_flat": grounding_entity_source_f1 - b2_flat_f1,
        "delta_title_minus_grounding": title_grouped_f1 - grounding_entity_source_f1,
    }


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median(values: Sequence[float]) -> float:
    return float(median(values)) if values else 0.0


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
    return _mean([1.0 if bool(row.get(key)) else 0.0 for row in rows])


def _group(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(bool(row.get(key)))].append(row)
    return {
        value: {
            "count": len(group_rows),
            "mean_delta_title_minus_flat": _mean([float(row.get("delta_title_minus_flat", 0.0) or 0.0) for row in group_rows]),
            "mean_delta_grounding_source_minus_flat": _mean(
                [float(row.get("delta_grounding_source_minus_flat", 0.0) or 0.0) for row in group_rows]
            ),
            "mean_delta_title_minus_grounding": _mean(
                [float(row.get("delta_title_minus_grounding", 0.0) or 0.0) for row in group_rows]
            ),
        }
        for value, group_rows in sorted(grouped.items())
    }


def aggregate_grounding_entity_attribution(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    row_list = [dict(row) for row in rows]
    if not row_list:
        return {
            "title_dependency_score": 0.0,
            "grounding_replacement_score": 0.0,
            "grounding_title_match_rate": 0.0,
            "grounding_generalization_score": 0.0,
        }
    title_f1 = [float(row.get("title_grouped_f1", 0.0) or 0.0) for row in row_list]
    flat_f1 = [float(row.get("b2_flat_f1", 0.0) or 0.0) for row in row_list]
    grounding_f1 = [float(row.get("grounding_entity_header_f1", 0.0) or 0.0) for row in row_list]
    grounding_source_f1 = [float(row.get("grounding_entity_source_f1", 0.0) or 0.0) for row in row_list]
    return {
        "num_queries": len(row_list),
        "title_contains_answer_rate": _rate(row_list, "title_contains_answer"),
        "title_contains_query_entity_rate": _rate(row_list, "title_contains_query_entity"),
        "grounding_contains_answer_rate": _rate(row_list, "grounding_contains_answer"),
        "grounding_contains_query_entity_rate": _rate(row_list, "grounding_contains_query_entity"),
        "grounding_title_match_rate": _rate(row_list, "grounding_matches_title"),
        "mean_title_question_overlap": _mean([float(row.get("title_overlap_with_question", 0.0) or 0.0) for row in row_list]),
        "median_title_question_overlap": _median([float(row.get("title_overlap_with_question", 0.0) or 0.0) for row in row_list]),
        "mean_grounding_question_overlap": _mean(
            [float(row.get("grounding_overlap_with_question", 0.0) or 0.0) for row in row_list]
        ),
        "median_grounding_question_overlap": _median(
            [float(row.get("grounding_overlap_with_question", 0.0) or 0.0) for row in row_list]
        ),
        "mean_title_answer_overlap": _mean([float(row.get("title_overlap_with_answer", 0.0) or 0.0) for row in row_list]),
        "mean_grounding_answer_overlap": _mean(
            [float(row.get("grounding_overlap_with_answer", 0.0) or 0.0) for row in row_list]
        ),
        "grounding_entity_truncation_rate": _rate(row_list, "grounding_entity_truncated"),
        "mean_grounding_entity_count": _mean([float(row.get("grounding_entity_count_mean", 0.0) or 0.0) for row in row_list]),
        "title_dependency_score": _mean(title_f1) - _mean(grounding_source_f1),
        "grounding_replacement_score": _mean(grounding_f1) - _mean(flat_f1),
        "grounding_generalization_score": _mean(grounding_source_f1) - _mean(flat_f1),
        "mean_delta_title_minus_flat": _mean([float(row.get("delta_title_minus_flat", 0.0) or 0.0) for row in row_list]),
        "mean_delta_grounding_minus_flat": _mean([float(row.get("delta_grounding_minus_flat", 0.0) or 0.0) for row in row_list]),
        "mean_delta_grounding_source_minus_flat": _mean(
            [float(row.get("delta_grounding_source_minus_flat", 0.0) or 0.0) for row in row_list]
        ),
        "mean_delta_title_minus_grounding": _mean([float(row.get("delta_title_minus_grounding", 0.0) or 0.0) for row in row_list]),
        "by_title_contains_answer": _group(row_list, "title_contains_answer"),
        "by_title_contains_query_entity": _group(row_list, "title_contains_query_entity"),
        "by_grounding_contains_answer": _group(row_list, "grounding_contains_answer"),
        "by_grounding_contains_query_entity": _group(row_list, "grounding_contains_query_entity"),
        "by_grounding_matches_title": _group(row_list, "grounding_matches_title"),
    }


__all__ = [
    "aggregate_grounding_entity_attribution",
    "qa_rows_by_variant",
    "query_grounding_entity_attribution_row",
]
