from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Iterable, Sequence

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.qa.metrics import gold_answers, normalize_answer
from pamae_rag.rendering.b2_boundary_title_serializers import (
    B2_DOC_BOUNDARY_GROUPED,
    B2_FLAT,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    title_texts,
)

STOPWORDS = {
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
    "which",
    "who",
    "whom",
    "whose",
}


def _tokens(text: str) -> set[str]:
    return {tok for tok in normalize_answer(text).split() if tok and tok not in STOPWORDS}


def _contains(haystack: str, needle: str) -> bool:
    hay = normalize_answer(haystack)
    ned = normalize_answer(needle)
    return bool(ned and f" {ned} " in f" {hay} ")


def _overlap(left: Iterable[str], right: Iterable[str]) -> float:
    lset = set(left)
    rset = set(right)
    if not lset or not rset:
        return 0.0
    return float(len(lset & rset) / len(lset | rset))


def _qid_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["query_id"]): row for row in rows}


def _f1(row: dict[str, Any] | None) -> float:
    if not row:
        return 0.0
    value = row.get("f1")
    return float(value or 0.0)


def query_title_boundary_row(
    *,
    example: QueryExample,
    selected_nodes: Sequence[EvidenceNode],
    qa_rows_by_variant: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    titles = title_texts(selected_nodes)
    joined_titles = " ".join(titles)
    answers = gold_answers(example)
    answer_text = " ".join(answers)
    title_tokens = _tokens(joined_titles)
    question_tokens = _tokens(example.query)
    answer_tokens = _tokens(answer_text)
    flat = _f1(qa_rows_by_variant.get(B2_FLAT, {}).get(example.query_id))
    doc = _f1(qa_rows_by_variant.get(B2_DOC_BOUNDARY_GROUPED, {}).get(example.query_id))
    title = _f1(qa_rows_by_variant.get(B2_TITLE_GROUPED, {}).get(example.query_id))
    masked = _f1(qa_rows_by_variant.get(B2_TITLE_MASKED, {}).get(example.query_id))
    return {
        "query_id": example.query_id,
        "dataset": str(example.metadata.get("dataset") or ""),
        "title_contains_answer": any(_contains(title_text, answer) for title_text in titles for answer in answers),
        "title_contains_normalized_answer": any(_contains(title_text, answer) for title_text in titles for answer in answers),
        "title_contains_query_entity": bool(title_tokens & question_tokens),
        "title_overlap_with_question": _overlap(title_tokens, question_tokens),
        "title_overlap_with_answer": _overlap(title_tokens, answer_tokens),
        "b2_flat_f1": flat,
        "doc_boundary_grouped_f1": doc,
        "title_grouped_f1": title,
        "title_masked_f1": masked,
        "delta_doc_boundary_minus_flat": doc - flat,
        "delta_title_minus_doc_boundary": title - doc,
        "delta_title_masked_minus_flat": masked - flat,
    }


def aggregate_title_boundary_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    title_question_overlaps = [float(row.get("title_overlap_with_question", 0.0) or 0.0) for row in rows]
    med = median(title_question_overlaps) if title_question_overlaps else 0.0
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[f"title_contains_answer={bool(row.get('title_contains_answer'))}"].append(row)
        grouped[f"title_contains_query_entity={bool(row.get('title_contains_query_entity'))}"].append(row)
        bucket = "high_title_question_overlap" if float(row.get("title_overlap_with_question", 0.0) or 0.0) >= med else "low_title_question_overlap"
        grouped[bucket].append(row)

    group_payload: dict[str, Any] = {}
    for name, group_rows in sorted(grouped.items()):
        group_payload[name] = {
            "count": len(group_rows),
            "mean_b2_flat_f1": mean([float(row["b2_flat_f1"]) for row in group_rows]),
            "mean_doc_boundary_grouped_f1": mean([float(row["doc_boundary_grouped_f1"]) for row in group_rows]),
            "mean_title_grouped_f1": mean([float(row["title_grouped_f1"]) for row in group_rows]),
            "mean_delta_doc_boundary_minus_flat": mean([float(row["delta_doc_boundary_minus_flat"]) for row in group_rows]),
            "mean_delta_title_minus_doc_boundary": mean([float(row["delta_title_minus_doc_boundary"]) for row in group_rows]),
        }

    mean_doc_delta = mean([float(row["delta_doc_boundary_minus_flat"]) for row in rows])
    mean_title_delta = mean([float(row["delta_title_minus_doc_boundary"]) for row in rows])
    return {
        "num_queries": len(rows),
        "title_contains_answer_rate": mean([1.0 if row.get("title_contains_answer") else 0.0 for row in rows]),
        "title_contains_query_entity_rate": mean([1.0 if row.get("title_contains_query_entity") else 0.0 for row in rows]),
        "mean_title_question_overlap": mean([float(row.get("title_overlap_with_question", 0.0) or 0.0) for row in rows]),
        "mean_title_answer_overlap": mean([float(row.get("title_overlap_with_answer", 0.0) or 0.0) for row in rows]),
        "mean_delta_doc_boundary_minus_flat": mean_doc_delta,
        "mean_delta_title_minus_doc_boundary": mean_title_delta,
        "title_dependency_score": mean_title_delta,
        "boundary_generalization_score": mean_doc_delta,
        "groups": group_payload,
    }


def qa_rows_by_variant(variant_rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    return {variant: _qid_rows(rows) for variant, rows in variant_rows.items()}
