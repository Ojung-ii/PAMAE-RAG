from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from pamae_rag.data.schema import QueryExample


CURRENT_RENDERER = "current_renderer"
B2_RENDERER = "tree_shell1_semantic_query_order"
ORACLE_VARIANTS = frozenset(
    {
        "gold_support_oracle",
        "answer_containing_oracle",
        "answer_copy_oracle",
        "b2_candidate_pool_answer_oracle",
        "b2_candidate_pool_gold_oracle",
        "b2_rendered_answer_oracle",
    }
)


def normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains_normalized_answer(text: str, answer: str | None) -> bool:
    answer_norm = normalize_answer(answer)
    if not answer_norm:
        return False
    text_norm = normalize_answer(text)
    return answer_norm in text_norm


def answer_containing_node_ids(example: QueryExample) -> set[str]:
    return {
        node.node_id
        for node in example.nodes
        if example.answer is not None and contains_normalized_answer(node.text, example.answer)
    }


def is_oracle_variant(variant: str) -> bool:
    return variant in ORACLE_VARIANTS


def adoption_candidate_variants(variants: Iterable[str]) -> list[str]:
    return [variant for variant in variants if not is_oracle_variant(variant)]


@dataclass(frozen=True)
class CandidatePoolGap:
    query_count: int
    answer_in_Tq_rate: float
    answer_in_S1_rate: float
    answer_in_Tq_union_S1_rate: float
    answer_rendered_by_B2_rate: float
    answer_in_candidate_but_not_rendered_rate: float
    answer_rendered_but_qa_fail_rate: float

    def to_json(self) -> dict[str, Any]:
        return {
            "query_count": self.query_count,
            "answer_in_Tq_rate": self.answer_in_Tq_rate,
            "answer_in_S1_rate": self.answer_in_S1_rate,
            "answer_in_Tq_union_S1_rate": self.answer_in_Tq_union_S1_rate,
            "answer_rendered_by_B2_rate": self.answer_rendered_by_B2_rate,
            "answer_in_candidate_but_not_rendered_rate": self.answer_in_candidate_but_not_rendered_rate,
            "answer_rendered_but_qa_fail_rate": self.answer_rendered_but_qa_fail_rate,
        }


def _any_intersection(a: Iterable[str], b: Iterable[str]) -> bool:
    return bool(set(a) & set(b))


def decompose_candidate_pool_gap(rows: Iterable[dict[str, Any]]) -> CandidatePoolGap:
    total = 0
    in_tq = 0
    in_s1 = 0
    in_pool = 0
    rendered = 0
    in_pool_not_rendered = 0
    rendered_qa_fail = 0
    for row in rows:
        answer_ids = set(str(x) for x in row.get("answer_chunk_ids", ()))
        if not answer_ids:
            continue
        total += 1
        tq_ids = set(str(x) for x in row.get("tq_chunk_ids", ()))
        s1_ids = set(str(x) for x in row.get("s1_chunk_ids", ()))
        rendered_ids = set(str(x) for x in row.get("rendered_chunk_ids", ()))
        answer_tq = _any_intersection(answer_ids, tq_ids)
        answer_s1 = _any_intersection(answer_ids, s1_ids)
        answer_pool = answer_tq or answer_s1
        answer_rendered = _any_intersection(answer_ids, rendered_ids)
        qa_f1 = float(row.get("qa_f1") or 0.0)
        in_tq += int(answer_tq)
        in_s1 += int(answer_s1)
        in_pool += int(answer_pool)
        rendered += int(answer_rendered)
        in_pool_not_rendered += int(answer_pool and not answer_rendered)
        rendered_qa_fail += int(answer_rendered and qa_f1 <= 0.0)
    denom = max(total, 1)
    return CandidatePoolGap(
        query_count=total,
        answer_in_Tq_rate=in_tq / denom,
        answer_in_S1_rate=in_s1 / denom,
        answer_in_Tq_union_S1_rate=in_pool / denom,
        answer_rendered_by_B2_rate=rendered / denom,
        answer_in_candidate_but_not_rendered_rate=in_pool_not_rendered / denom,
        answer_rendered_but_qa_fail_rate=rendered_qa_fail / denom,
    )


def same_query_id_order(variant_rows: dict[str, list[dict[str, Any]]]) -> bool:
    orders = [[str(row.get("query_id")) for row in rows] for rows in variant_rows.values()]
    return all(order == orders[0] for order in orders[1:]) if orders else True


def oracle_gap(oracle_f1: float | None, method_f1: float | None) -> float | None:
    if oracle_f1 is None or method_f1 is None:
        return None
    return float(oracle_f1 - method_f1)


def oracle_closure(method_f1: float | None, current_f1: float | None, answer_oracle_f1: float | None) -> float | None:
    if method_f1 is None or current_f1 is None or answer_oracle_f1 is None:
        return None
    denom = answer_oracle_f1 - current_f1
    if denom <= 0:
        return None
    return float((method_f1 - current_f1) / denom)


def classify_bottleneck(
    *,
    protocol_equivalent: bool,
    candidate_gap: CandidatePoolGap | None,
    b2_f1: float | None,
    answer_oracle_f1: float | None,
    gold_oracle_f1: float | None,
    answer_copy_f1: float | None,
) -> str:
    if not protocol_equivalent:
        return "PROTOCOL_MISMATCH"
    if candidate_gap is None or answer_oracle_f1 is None or b2_f1 is None:
        return "NO_CLEAR_BOTTLENECK"
    answer_gap = answer_oracle_f1 - b2_f1
    if answer_gap <= 0.01:
        return "NO_CLEAR_BOTTLENECK"
    if candidate_gap.answer_in_Tq_union_S1_rate < 0.5:
        return "CANDIDATE_POOL_GAP"
    if candidate_gap.answer_rendered_by_B2_rate + 0.2 < candidate_gap.answer_in_Tq_union_S1_rate:
        return "RENDERING_ORDER_GAP"
    if candidate_gap.answer_rendered_by_B2_rate >= 0.5 and answer_gap > 0.02:
        return "CONTEXT_FORMAT_GAP"
    if answer_copy_f1 is not None and answer_copy_f1 > answer_oracle_f1 + 0.05:
        return "GENERATOR_CEILING_GAP"
    if gold_oracle_f1 is not None and gold_oracle_f1 + 0.05 < answer_oracle_f1:
        return "GOLD_ANSWER_SURFACE_GAP"
    return "NO_CLEAR_BOTTLENECK"


__all__ = [
    "B2_RENDERER",
    "CURRENT_RENDERER",
    "ORACLE_VARIANTS",
    "CandidatePoolGap",
    "adoption_candidate_variants",
    "answer_containing_node_ids",
    "classify_bottleneck",
    "contains_normalized_answer",
    "decompose_candidate_pool_gap",
    "is_oracle_variant",
    "normalize_answer",
    "oracle_closure",
    "oracle_gap",
    "same_query_id_order",
]
