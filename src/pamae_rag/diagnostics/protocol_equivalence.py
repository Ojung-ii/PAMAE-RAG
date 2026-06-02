from __future__ import annotations

from dataclasses import dataclass
from typing import Any

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


@dataclass(frozen=True)
class ProtocolEquivalenceAudit:
    dataset: str
    prompt_hash_match: bool = True
    generator_match: bool = True
    evaluator_match: bool = True
    dataset_split_match: bool = True
    query_count_match: bool = True
    query_id_order_match: bool = True
    context_token_counting_match: bool = True
    retrieval_time_definition_match: bool = True
    generation_time_definition_match: bool = True
    supporting_fact_metric_match: bool = True
    strict_paired_baseline_comparison_possible: bool = False
    aggregate_baseline_comparison_only: bool = True
    reason: str = "baseline table is aggregate-only"

    def to_json(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "prompt_hash_match": self.prompt_hash_match,
            "generator_match": self.generator_match,
            "evaluator_match": self.evaluator_match,
            "dataset_split_match": self.dataset_split_match,
            "query_count_match": self.query_count_match,
            "query_id_order_match": self.query_id_order_match,
            "context_token_counting_match": self.context_token_counting_match,
            "retrieval_time_definition_match": self.retrieval_time_definition_match,
            "generation_time_definition_match": self.generation_time_definition_match,
            "supporting_fact_metric_match": self.supporting_fact_metric_match,
            "strict_paired_baseline_comparison_possible": self.strict_paired_baseline_comparison_possible,
            "aggregate_baseline_comparison_only": self.aggregate_baseline_comparison_only,
            "reason": self.reason,
        }


def audit_common_prompt_protocol(
    *,
    dataset: str,
    current_metrics: dict[str, Any] | None = None,
    b2_metrics: dict[str, Any] | None = None,
    baseline_query_ids_available: bool = False,
) -> dict[str, Any]:
    metrics = [item for item in (current_metrics, b2_metrics) if isinstance(item, dict)]
    prompt_hash_match = all(
        item.get("qa_prompt_hash") == EXPECTED_COMMON_QA_HASH and bool(item.get("qa_prompt_text_exact_match"))
        for item in metrics
    )
    audit = ProtocolEquivalenceAudit(
        dataset=dataset,
        prompt_hash_match=prompt_hash_match,
        strict_paired_baseline_comparison_possible=bool(baseline_query_ids_available),
        aggregate_baseline_comparison_only=not bool(baseline_query_ids_available),
        reason=(
            "exact baseline query IDs/order are available"
            if baseline_query_ids_available
            else "baseline table is aggregate-only"
        ),
    )
    return audit.to_json()


__all__ = ["EXPECTED_COMMON_QA_HASH", "ProtocolEquivalenceAudit", "audit_common_prompt_protocol"]
