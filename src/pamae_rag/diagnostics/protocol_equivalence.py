from __future__ import annotations

from dataclasses import dataclass
from typing import Any


EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


@dataclass(frozen=True)
class ProtocolEquivalenceAudit:
    dataset: str
    prompt_hash_match: bool
    generator_match: bool
    evaluator_match: bool
    dataset_split_match: bool
    query_count_match: bool
    query_id_order_match: bool
    context_token_counting_match: bool
    retrieval_time_definition_match: bool
    generation_time_definition_match: bool
    supporting_fact_metric_match: bool
    strict_paired_baseline_comparison_possible: bool
    aggregate_baseline_comparison_only: bool
    reason: str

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


def audit_common_prompt_native_protocol(
    *,
    dataset: str,
    prompt_hash: str | None,
    exact_baseline_query_ids_available: bool = False,
    generator_match: bool = True,
    evaluator_match: bool = True,
    context_token_counting_match: bool = True,
    retrieval_time_definition_match: bool = True,
    generation_time_definition_match: bool = True,
    supporting_fact_metric_match: bool = True,
) -> ProtocolEquivalenceAudit:
    strict = bool(exact_baseline_query_ids_available)
    return ProtocolEquivalenceAudit(
        dataset=dataset,
        prompt_hash_match=prompt_hash == EXPECTED_COMMON_QA_HASH,
        generator_match=bool(generator_match),
        evaluator_match=bool(evaluator_match),
        dataset_split_match=strict,
        query_count_match=strict,
        query_id_order_match=strict,
        context_token_counting_match=bool(context_token_counting_match),
        retrieval_time_definition_match=bool(retrieval_time_definition_match),
        generation_time_definition_match=bool(generation_time_definition_match),
        supporting_fact_metric_match=bool(supporting_fact_metric_match),
        strict_paired_baseline_comparison_possible=strict,
        aggregate_baseline_comparison_only=not strict,
        reason=(
            "baseline table is aggregate-only"
            if not strict
            else "exact baseline query IDs/order are available"
        ),
    )


def protocol_is_comparable_for_aggregate(audit: ProtocolEquivalenceAudit | dict[str, Any]) -> bool:
    row = audit.to_json() if isinstance(audit, ProtocolEquivalenceAudit) else audit
    return bool(
        row.get("prompt_hash_match")
        and row.get("generator_match")
        and row.get("evaluator_match")
        and row.get("context_token_counting_match")
        and row.get("supporting_fact_metric_match")
        and row.get("aggregate_baseline_comparison_only")
    )

