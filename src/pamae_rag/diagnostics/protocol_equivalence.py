from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pamae_rag.diagnostics.baseline_reference import BaselineReference
from pamae_rag.diagnostics.common_prompt import COMMON_QA_PROMPT_HASH, COMMON_QA_PROMPT_NAME


EXPECTED_B2_MAINLINE_FILES = (
    "src/pamae_rag/semantic/b2_feature_flag.py",
    "src/pamae_rag/rendering/semantic_carrier_renderers.py",
    "configs/content_graph/hotpotqa_content_graph_b2_semantic_carrier.yaml",
    "configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml",
)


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
    aggregate_baseline_values_available: bool
    b2_feature_flag_available_on_mainline: bool
    current_renderer_reproduction_available: bool
    reason: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def protocol_equivalent(self) -> bool:
        return all(
            (
                self.prompt_hash_match,
                self.generator_match,
                self.evaluator_match,
                self.dataset_split_match,
                self.query_count_match,
                self.query_id_order_match,
                self.context_token_counting_match,
                self.retrieval_time_definition_match,
                self.generation_time_definition_match,
                self.supporting_fact_metric_match,
                self.b2_feature_flag_available_on_mainline,
            )
        )


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_prompt_hash(metrics: dict[str, Any]) -> str | None:
    value = metrics.get("qa_prompt_hash")
    if value is not None:
        return str(value)
    diagnostics = metrics.get("diagnostics")
    if isinstance(diagnostics, dict) and diagnostics.get("qa_prompt_hash") is not None:
        return str(diagnostics["qa_prompt_hash"])
    return None


def b2_mainline_available(repo_root: str | Path = ".") -> bool:
    root = Path(repo_root)
    return all((root / path).exists() for path in EXPECTED_B2_MAINLINE_FILES)


def audit_protocol_equivalence(
    *,
    dataset: str,
    baseline: BaselineReference,
    repo_root: str | Path = ".",
    current_metrics_path: str | Path | None = None,
    b2_metrics_path: str | Path | None = None,
    expected_query_count: int | None = None,
) -> ProtocolEquivalenceAudit:
    current_metrics = _load_json(Path(current_metrics_path)) if current_metrics_path else {}
    b2_metrics = _load_json(Path(b2_metrics_path)) if b2_metrics_path else {}
    metrics = b2_metrics or current_metrics
    prompt_hash = _metric_prompt_hash(metrics)
    num_queries = metrics.get("num_queries")
    b2_available = b2_mainline_available(repo_root)
    baseline_values_available = baseline.aggregate_baseline_comparison_possible
    reasons: list[str] = []
    if not b2_available:
        reasons.append("B2 feature-flag implementation is not present on the checked mainline branch")
    if not baseline_values_available:
        reasons.append("Common Prompt Native numeric baseline values are unavailable")
    if prompt_hash is None:
        reasons.append("no run metrics with common_qa prompt hash were provided")
    if expected_query_count is not None and num_queries != expected_query_count:
        reasons.append(f"query count mismatch: observed {num_queries}, expected {expected_query_count}")
    if not reasons:
        reasons.append("baseline table is aggregate-only; exact query IDs are unavailable")

    prompt_hash_match = prompt_hash == COMMON_QA_PROMPT_HASH
    query_count_match = bool(expected_query_count is None or num_queries == expected_query_count)
    exact_ids_available = False

    # Without baseline query IDs, the best available comparison is aggregate-only.
    return ProtocolEquivalenceAudit(
        dataset=dataset,
        prompt_hash_match=prompt_hash_match,
        generator_match=bool(metrics.get("generator_id") or metrics.get("qa_prompt_name") == COMMON_QA_PROMPT_NAME),
        evaluator_match=bool(metrics.get("metric_id") or "qa_f1" in metrics or "F1" in metrics),
        dataset_split_match=bool(metrics and dataset in str(current_metrics_path or b2_metrics_path or dataset)),
        query_count_match=query_count_match,
        query_id_order_match=exact_ids_available,
        context_token_counting_match=bool("avg_context_tokens" in metrics),
        retrieval_time_definition_match=bool("retrieval_ms" in metrics),
        generation_time_definition_match=bool("generation_ms" in metrics),
        supporting_fact_metric_match=bool(
            "SF-F1" in metrics or "rendered_recall" in metrics or "context_f1" in metrics
        ),
        strict_paired_baseline_comparison_possible=False,
        aggregate_baseline_comparison_only=True,
        aggregate_baseline_values_available=baseline_values_available,
        b2_feature_flag_available_on_mainline=b2_available,
        current_renderer_reproduction_available=bool(current_metrics),
        reason="; ".join(reasons),
    )


__all__ = [
    "EXPECTED_B2_MAINLINE_FILES",
    "ProtocolEquivalenceAudit",
    "audit_protocol_equivalence",
    "b2_mainline_available",
]
