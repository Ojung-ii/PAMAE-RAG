from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pamae_rag.diagnostics.unified_failure_axis import PRIMARY_LABELS


PRIMARY_TO_RATE_KEY = {
    "PRIMARY_CANDIDATE_COVERAGE": "primary_candidate_coverage_rate",
    "PRIMARY_PHASE_PRESERVATION": "primary_phase_preservation_rate",
    "PRIMARY_RENDERING_ORDER": "primary_rendering_order_rate",
    "PRIMARY_CONTEXT_USE": "primary_context_use_rate",
    "PRIMARY_TITLE_SUBJECT_DEPENDENCY": "primary_title_subject_dependency_rate",
    "PRIMARY_GENERATOR_OR_EVALUATOR": "primary_generator_or_evaluator_rate",
}

UNIFIED_RECOMMENDATIONS = (
    "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC",
    "UNIFIED_RENDERING_ORDER_DIAGNOSTIC",
    "UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC",
    "UNIFIED_SUBJECT_RECONSTRUCTION_DIAGNOSTIC",
    "UNIFIED_GENERATOR_EVALUATOR_DIAGNOSTIC",
    "NO_SAFE_UNIFIED_DIRECTION_YET",
)

FORBIDDEN_RECOMMENDATION_FRAGMENTS = (
    "if dataset ==",
    "for hotpot only",
    "for 2wiki only",
    "dataset-specific rule",
)

REQUIRED_BASELINE_COLUMNS = (
    "dataset",
    "method",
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
)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def rate(rows: list[Mapping[str, Any]], predicate_key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1 for row in rows if row.get(predicate_key)) / len(rows))


def count_axis(rows: list[Mapping[str, Any]], axis_label: str) -> int:
    return sum(1 for row in rows if axis_label in row.get("axis_labels", []))


def load_baseline_reference(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Baseline reference table has no header")
        missing = [column for column in REQUIRED_BASELINE_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Baseline reference table missing columns: {missing}")
        rows: list[dict[str, Any]] = []
        for row in reader:
            parsed: dict[str, Any] = {"dataset": row["dataset"], "method": row["method"]}
            for column in REQUIRED_BASELINE_COLUMNS:
                if column in ("dataset", "method"):
                    continue
                parsed[column] = float(row[column])
            rows.append(parsed)
    return rows


def baseline_comparison(dataset: str, b2_f1: float, baseline_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    dataset_rows = [row for row in baseline_rows if row.get("dataset") == dataset]
    if not dataset_rows:
        return {
            "dataset": dataset,
            "comparison_type": "aggregate_reference_unavailable",
            "b2_f1": b2_f1,
            "ace_rag_f1": None,
            "best_baseline_method": None,
            "best_baseline_f1": None,
            "b2_gap_to_ace": None,
            "b2_gap_to_best_baseline": None,
        }
    ace = next((row for row in dataset_rows if row.get("method") == "ACE-RAG"), None)
    best = max(dataset_rows, key=lambda row: float(row.get("F1") or 0.0))
    ace_f1 = float(ace.get("F1")) if ace else None
    best_f1 = float(best.get("F1") or 0.0)
    return {
        "dataset": dataset,
        "comparison_type": "aggregate_reference",
        "b2_f1": b2_f1,
        "ace_rag_f1": ace_f1,
        "best_baseline_method": best.get("method"),
        "best_baseline_f1": best_f1,
        "b2_gap_to_ace": None if ace_f1 is None else b2_f1 - ace_f1,
        "b2_gap_to_best_baseline": b2_f1 - best_f1,
    }


def reject_dataset_specific_recommendation(text: str) -> None:
    lowered = text.lower()
    for fragment in FORBIDDEN_RECOMMENDATION_FRAGMENTS:
        if fragment in lowered:
            raise ValueError(f"Dataset-specific improvement recommendation rejected: {fragment}")


def aggregate_dataset_failure_axes(dataset: str, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    primary_counts = Counter(str(row.get("primary_bottleneck")) for row in rows)
    axis_counts = Counter(label for row in rows for label in row.get("axis_labels", []))
    num_queries = len(rows)
    summary: dict[str, Any] = {
        "dataset": dataset,
        "num_queries": num_queries,
        "b2_f1": mean(float(row.get("b2_f1") or 0.0) for row in rows),
        "b2_answer_in_context_rate": rate(rows, "answer_in_context"),
        "b2_rendered_recall": rate(rows, "answer_rendered_by_B2"),
        "primary_candidate_coverage_rate": primary_counts["PRIMARY_CANDIDATE_COVERAGE"] / num_queries if num_queries else 0.0,
        "primary_phase_preservation_rate": primary_counts["PRIMARY_PHASE_PRESERVATION"] / num_queries if num_queries else 0.0,
        "primary_rendering_order_rate": primary_counts["PRIMARY_RENDERING_ORDER"] / num_queries if num_queries else 0.0,
        "primary_context_use_rate": primary_counts["PRIMARY_CONTEXT_USE"] / num_queries if num_queries else 0.0,
        "primary_title_subject_dependency_rate": primary_counts["PRIMARY_TITLE_SUBJECT_DEPENDENCY"] / num_queries if num_queries else 0.0,
        "primary_generator_or_evaluator_rate": primary_counts["PRIMARY_GENERATOR_OR_EVALUATOR"] / num_queries if num_queries else 0.0,
        "answer_not_in_context_rate": axis_counts["D0_ANSWER_NOT_IN_CONTEXT"] / num_queries if num_queries else 0.0,
        "answer_in_pool_not_rendered_rate": axis_counts["A4_ANSWER_IN_POOL_NOT_RENDERED"] / num_queries if num_queries else 0.0,
        "answer_rendered_but_wrong_entity_rate": axis_counts["D2_ANSWER_IN_CONTEXT_WRONG_ENTITY"] / num_queries if num_queries else 0.0,
        "answer_rendered_but_insufficient_rate": axis_counts["D3_ANSWER_IN_CONTEXT_INSUFFICIENT"] / num_queries if num_queries else 0.0,
        "multiple_plausible_answers_rate": axis_counts["D4_MULTIPLE_PLAUSIBLE_ANSWERS"] / num_queries if num_queries else 0.0,
        "answer_containing_oracle_f1": mean(
            float(row.get("answer_containing_oracle_f1") or 0.0) for row in rows if row.get("answer_containing_oracle_f1") is not None
        ),
        "answer_copy_oracle_f1": mean(
            float(row.get("answer_copy_oracle_f1") or 0.0) for row in rows if row.get("answer_copy_oracle_f1") is not None
        ),
        "primary_counts": dict(primary_counts),
        "axis_counts": dict(axis_counts),
    }
    for label in PRIMARY_LABELS:
        summary.setdefault("primary_counts", {}).setdefault(label, 0)
    return summary


def shared_failure_axis_analysis(dataset_summaries: list[Mapping[str, Any]], *, high_rate: float = 0.10) -> dict[str, Any]:
    if not dataset_summaries:
        return {
            "shared_failure_axes": [],
            "dataset_specific_failure_axes": [],
            "unified_improvement_target_recommendation": "NO_SAFE_UNIFIED_DIRECTION_YET",
        }
    candidate_axes = {
        "candidate_coverage": "primary_candidate_coverage_rate",
        "phase_preservation": "primary_phase_preservation_rate",
        "rendering_order": "primary_rendering_order_rate",
        "context_use": "primary_context_use_rate",
        "title_subject_dependency": "primary_title_subject_dependency_rate",
        "generator_or_evaluator": "primary_generator_or_evaluator_rate",
    }
    shared: list[str] = []
    dataset_specific: list[str] = []
    for label, key in candidate_axes.items():
        rates = [float(summary.get(key) or 0.0) for summary in dataset_summaries]
        if all(value >= high_rate for value in rates):
            shared.append(label)
        elif any(value >= high_rate for value in rates):
            dataset_specific.append(label)

    avg_rates = {label: mean(float(summary.get(key) or 0.0) for summary in dataset_summaries) for label, key in candidate_axes.items()}
    recommendation = "NO_SAFE_UNIFIED_DIRECTION_YET"
    answer_not_context = [float(summary.get("answer_not_in_context_rate") or 0.0) for summary in dataset_summaries]
    candidate_not_pool = [float(summary.get("primary_candidate_coverage_rate") or 0.0) for summary in dataset_summaries]
    pool_not_rendered = [float(summary.get("answer_in_pool_not_rendered_rate") or 0.0) for summary in dataset_summaries]
    wrong_entity = [float(summary.get("answer_rendered_but_wrong_entity_rate") or 0.0) for summary in dataset_summaries]

    if all(value >= high_rate for value in answer_not_context) or all(value >= high_rate for value in candidate_not_pool):
        recommendation = "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC"
    elif all(value >= high_rate for value in pool_not_rendered):
        recommendation = "UNIFIED_RENDERING_ORDER_DIAGNOSTIC"
    elif all(value >= high_rate for value in wrong_entity):
        recommendation = "UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC"
    elif shared:
        best_axis = max(shared, key=lambda label: avg_rates[label])
        recommendation = {
            "candidate_coverage": "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC",
            "phase_preservation": "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC",
            "rendering_order": "UNIFIED_RENDERING_ORDER_DIAGNOSTIC",
            "context_use": "UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC",
            "title_subject_dependency": "UNIFIED_SUBJECT_RECONSTRUCTION_DIAGNOSTIC",
            "generator_or_evaluator": "UNIFIED_GENERATOR_EVALUATOR_DIAGNOSTIC",
        }[best_axis]

    reject_dataset_specific_recommendation(recommendation)
    return {
        "shared_failure_axes": shared,
        "dataset_specific_failure_axes": dataset_specific,
        "unified_improvement_target_recommendation": recommendation,
        "average_primary_rates": avg_rates,
    }


def final_decision(cross_dataset: Mapping[str, Any], *, prompt_valid: bool = True, oracle_valid: bool = True, invariants_valid: bool = True) -> str:
    if not invariants_valid:
        return "STOP"
    if not prompt_valid:
        return "PROTOCOL_MISMATCH_STOP"
    if not oracle_valid:
        return "INSUFFICIENT_ORACLE_DATA"
    recommendation = cross_dataset.get("unified_improvement_target_recommendation")
    if recommendation and recommendation != "NO_SAFE_UNIFIED_DIRECTION_YET":
        return "UNIFIED_FAILURE_AXIS_DIAGNOSED"
    return "NO_SAFE_UNIFIED_DIRECTION_YET"
