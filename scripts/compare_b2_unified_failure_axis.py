#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pamae_rag.diagnostics.unified_failure_aggregation import (
    baseline_comparison,
    final_decision,
    load_baseline_reference,
    mean,
    reject_dataset_specific_recommendation,
    shared_failure_axis_analysis,
    aggregate_dataset_failure_axes,
)
from pamae_rag.diagnostics.unified_failure_axis import (
    EXPECTED_COMMON_QA_HASH,
    load_unified_failure_traces,
    read_jsonl_index,
    read_manifest,
    validate_prompt_hash,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _variant_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "EM": 0.0,
            "F1": 0.0,
            "avg_context_tokens": 0.0,
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
            "total_ms": 0.0,
        }
    return {
        "EM": mean(float(row.get("exact_match") or 0.0) for row in rows),
        "F1": mean(float(row.get("f1") or 0.0) for row in rows),
        "avg_context_tokens": mean(float(row.get("context_tokens") or 0.0) for row in rows),
        "retrieval_ms": mean(float(row.get("retrieval_ms") or 0.0) for row in rows),
        "generation_ms": mean(float(row.get("generation_ms") or 0.0) for row in rows),
        "total_ms": mean(float(row.get("retrieval_ms") or 0.0) + float(row.get("generation_ms") or 0.0) for row in rows),
    }


def _qa_rows(path: Path) -> list[dict[str, Any]]:
    indexed = read_jsonl_index(path)
    return list(indexed.values())


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _load_dataset(root: Path, dataset: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    manifest_path = root / dataset / "source_paths.json"
    if not manifest_path.exists():
        return (
            {"dataset": dataset, "available": False, "reason": f"missing manifest: {manifest_path}"},
            [],
            {},
        )
    paths = read_manifest(manifest_path)
    traces = load_unified_failure_traces(paths)
    _write_jsonl(root / dataset / "unified_failure_axis_trace.jsonl", traces)
    summary = aggregate_dataset_failure_axes(dataset, traces)
    current_rows = _qa_rows(paths.current_qa)
    b2_rows = _qa_rows(paths.b2_qa)
    oracle_rows = {
        "answer_containing_oracle": _variant_metrics(_qa_rows(paths.answer_containing_oracle_qa)) if paths.answer_containing_oracle_qa else {},
        "answer_copy_oracle": _variant_metrics(_qa_rows(paths.answer_copy_oracle_qa)) if paths.answer_copy_oracle_qa else {},
        "b2_candidate_pool_answer_oracle": _variant_metrics(_qa_rows(paths.b2_candidate_pool_answer_oracle_qa))
        if paths.b2_candidate_pool_answer_oracle_qa
        else {},
        "b2_rendered_answer_oracle": _variant_metrics(_qa_rows(paths.b2_rendered_answer_oracle_qa))
        if paths.b2_rendered_answer_oracle_qa
        else {},
    }
    prompt_valid = validate_prompt_hash(b2_rows)
    detail = {
        "dataset": dataset,
        "available": True,
        "prompt_valid": prompt_valid,
        "prompt_hash": EXPECTED_COMMON_QA_HASH,
        "current_renderer": _variant_metrics(current_rows),
        "B2_flat": _variant_metrics(b2_rows),
        "oracle_staircase": oracle_rows,
    }
    summary["method_metrics"] = detail
    _write_json(root / dataset / "unified_failure_axis_summary.json", summary)
    return detail, traces, summary


def build_report(
    *,
    root: Path,
    datasets: list[str],
    baseline_table: Path | None,
    out: Path,
) -> dict[str, Any]:
    baseline_rows = load_baseline_reference(baseline_table)
    dataset_details: list[dict[str, Any]] = []
    traces_by_dataset: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    for dataset in datasets:
        detail, traces, summary = _load_dataset(root, dataset)
        dataset_details.append(detail)
        if traces:
            traces_by_dataset[dataset] = traces
            summaries.append(summary)

    prompt_valid = all(detail.get("prompt_valid", False) for detail in dataset_details if detail.get("available"))
    oracle_valid = all(bool(summary.get("answer_containing_oracle_f1")) for summary in summaries)
    cross = shared_failure_axis_analysis(summaries)
    recommendation = str(cross.get("unified_improvement_target_recommendation"))
    reject_dataset_specific_recommendation(recommendation)
    decision = final_decision(cross, prompt_valid=prompt_valid, oracle_valid=oracle_valid, invariants_valid=True)

    baseline = [
        baseline_comparison(str(summary.get("dataset")), float(summary.get("b2_f1") or 0.0), baseline_rows) for summary in summaries
    ]

    branch = _read_git(["branch", "--show-current"])
    commit = _read_git(["rev-parse", "--short", "HEAD"])

    report = render_markdown_report(
        branch=branch,
        commit=commit,
        dataset_details=dataset_details,
        summaries=summaries,
        cross=cross,
        baseline=baseline,
        decision=decision,
        baseline_available=bool(baseline_rows),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")

    bundle = {
        "decision": decision,
        "recommendation": recommendation,
        "dataset_summaries": summaries,
        "cross_dataset": cross,
        "baseline_comparison": baseline,
        "report": str(out),
    }
    _write_json(root / "unified_failure_axis_comparison.json", bundle)
    return bundle


def _read_git(args: list[str]) -> str:
    import subprocess

    try:
        result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    except Exception:
        return "unknown"
    return result.stdout.strip()


def render_markdown_report(
    *,
    branch: str,
    commit: str,
    dataset_details: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    cross: dict[str, Any],
    baseline: list[dict[str, Any]],
    decision: str,
    baseline_available: bool,
) -> str:
    lines: list[str] = []
    lines.append("# B2 Unified Failure Axis Report")
    lines.append("")
    lines.append("## 1. Branch And Commit")
    lines.append("")
    lines.append(f"- Branch: `{branch}`")
    lines.append(f"- Commit: `{commit}`")
    lines.append("")
    lines.append("## 2. Current Method State Summary")
    lines.append("")
    lines.append("- Default renderer remains `current_renderer`.")
    lines.append("- Opt-in B2 remains `tree_shell1_semantic_query_order`.")
    lines.append("- Diagnostic-only title, metadata, graph-grounded, and oracle variants are not adopted here.")
    lines.append("")
    lines.append("## 3. Goal And Non-Goals")
    lines.append("")
    lines.append("This diagnostic maps B2 failures onto one shared taxonomy across datasets. It does not introduce a retrieval method, renderer, formatter, prompt change, or dataset-specific improvement rule.")
    lines.append("")
    lines.append("## 4. Fixed B2/Prompt Invariants")
    lines.append("")
    prompt_rows = [
        [
            detail.get("dataset"),
            detail.get("available"),
            detail.get("prompt_valid"),
            detail.get("prompt_hash"),
        ]
        for detail in dataset_details
    ]
    lines.append(_markdown_table(["dataset", "available", "common_qa valid", "expected hash"], prompt_rows))
    lines.append("")
    lines.append("## 5. Unified Failure-Axis Taxonomy")
    lines.append("")
    lines.append("- Axis A: candidate coverage from corpus mapping through B2 rendering.")
    lines.append("- Axis B: Phase 1/Phase 2/support-tree preservation.")
    lines.append("- Axis C: rendering, rank, and budget behavior.")
    lines.append("- Axis D: context-use and answer selection failure.")
    lines.append("- Axis E: title/subject dependency.")
    lines.append("- Axis F: answer-containing and answer-copy oracle ceiling.")
    lines.append("")

    for dataset in ("hotpotqa", "2wikimultihopqa"):
        summary = next((item for item in summaries if item.get("dataset") == dataset), None)
        if summary is None:
            continue
        lines.append(f"## {dataset} Failure-Axis Table")
        lines.append("")
        rows = [
            ["num_queries", summary.get("num_queries")],
            ["B2 F1", _fmt(summary.get("b2_f1"))],
            ["B2 answer_in_context", _fmt(summary.get("b2_answer_in_context_rate"))],
            ["B2 rendered answer rate", _fmt(summary.get("b2_rendered_recall"))],
            ["primary_candidate_coverage", _fmt(summary.get("primary_candidate_coverage_rate"))],
            ["primary_phase_preservation", _fmt(summary.get("primary_phase_preservation_rate"))],
            ["primary_rendering_order", _fmt(summary.get("primary_rendering_order_rate"))],
            ["primary_context_use", _fmt(summary.get("primary_context_use_rate"))],
            ["primary_title_subject_dependency", _fmt(summary.get("primary_title_subject_dependency_rate"))],
            ["primary_generator_or_evaluator", _fmt(summary.get("primary_generator_or_evaluator_rate"))],
            ["answer_not_in_context", _fmt(summary.get("answer_not_in_context_rate"))],
            ["answer_in_pool_not_rendered", _fmt(summary.get("answer_in_pool_not_rendered_rate"))],
            ["wrong_entity_in_context", _fmt(summary.get("answer_rendered_but_wrong_entity_rate"))],
            ["insufficient_in_context", _fmt(summary.get("answer_rendered_but_insufficient_rate"))],
        ]
        lines.append(_markdown_table(["metric", "value"], rows))
        lines.append("")

    lines.append("## 8. Cross-Dataset Shared Vs Dataset-Specific Axes")
    lines.append("")
    lines.append(f"- Shared axes: `{', '.join(cross.get('shared_failure_axes') or []) or 'none'}`")
    lines.append(f"- Dataset-specific axes: `{', '.join(cross.get('dataset_specific_failure_axes') or []) or 'none'}`")
    lines.append(f"- Unified next-direction recommendation: `{cross.get('unified_improvement_target_recommendation')}`")
    lines.append("")
    lines.append("Dataset-specific diagnosis is allowed, but the recommended next experiment must use a single dataset-agnostic trigger or mechanism.")
    lines.append("")
    lines.append("## 9. Oracle Staircase Summary")
    lines.append("")
    oracle_rows: list[list[Any]] = []
    for detail in dataset_details:
        if not detail.get("available"):
            continue
        staircase = detail.get("oracle_staircase") or {}
        oracle_rows.append(
            [
                detail.get("dataset"),
                _fmt((detail.get("B2_flat") or {}).get("F1")),
                _fmt((staircase.get("answer_containing_oracle") or {}).get("F1")),
                _fmt((staircase.get("b2_candidate_pool_answer_oracle") or {}).get("F1")),
                _fmt((staircase.get("b2_rendered_answer_oracle") or {}).get("F1")),
                _fmt((staircase.get("answer_copy_oracle") or {}).get("F1")),
            ]
        )
    lines.append(
        _markdown_table(
            ["dataset", "B2 F1", "answer oracle F1", "pool oracle F1", "rendered oracle F1", "copy oracle F1"],
            oracle_rows,
        )
    )
    lines.append("")
    lines.append("## 10. Aggregate Baseline Comparison")
    lines.append("")
    if not baseline_available:
        lines.append("Baseline CSV was not available on this branch, so no aggregate baseline superiority/inferiority claim is made.")
    else:
        rows = [
            [
                item.get("dataset"),
                item.get("comparison_type"),
                _fmt(item.get("b2_f1")),
                _fmt(item.get("ace_rag_f1")),
                item.get("best_baseline_method"),
                _fmt(item.get("best_baseline_f1")),
                _fmt(item.get("b2_gap_to_ace")),
                _fmt(item.get("b2_gap_to_best_baseline")),
            ]
            for item in baseline
        ]
        lines.append(
            _markdown_table(
                ["dataset", "type", "B2 F1", "ACE F1", "best baseline", "best F1", "B2-ACE", "B2-best"],
                rows,
            )
        )
        lines.append("")
        lines.append("Comparison type is aggregate reference only unless exact query IDs and order are separately verified.")
    lines.append("")
    lines.append("## 11. Unified Next-Direction Recommendation")
    lines.append("")
    recommendation = str(cross.get("unified_improvement_target_recommendation"))
    if recommendation == "UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC":
        lines.append("The next diagnostic should target candidate coverage with one dataset-agnostic graph condition for missed answer carriers.")
    elif recommendation == "UNIFIED_RENDERING_ORDER_DIAGNOSTIC":
        lines.append("The next diagnostic should target rendering/order within the fixed graph-defined pool, without reusing C1/C2 unless new evidence justifies it.")
    elif recommendation == "UNIFIED_CONTEXT_DISAMBIGUATION_DIAGNOSTIC":
        lines.append("The next diagnostic should target context-use disambiguation for answer-present but wrong-entity or ambiguous-context failures.")
    elif recommendation == "UNIFIED_SUBJECT_RECONSTRUCTION_DIAGNOSTIC":
        lines.append("The next diagnostic should target subject reconstruction without treating Wikipedia titles as a general GraphRAG signal.")
    elif recommendation == "UNIFIED_GENERATOR_EVALUATOR_DIAGNOSTIC":
        lines.append("The next diagnostic should target generator/evaluator behavior before more retrieval changes.")
    else:
        lines.append("No safe unified direction is dominant yet.")
    lines.append("")
    lines.append("## 12. Why Dataset-Specific Improvements Are Disallowed")
    lines.append("")
    lines.append("The datasets expose different failure mixtures, but adding dataset-specific rules would turn a diagnostic distinction into benchmark-specific method logic. Future changes must use one shared mechanism and can only vary through query-local evidence already produced by the same pipeline.")
    lines.append("")
    lines.append("## 13. Local-Minimum Guard")
    lines.append("")
    guard_rows = [
        ["Did we change retrieval?", "No"],
        ["Did we change B2?", "No"],
        ["Did we change prompt?", "No"],
        ["Did we add a new renderer?", "No"],
        ["Did we use answer/gold outside diagnostics?", "No"],
        ["Did we allow dataset-specific diagnosis but reject dataset-specific improvements?", "Yes"],
        ["Did we identify a unified improvement target?", "Yes" if decision == "UNIFIED_FAILURE_AXIS_DIAGNOSED" else "No"],
        ["Did we avoid claiming strict baseline superiority without paired protocol equivalence?", "Yes"],
    ]
    lines.append(_markdown_table(["question", "answer"], guard_rows))
    lines.append("")
    lines.append(f"Final decision: `{decision}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/b2_unified_failure_axis")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--baseline-table", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    build_report(
        root=Path(args.root),
        datasets=args.datasets,
        baseline_table=Path(args.baseline_table) if args.baseline_table else None,
        out=Path(args.out),
    )


if __name__ == "__main__":
    main()
