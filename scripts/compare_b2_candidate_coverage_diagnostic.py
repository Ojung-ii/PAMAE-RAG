#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.diagnostics.b2_candidate_coverage import (
    B2_RENDERER,
    CURRENT_RENDERER,
    EXPECTED_COMMON_QA_HASH,
    MISSED_CARRIER_CATEGORIES,
    analyze_dataset,
    baseline_comparison,
    baseline_parser_status,
    git_value,
    load_baseline_reference,
    read_jsonl,
    reject_dataset_specific_recommendation,
    shared_coverage_signal,
)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _qa_rows(source_root: Path, dataset: str, renderer: str, max_queries: int | None) -> list[dict[str, Any]]:
    return read_jsonl(source_root / dataset / f"entity_chunk_reference_{renderer}" / "qa.jsonl", limit=max_queries)


def _variant_metrics(source_root: Path, dataset: str, renderer: str, max_queries: int | None) -> dict[str, Any]:
    rows = _qa_rows(source_root, dataset, renderer, max_queries)
    if not rows:
        return {"dataset": dataset, "renderer": renderer, "missing": True}
    diagnostics = [row.get("diagnostics", {}) for row in rows if isinstance(row.get("diagnostics"), dict)]
    return {
        "dataset": dataset,
        "renderer": renderer,
        "missing": False,
        "num_queries": len(rows),
        "EM": _mean([float(row.get("exact_match", 0.0) or 0.0) for row in rows]),
        "F1": _mean([float(row.get("f1", 0.0) or 0.0) for row in rows]),
        "answer_in_context": _mean([1.0 if row.get("answer_coverage") else 0.0 for row in rows]),
        "rendered_recall": _mean([float(row.get("context_recall", 0.0) or 0.0) for row in rows]),
        "context_f1": _mean([float(row.get("context_f1", 0.0) or 0.0) for row in rows]),
        "avg_context_tokens": _mean([float(row.get("context_tokens", 0.0) or 0.0) for row in rows]),
        "retrieval_ms": _mean([float(row.get("retrieval_ms", 0.0) or 0.0) for row in rows]),
        "generation_ms": _mean([float(row.get("generation_ms", 0.0) or 0.0) for row in rows]),
        "qa_prompt_name": diagnostics[0].get("qa_prompt_name") if diagnostics else None,
        "qa_prompt_hash": diagnostics[0].get("qa_prompt_hash") if diagnostics else None,
        "qa_prompt_text_exact_match": bool(diagnostics[0].get("qa_prompt_text_exact_match")) if diagnostics else False,
        "score_mixing_detected": any(bool(diag.get("score_mixing_detected", False)) for diag in diagnostics),
        "oracle_leakage_count": sum(int(diag.get("oracle_leakage_count", 0) or 0) for diag in diagnostics),
    }


def _prompt_protocol_ok(metrics: Sequence[dict[str, Any]]) -> bool:
    real = [metric for metric in metrics if not metric.get("missing")]
    return bool(
        real
        and all(metric.get("qa_prompt_name") == "common_qa" for metric in real)
        and all(metric.get("qa_prompt_hash") == EXPECTED_COMMON_QA_HASH for metric in real)
        and all(bool(metric.get("qa_prompt_text_exact_match")) for metric in real)
    )


def _category_table(summary: dict[str, Any]) -> list[str]:
    dist = summary.get("missed_carrier_category_distribution", {})
    lines = ["| category | queries |", "| --- | ---: |"]
    for category in MISSED_CARRIER_CATEGORIES:
        lines.append(f"| `{category}` | {int(dist.get(category, 0))} |")
    return lines


def _coverage_table(summaries: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | B2 F1 | answer_in_context | rendered_recall | Tq | S1 | Tq union S1 | rendered | shell2 | shell3+ | same-source Tq | semantic-near query | semantic-near Tq |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    _fmt(float(row.get("b2_f1", 0.0))),
                    _fmt(float(row.get("b2_answer_in_context_rate", 0.0))),
                    _fmt(float(row.get("b2_rendered_recall", 0.0))),
                    _fmt(float(row.get("answer_on_Tq_rate", 0.0))),
                    _fmt(float(row.get("answer_in_S1_rate", 0.0))),
                    _fmt(float(row.get("answer_in_Tq_union_S1_rate", 0.0))),
                    _fmt(float(row.get("answer_rendered_by_B2_rate", 0.0))),
                    _fmt(float(row.get("answer_in_shell2_rate", 0.0))),
                    _fmt(float(row.get("answer_in_shell3_or_far_rate", 0.0))),
                    _fmt(float(row.get("answer_same_source_as_Tq_rate", 0.0))),
                    _fmt(float(row.get("answer_semantic_near_query_rate", 0.0))),
                    _fmt(float(row.get("answer_semantic_near_Tq_rate", 0.0))),
                ]
            )
            + " |"
        )
    return lines


def _variant_table(metrics: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | renderer | EM | F1 | answer_in_context | rendered_recall | context_f1 | tokens | retrieval_ms | generation_ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        if row.get("missing"):
            lines.append(f"| {row['dataset']} | `{row['renderer']}` | missing | missing | missing | missing | missing | missing | missing | missing |")
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    f"`{row['renderer']}`",
                    _fmt(row["EM"]),
                    _fmt(row["F1"]),
                    _fmt(row["answer_in_context"]),
                    _fmt(row["rendered_recall"]),
                    _fmt(row["context_f1"]),
                    _fmt(row["avg_context_tokens"]),
                    _fmt(row["retrieval_ms"]),
                    _fmt(row["generation_ms"]),
                ]
            )
            + " |"
        )
    return lines


def _baseline_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | comparison | B2 F1 | ACE-RAG F1 | best baseline | best F1 | B2 minus ACE | B2 minus best |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    str(row.get("comparison_type", "aggregate_reference")),
                    _fmt(row.get("b2_f1")),
                    _fmt(row.get("ace_rag_f1")),
                    str(row.get("best_baseline_method", "n/a")),
                    _fmt(row.get("best_baseline_f1")),
                    _fmt(row.get("b2_gap_to_ace")),
                    _fmt(row.get("b2_gap_to_best_baseline")),
                ]
            )
            + " |"
        )
    return lines


def _decision(
    *,
    prompt_ok: bool,
    summaries: Sequence[dict[str, Any]],
    shared: dict[str, Any],
) -> str:
    if not prompt_ok:
        return "PROTOCOL_MISMATCH_STOP"
    if not summaries or any(int(summary.get("num_queries", 0) or 0) <= 0 for summary in summaries):
        return "INSUFFICIENT_ORACLE_DATA"
    if shared.get("shared_coverage_signal") == "NO_SHARED_SIGNAL":
        return "NO_SAFE_UNIFIED_COVERAGE_SIGNAL"
    return "CANDIDATE_COVERAGE_DIAGNOSED"


def build_report(payload: dict[str, Any]) -> str:
    shared = payload["shared"]
    recommendation = str(shared["next_recommendation"])
    reject_dataset_specific_recommendation(recommendation)
    lines: list[str] = [
        "# B2 Candidate Coverage Diagnostic Report",
        "",
        "## Branch And Commit",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        "",
        "## Current Method State",
        "",
        "- Default renderer remains `current_renderer`.",
        "- B2 remains opt-in as `tree_shell1_semantic_query_order`.",
        "- This diagnostic did not change retrieval, B2 ordering, context budget, prompt, generator, or evaluator.",
        "",
        "## Goal And Non-Goals",
        "",
        "Goal: locate B2-missed answer carriers relative to `T_q`, `S1`, diagnostic graph shells, same-source neighborhoods, and semantic proximity.",
        "",
        "Non-goals: no candidate expansion, no S2 rendering, no same-source method, no semantic-near method, no score mixing, and no dataset-specific rule.",
        "",
        "## Fixed B2/Prompt Invariants",
        "",
        f"- common_qa prompt hash: `{EXPECTED_COMMON_QA_HASH}`",
        f"- Prompt protocol valid: `{_fmt(payload['prompt_ok'])}`",
        "- B2 candidate pool remains `T_q union S1`.",
        "- Diagnostic `S2`/`S3`, same-source, and semantic-near signals are report-only.",
        "",
        "## Missed Carrier Location Taxonomy",
        "",
        "The primary missed-carrier categories are `C0` through `C11`: corpus mapping miss, active universe miss, projection miss, support-structure miss, selected-basin miss, shell2 carrier, shell3/far carrier, same-source carrier, semantic-near graph-far carrier, in-pool-not-rendered, rendered-not-used, and no clear pattern.",
        "",
        "## Current vs B2 Metrics",
        "",
        *_variant_table(payload["variant_metrics"]),
        "",
        "## Hotpot Missed Carrier Distribution",
        "",
        *_category_table(payload["summary_by_dataset"].get("hotpotqa", {})),
        "",
        "## 2Wiki Missed Carrier Distribution",
        "",
        *_category_table(payload["summary_by_dataset"].get("2wikimultihopqa", {})),
        "",
        "## Graph Shell Diagnostics",
        "",
        *_coverage_table(payload["summaries"]),
        "",
        "## Same-Source Diagnostics",
        "",
        "- `answer_same_source_as_Tq_rate` and `answer_same_source_as_B2_rate` measure whether missed carriers share source/document identity with the strict support tree or rendered B2 context.",
        "- If source metadata is title-like, the trace marks it as diagnostic provenance only; no title text is used as a method here.",
        "",
        "## Semantic-Near Graph-Far Diagnostics",
        "",
        "- Semantic proximity uses the existing validated `nvidia/NV-Embed-v2` 4096D compatible cache when available.",
        "- Percentiles are diagnostic only and never select or render candidates.",
        "",
        "## Terminal-Set Diagnostic",
        "",
        "- D1/D2/D3 terminal-set variants were not run in this round because recomputing alternative terminals would be invasive and could blur the diagnostics-only boundary.",
        "- D0 current terminals are represented by the existing `T_q` and `S1` traces.",
        "",
        "## Cross-Dataset Shared vs Dataset-Specific Signals",
        "",
        f"- Shared coverage signal: `{shared['shared_coverage_signal']}`",
        f"- Signal means: `{json.dumps(shared.get('signal_means', {}), sort_keys=True)}`",
        f"- Dataset-specific top signals: `{json.dumps(shared.get('dataset_specific_signals', []), sort_keys=True)}`",
        f"- Safe unified candidate-extension hypothesis: {shared['safe_unified_candidate_extension_hypothesis']}",
        "",
        "## Aggregate Baseline Comparison",
        "",
        "This is an aggregate reference comparison only. Exact paired query IDs for BM25/Dense/RAPTOR/HippoRAG2/LightRAG/ACE-RAG are not verified here.",
        "",
        *_baseline_table(payload["baseline_comparisons"]),
        "",
        "## Unified Next-Direction Recommendation",
        "",
        f"- Recommendation label: `{recommendation}`",
        "- This is a future diagnostic target, not method adoption.",
        "",
        "## Why No Candidate Expansion Was Adopted",
        "",
        "The round intentionally measures where missed carriers sit. It does not render `S2`, add same-source chunks, use semantic-near chunks, or tune a threshold/top-k cap. Any future change must first be tested as a separate dataset-agnostic hypothesis.",
        "",
        "## Final Decision",
        "",
        f"`{payload['decision']}`",
        "",
        "## Local-Minimum Guard",
        "",
        "- Did we change retrieval? No.",
        "- Did we change B2? No.",
        "- Did we change prompt? No.",
        "- Did we add candidates to the method? No.",
        "- Did we render S2? No.",
        "- Did we use answer/gold outside diagnostics? No.",
        "- Did we allow dataset-specific diagnosis but reject dataset-specific improvements? Yes.",
        f"- Did we identify a unified coverage signal? {'Yes' if shared['shared_coverage_signal'] != 'NO_SHARED_SIGNAL' else 'No'}.",
        "- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.",
        "",
    ]
    return "\n".join(lines)


def compare(
    *,
    root: Path,
    source_root: Path,
    datasets: Sequence[str],
    baseline_table: Path,
    out: Path,
    max_queries: int | None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    baseline_rows = load_baseline_reference(baseline_table)
    baseline_status = baseline_parser_status(baseline_table)
    summaries: list[dict[str, Any]] = []
    variant_metrics: list[dict[str, Any]] = []
    for dataset in datasets:
        summary_path = root / dataset / "b2_candidate_coverage_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            summary = analyze_dataset(
                dataset=dataset,
                source_root=source_root,
                out_root=root,
                max_queries=max_queries,
            )
        summaries.append(summary)
        variant_metrics.append(_variant_metrics(source_root, dataset, CURRENT_RENDERER, max_queries))
        variant_metrics.append(_variant_metrics(source_root, dataset, B2_RENDERER, max_queries))
    shared = shared_coverage_signal(summaries)
    prompt_ok = _prompt_protocol_ok(variant_metrics)
    baseline_comparisons = [baseline_comparison(summary["dataset"], summary, baseline_rows) for summary in summaries]
    decision = _decision(prompt_ok=prompt_ok, summaries=summaries, shared=shared)
    payload = {
        "branch": git_value(["branch", "--show-current"]),
        "commit": git_value(["rev-parse", "--short", "HEAD"]),
        "source_root": str(source_root),
        "root": str(root),
        "datasets": list(datasets),
        "summaries": summaries,
        "summary_by_dataset": {str(summary["dataset"]): summary for summary in summaries},
        "variant_metrics": variant_metrics,
        "baseline_status": baseline_status,
        "baseline_comparisons": baseline_comparisons,
        "shared": shared,
        "prompt_ok": prompt_ok,
        "decision": decision,
    }
    (root / "b2_candidate_coverage_diagnostic_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 candidate coverage diagnostics.")
    parser.add_argument("--root", type=Path, default=Path("outputs/b2_candidate_coverage_diagnostic"))
    parser.add_argument("--source-root", type=Path, default=Path("outputs/b2_oracle_gap_common_prompt"))
    parser.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--baseline-table", type=Path, default=Path("outputs/baseline_references/common_prompt_native_reference.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/b2_candidate_coverage_diagnostic/B2_CANDIDATE_COVERAGE_DIAGNOSTIC_REPORT.md"))
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args()
    payload = compare(
        root=args.root,
        source_root=args.source_root,
        datasets=args.datasets,
        baseline_table=args.baseline_table,
        out=args.out,
        max_queries=args.max_queries,
    )
    print(json.dumps({"decision": payload["decision"], "shared": payload["shared"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
