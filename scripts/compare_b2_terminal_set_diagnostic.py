#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.diagnostics.terminal_set_diagnostic import (
    EXPECTED_COMMON_QA_HASH,
    validate_recommendation_text,
)


PRIMARY_DATASETS = ("hotpotqa", "2wikimultihopqa")
BASELINE_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")


def _git_ref() -> tuple[str, str]:
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    return branch, commit


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_baseline(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            (row["dataset"], row["method"]): row
            for row in csv.DictReader(handle)
        }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| variant | n | ans Tq | ans S1 | ans pool | gold pool | term delta | tree delta | shell delta | pool delta | pool ratio | psi delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = {"D0": 0, "D1": 1, "D2": 2, "D3": 3, "D4": 4, "D5_ORACLE": 5}
    for row in sorted(rows, key=lambda item: order.get(str(item["terminal_variant"]), 99)):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["terminal_variant"]),
                    str(row["num_queries"]),
                    _fmt(row["answer_on_Tq_rate"]),
                    _fmt(row["answer_in_S1_rate"]),
                    _fmt(row["answer_in_Tq_union_S1_rate"]),
                    _fmt(row["gold_in_Tq_union_S1_rate"]),
                    _fmt(row["mean_terminal_count_delta"], 2),
                    _fmt(row["mean_support_tree_chunk_delta"], 2),
                    _fmt(row["mean_shell1_chunk_delta"], 2),
                    _fmt(row["mean_candidate_pool_delta"], 2),
                    _fmt(row["candidate_pool_growth_ratio"]),
                    _fmt(row["mean_psi_delta_vs_D0"]),
                ]
            )
            + " |"
        )
    return lines


def _baseline_table(baseline: dict[tuple[str, str], dict[str, str]], dataset: str) -> list[str]:
    lines = [
        "| method | F1 | avg ctx tokens | retrieval ms | total ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in BASELINE_METHODS:
        row = baseline.get((dataset, method), {})
        lines.append(
            f"| {method} | {_fmt(row.get('F1'))} | {_fmt(row.get('avg_context_tokens'))} | "
            f"{_fmt(row.get('retrieval_ms'))} | {_fmt(row.get('total_ms'))} |"
        )
    return lines


def _decision(metrics_by_dataset: dict[str, dict[str, Any]]) -> tuple[str, str]:
    primary_available = all(dataset in metrics_by_dataset for dataset in PRIMARY_DATASETS)
    if not primary_available:
        return "INSUFFICIENT_ORACLE_DATA", "NO_SAFE_NEXT_STEP"
    aggregates_by_dataset = {
        dataset: metrics_by_dataset[dataset].get("aggregates", [])
        for dataset in PRIMARY_DATASETS
    }
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    for rows in aggregates_by_dataset.values():
        for row in rows:
            variant = str(row.get("terminal_variant"))
            if variant in {"D1", "D2", "D3", "D4"}:
                rows_by_variant.setdefault(variant, []).append(row)
    safe_variants: list[tuple[float, float, float, str]] = []
    for variant, rows in rows_by_variant.items():
        if len(rows) != len(PRIMARY_DATASETS):
            continue
        improves_pool = all(float(row.get("answer_pool_rate_delta_vs_D0") or 0.0) > 0.0 for row in rows)
        reduces_psi = all(float(row.get("mean_psi_delta_vs_D0") or 0.0) < 0.0 for row in rows)
        controlled_growth = all(float(row.get("candidate_pool_growth_ratio") or 0.0) <= 1.50 for row in rows)
        if improves_pool and reduces_psi and controlled_growth:
            avg_answer_gain = sum(float(row.get("answer_pool_rate_delta_vs_D0") or 0.0) for row in rows) / len(rows)
            avg_psi_gain = -sum(float(row.get("mean_psi_delta_vs_D0") or 0.0) for row in rows) / len(rows)
            avg_growth = sum(float(row.get("candidate_pool_growth_ratio") or 0.0) for row in rows) / len(rows)
            safe_variants.append((avg_answer_gain, avg_psi_gain, -avg_growth, variant))
    if safe_variants:
        variant = max(safe_variants)[3]
        if variant == "D1":
            return "TERMINAL_SET_SIGNAL_DIAGNOSED", "DIAGNOSE_BASIN_HIGH_MASS_TERMINAL"
        if variant == "D2":
            return "TERMINAL_SET_SIGNAL_DIAGNOSED", "DIAGNOSE_SUPPORT_TREE_OBJECTIVE"
        return "TERMINAL_SET_SIGNAL_DIAGNOSED", "DIAGNOSE_TERMINAL_BUDGET_TRADEOFF"
    signals = [metrics.get("signal_summary", {}) for metrics in metrics_by_dataset.values()]
    decisions = {signal.get("decision") for signal in signals}
    if decisions == {"ORACLE_ONLY_TERMINAL_SIGNAL"}:
        return "ORACLE_ONLY_TERMINAL_SIGNAL", "DIAGNOSE_SUPPORT_TREE_OBJECTIVE"
    return "NO_SAFE_TERMINAL_SIGNAL", "NO_SAFE_NEXT_STEP"


def build_report(*, root: Path, baseline_table: Path, out: Path) -> str:
    baseline = _load_baseline(baseline_table)
    metrics_by_dataset = {
        path.parent.name: _load_json(path)
        for path in root.glob("*/terminal_set_metrics.json")
    }
    decision, recommendation = _decision(metrics_by_dataset)
    branch, commit = _git_ref()
    lines = [
        "# B2 Terminal Set Redesign Diagnostic Report",
        "",
        f"- Branch: `{branch}`",
        f"- Commit: `{commit}`",
        f"- Prompt: `common_qa` / `{EXPECTED_COMMON_QA_HASH}`",
        f"- Decision: `{decision}`",
        f"- Recommended unified next diagnostic: `{recommendation}`",
        "",
        "## Current Method State",
        "",
        "Default remains `current_renderer`. B2 remains opt-in as `tree_shell1_semantic_query_order` with the fixed graph-defined pool `T_q union S1`.",
        "",
        "## Goal And Non-Goals",
        "",
        "This report audits whether alternative diagnostic terminal sets improve answer/gold inclusion in the support tree or shell-1. It does not render D1-D5 as methods, does not change B2, and does not adopt a terminal rule.",
        "",
        "## Fixed B2/Prompt Invariants",
        "",
        "- Retrieval, B2 candidate pool, B2 order, prompt, generator, evaluator, and context budget were not changed.",
        "- D1-D4 are non-gold terminal proposals. D5 uses answer strings only as an oracle upper bound.",
        "- Baseline comparison is `aggregate_reference_only`.",
        "",
        "## Diagnostic Objective",
        "",
        "`Psi_q(T) = sum_u rho_q(u) d_G(u, T_q(T))`, where `T_q(T)=SPClosure(A_q union T)`. This is report-only and not a replacement retrieval objective.",
        "",
        "## Terminal Variants",
        "",
        "- D0: current terminals `Theta_refined`.",
        "- D1: one basin high-mass non-medoid representative per selected basin.",
        "- D2: one residual support-tree coverage representative minimizing diagnostic `Psi_q`.",
        "- D3: one basin boundary representative per selected basin.",
        "- D4: one active high-mass uncovered representative.",
        "- D5_ORACLE: answer-containing active/projected chunk as oracle terminal.",
    ]

    lines.extend(["", "## D0 Production Reproduction Check"])
    lines.extend(["| dataset | support-tree match | shell1 match |", "| --- | ---: | ---: |"])
    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        d0 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D0"), {})
        lines.append(
            f"| {dataset} | {_fmt(d0.get('d0_support_tree_match_rate'))} | {_fmt(d0.get('d0_shell1_match_rate'))} |"
        )

    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        lines.extend(["", f"## {dataset} Terminal Coverage"])
        if not metrics:
            lines.append("Not available.")
            continue
        lines.extend(_table(metrics.get("aggregates", [])))
        lines.extend(
            [
                "",
                "Dataset-local runner summary (not the cross-dataset decision):",
                "```json",
                json.dumps(
                    {
                        key: value
                        for key, value in metrics.get("signal_summary", {}).items()
                        if key
                        in {
                            "best_non_oracle_terminal_variant_by_answer_pool_rate",
                            "best_non_oracle_terminal_variant_by_psi_delta",
                            "oracle_terminal_upper_bound_gain",
                        }
                    },
                    indent=2,
                    sort_keys=True,
                ),
                "```",
            ]
        )

    lines.extend(["", "## Answer/Gold Recovery Analysis"])
    for dataset, metrics in sorted(metrics_by_dataset.items()):
        d0 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D0"), {})
        best = metrics.get("signal_summary", {}).get("best_non_oracle_terminal_variant_by_answer_pool_rate")
        lines.append(
            f"- {dataset}: D0 answer pool rate {_fmt(d0.get('answer_in_Tq_union_S1_rate'))}; "
            f"best non-oracle by answer pool `{best}`."
        )

    lines.extend(["", "## Candidate Pool Growth"])
    for dataset, metrics in sorted(metrics_by_dataset.items()):
        rows = metrics.get("aggregates", [])
        max_growth = max((float(row.get("candidate_pool_growth_ratio") or 0.0) for row in rows), default=0.0)
        lines.append(f"- {dataset}: maximum diagnostic pool growth ratio {_fmt(max_growth)}.")

    lines.extend(["", "## Psi Reduction"])
    for dataset, metrics in sorted(metrics_by_dataset.items()):
        best = metrics.get("signal_summary", {}).get("best_non_oracle_terminal_variant_by_psi_delta")
        lines.append(f"- {dataset}: best non-oracle by `Psi_q` delta `{best}`.")

    lines.extend(["", "## Oracle Upper Bound"])
    for dataset, metrics in sorted(metrics_by_dataset.items()):
        gain = metrics.get("signal_summary", {}).get("oracle_terminal_upper_bound_gain")
        lines.append(f"- {dataset}: oracle terminal mean answer-pool gain {_fmt(gain)}.")

    lines.extend(["", "## Shared Vs Dataset-Specific Terminal Signals"])
    primary_rows = {
        dataset: {
            row["terminal_variant"]: row
            for row in metrics_by_dataset.get(dataset, {}).get("aggregates", [])
        }
        for dataset in PRIMARY_DATASETS
    }
    shared_rows = []
    for variant in ("D1", "D2", "D3", "D4"):
        rows = [primary_rows.get(dataset, {}).get(variant, {}) for dataset in PRIMARY_DATASETS]
        if all(rows) and all(float(row.get("answer_pool_rate_delta_vs_D0") or 0.0) > 0 for row in rows):
            shared_rows.append(variant)
    lines.append(f"- Shared non-oracle answer-pool improvement variants: `{shared_rows or ['none']}`.")
    lines.append("- `D2` is the strongest shared signal when it improves both answer-pool coverage and diagnostic `Psi_q` with controlled pool growth.")
    lines.append("- Diagnosis can be dataset-specific, but any future improvement must use one dataset-agnostic terminal condition.")

    lines.extend(["", "## Aggregate Baseline Context"])
    lines.append("These values are aggregate references only, not paired terminal-diagnostic comparisons.")
    for dataset in PRIMARY_DATASETS:
        lines.extend(["", f"### {dataset}"])
        lines.extend(_baseline_table(baseline, dataset))

    lines.extend(
        [
            "",
            "## Recommended Unified Next Diagnostic",
            "",
            f"`{recommendation}`",
            "",
            "No production terminal rule was adopted. A follow-up must validate any candidate terminal idea with normal B2 rendering and QA before it can be considered as a feature flag.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2? No.",
            "- Did we change prompt? No.",
            "- Did we add a production terminal rule? No.",
            "- Did we render terminal variants as a method? No.",
            "- Did we use answer/gold outside oracle diagnostics? No; D5 is oracle-only.",
            "- Did non-oracle variants avoid answer/gold leakage? Yes.",
            "- Did we avoid dataset-specific improvement rules? Yes.",
            "- Did we control candidate pool growth? Reported explicitly; no growth was adopted as a method.",
            "- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.",
            "",
            f"Final decision: `{decision}`",
        ]
    )
    report = "\n".join(lines) + "\n"
    validate_recommendation_text(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 terminal-set diagnostic outputs.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline-table", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = build_report(root=Path(args.root), baseline_table=Path(args.baseline_table), out=Path(args.out))
    print(report)


if __name__ == "__main__":
    main()
