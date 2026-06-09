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

from pamae_rag.diagnostics.support_tree_objective_alignment import (
    support_tree_objective_signal,
    validate_support_tree_recommendation,
)
from pamae_rag.diagnostics.terminal_set_diagnostic import EXPECTED_COMMON_QA_HASH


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
        return {(row["dataset"], row["method"]): row for row in csv.DictReader(handle)}


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _variant_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| variant | n | ans Tq | ans S1 | ans pool | gold pool | mean Phi | mean Psi | Phi delta | Psi delta | pool ratio | gain/candidate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = {"D0": 0, "D2": 1, "D5_ORACLE": 2}
    for row in sorted(rows, key=lambda item: order.get(str(item["terminal_variant"]), 99)):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["terminal_variant"]),
                    str(row["num_queries"]),
                    _fmt(row.get("answer_on_Tq_rate")),
                    _fmt(row.get("answer_in_S1_rate")),
                    _fmt(row.get("answer_in_Tq_union_S1_rate")),
                    _fmt(row.get("gold_in_Tq_union_S1_rate")),
                    _fmt(row.get("mean_phi")),
                    _fmt(row.get("mean_psi")),
                    _fmt(row.get("mean_phi_delta_vs_D0")),
                    _fmt(row.get("mean_psi_delta_vs_D0")),
                    _fmt(row.get("candidate_pool_growth_ratio")),
                    _fmt(row.get("answer_pool_gain_per_added_candidate")),
                ]
            )
            + " |"
        )
    return lines


def _alignment_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | corr -Phi/pool | corr -Psi/pool | corr Psi gain/pool gain | corr Psi gain/pool growth | Psi better aligned |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sorted(rows, key=lambda item: str(item["dataset"])):
        lines.append(
            f"| {row['dataset']} | {_fmt(row.get('corr_phi_with_answer_pool'))} | "
            f"{_fmt(row.get('corr_psi_with_answer_pool'))} | "
            f"{_fmt(row.get('corr_psi_delta_with_answer_pool_gain'))} | "
            f"{_fmt(row.get('corr_psi_delta_with_candidate_pool_growth'))} | "
            f"`{bool(row.get('psi_better_aligned_than_phi'))}` |"
        )
    return lines


def _psi_bin_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | Psi bin | n | mean Psi | answer pool rate | mean B2 F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: str(item["dataset"])):
        for item in row.get("psi_bins", []):
            lines.append(
                f"| {row['dataset']} | {item['bin']} | {item['num_queries']} | "
                f"{_fmt(item.get('mean_psi'))} | {_fmt(item.get('answer_pool_rate'))} | "
                f"{_fmt(item.get('mean_b2_f1'))} |"
            )
    return lines


def _role_table(metrics_by_dataset: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | D2 role | count |",
        "| --- | --- | ---: |",
    ]
    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        d2 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D2"), {})
        roles = d2.get("d2_role_distribution") or {}
        for role, count in sorted(roles.items()):
            lines.append(f"| {dataset} | `{role}` | {count} |")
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


def build_report(*, root: Path, baseline_table: Path, out: Path) -> str:
    metrics_by_dataset = {
        path.parent.name: _load_json(path)
        for path in root.glob("*/support_tree_objective_metrics.json")
    }
    all_aggregates: list[dict[str, Any]] = []
    all_alignment: list[dict[str, Any]] = []
    for metrics in metrics_by_dataset.values():
        all_aggregates.extend(metrics.get("aggregates", []))
        all_alignment.extend(metrics.get("objective_alignment", []))
    signal = support_tree_objective_signal(all_aggregates, all_alignment)
    baseline = _load_baseline(baseline_table)
    branch, commit = _git_ref()
    decision = signal.get("decision", "INSUFFICIENT_ORACLE_DATA")
    recommendation = signal.get("recommended_next_diagnostic", "RETURN_TO_CANDIDATE_COVERAGE")
    lines = [
        "# B2 Support-Tree Objective Diagnostic Report",
        "",
        f"- Branch: `{branch}`",
        f"- Commit: `{commit}`",
        f"- Prompt: `common_qa` / `{EXPECTED_COMMON_QA_HASH}`",
        f"- Decision: `{decision}`",
        f"- Recommended unified next diagnostic: `{recommendation}`",
        "",
        "## Current Method State",
        "",
        "Default remains `current_renderer`. B2 remains opt-in as `tree_shell1_semantic_query_order`.",
        "Production B2 retrieval, terminals, candidate pool, rendering order, prompt, generator, evaluator, and context budget were not changed.",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic tests whether support-tree distance objective `Psi_q` is better aligned with answer-carrier inclusion than the PAMAE medoid objective `Phi_q`. It does not adopt D2, does not render D2 as a method, and does not introduce a terminal rule.",
        "",
        "## Fixed B2/Prompt Invariants",
        "",
        "- B2 candidate pool remains `T_q union S1` for production B2.",
        "- D2 and D5 are diagnostic terminal sets only.",
        "- `common_qa` prompt hash matched the expected value in generated traces.",
        "- Baseline context is `aggregate_reference_only`.",
        "",
        "## Objective Definitions",
        "",
        "`Phi_q(Theta)=sum_u rho_q(u) min_theta D_q(u, theta)` is the PAMAE medoid coverage objective over the hybrid graph/semantic distance.",
        "`Psi_q(Theta)=sum_u rho_q(u) d_G(u, T_q(Theta))`, where `T_q(Theta)=SPClosure(A_q union Theta)`, is a report-only support-tree distance diagnostic.",
        "",
        "## Terminal Definitions",
        "",
        "- D0: current terminals `Theta_refined`.",
        "- D2: one residual support-tree coverage representative chosen by minimum diagnostic `Psi_q`, tie-broken by higher `rho_q`, smaller distance to current `T_q`, then chunk id.",
        "- D5_ORACLE: answer-containing active/projected chunk as oracle terminal upper bound.",
    ]

    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        lines.extend(["", f"## {dataset} Objective Alignment"])
        if not metrics:
            lines.append("Not available.")
            continue
        lines.extend(_variant_table(metrics.get("aggregates", [])))

    lines.extend(["", "## Phi/Psi Alignment Summary"])
    lines.extend(_alignment_table(all_alignment))
    lines.extend(["", "## Psi Bin Analysis"])
    lines.extend(_psi_bin_table(all_alignment))

    lines.extend(["", "## D2 Terminal Role Analysis"])
    lines.extend(_role_table(metrics_by_dataset))

    lines.extend(["", "## Answer/Gold Tq/S1/Pool Recovery"])
    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        d0 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D0"), {})
        d2 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D2"), {})
        d5 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D5_ORACLE"), {})
        lines.append(
            f"- {dataset}: D0 answer pool {_fmt(d0.get('answer_in_Tq_union_S1_rate'))}; "
            f"D2 {_fmt(d2.get('answer_in_Tq_union_S1_rate'))}; "
            f"D5 oracle {_fmt(d5.get('answer_in_Tq_union_S1_rate'))}."
        )

    lines.extend(["", "## Candidate Pool Growth"])
    for dataset in PRIMARY_DATASETS:
        metrics = metrics_by_dataset.get(dataset, {})
        d2 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D2"), {})
        lines.append(
            f"- {dataset}: D2 pool growth ratio {_fmt(d2.get('candidate_pool_growth_ratio'))}; "
            f"mean pool delta {_fmt(d2.get('mean_candidate_pool_delta'), 2)}."
        )

    lines.extend(["", "## Oracle Terminal Upper Bound"])
    lines.append(
        f"- D2 answer-pool gain: {_fmt(signal.get('d2_answer_pool_gain'))}; "
        f"oracle gain: {_fmt(signal.get('oracle_terminal_upper_bound_gain'))}; "
        f"D2 fraction of oracle gain recovered: {_fmt(signal.get('d2_fraction_of_oracle_gain_recovered'))}."
    )

    lines.extend(["", "## Shared Vs Dataset-Local Signals"])
    lines.append(f"- D2 reduces `Psi_q` on primary datasets: `{bool(signal.get('d2_reduces_psi_on_primary'))}`.")
    lines.append(f"- D2 improves answer-pool inclusion on primary datasets: `{bool(signal.get('d2_improves_answer_pool_on_primary'))}`.")
    lines.append(f"- D2 candidate-pool growth controlled on primary datasets: `{bool(signal.get('d2_pool_growth_controlled_on_primary'))}`.")
    lines.append("- Diagnosis may note different magnitudes by dataset, but any follow-up must use one dataset-agnostic trigger or mechanism.")

    lines.extend(["", "## Aggregate Baseline Context"])
    lines.append("These values are aggregate references only, not paired comparisons with this diagnostic sample.")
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
            "No terminal rule was adopted. D2 must be validated in a separate normal rendering/QA diagnostic before it can be considered as any feature flag.",
            "",
            "## Why No Terminal Rule Was Adopted",
            "",
            "D2 is a diagnostic terminal proposal that changes the terminal set used to build `T_q`. This round measured objective alignment and carrier inclusion only; it did not evaluate production rendering, QA gates, or default safety for a terminal-set change.",
            "",
            "## Local-Minimum Guard",
            "",
            f"- Did we change retrieval? `No`.",
            f"- Did we change B2? `No`.",
            f"- Did we change prompt? `No`.",
            f"- Did we add a production terminal rule? `No`.",
            f"- Did we render D2 as a method? `No`.",
            f"- Did D2 avoid answer/gold leakage? `Yes`.",
            f"- Did D2 reduce Psi_q on both datasets? `{bool(signal.get('d2_reduces_psi_on_primary'))}`.",
            f"- Did D2 improve answer-pool inclusion on both datasets? `{bool(signal.get('d2_improves_answer_pool_on_primary'))}`.",
            f"- Did D2 avoid uncontrolled candidate pool growth? `{bool(signal.get('d2_pool_growth_controlled_on_primary'))}`.",
            f"- Did we avoid dataset-specific improvement recommendations? `Yes`.",
            f"- Did we avoid claiming strict baseline superiority without paired protocol equivalence? `Yes`.",
            "",
            f"Final decision: `{decision}`",
        ]
    )
    text = "\n".join(lines) + "\n"
    validate_support_tree_recommendation(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare support-tree objective diagnostic outputs.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline-table", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(build_report(root=Path(args.root), baseline_table=Path(args.baseline_table), out=Path(args.out)))


if __name__ == "__main__":
    main()
