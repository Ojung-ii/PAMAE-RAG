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

from pamae_rag.diagnostics.d2_rendering_transfer import (
    D0_VARIANT,
    D2_VARIANT,
    D5_VARIANT,
    EXPECTED_COMMON_QA_HASH,
    aggregate_transfer_rows,
    transfer_dataset_summary,
    transfer_signal,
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_baseline(path: Path | None) -> dict[tuple[str, str], dict[str, str]]:
    if path is None or not path.exists():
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


def _variant_table(rows: list[dict[str, Any]], dataset: str) -> list[str]:
    lines = [
        "| variant | n | F1 | EM | ans pool | ans ctx | rendered recall | context F1 | ctx tok | retrieval ms | generation ms | pool size |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = {D0_VARIANT: 0, D2_VARIANT: 1, D5_VARIANT: 2}
    for row in sorted(
        [item for item in rows if item.get("dataset") == dataset],
        key=lambda item: order.get(str(item.get("variant")), 99),
    ):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["variant"]),
                    str(row["num_queries"]),
                    _fmt(row.get("qa_f1")),
                    _fmt(row.get("em")),
                    _fmt(row.get("answer_in_pool_rate")),
                    _fmt(row.get("answer_in_context_rate")),
                    _fmt(row.get("rendered_recall")),
                    _fmt(row.get("context_f1")),
                    _fmt(row.get("context_tokens")),
                    _fmt(row.get("retrieval_ms")),
                    _fmt(row.get("generation_ms")),
                    _fmt(row.get("candidate_pool_count")),
                ]
            )
            + " |"
        )
    return lines


def _summary_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | n | delta F1 | delta ans pool | delta ans ctx | delta recall | token ratio | retrieval ratio | pool->render | render->QA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: str(item["dataset"])):
        lines.append(
            f"| {row['dataset']} | {row['num_queries']} | {_fmt(row.get('delta_qa_f1'))} | "
            f"{_fmt(row.get('delta_answer_in_pool'))} | {_fmt(row.get('delta_answer_in_context'))} | "
            f"{_fmt(row.get('delta_rendered_recall'))} | {_fmt(row.get('context_token_ratio'))} | "
            f"{_fmt(row.get('retrieval_time_ratio'))} | {_fmt(row.get('pool_to_render_transfer_rate'))} | "
            f"{_fmt(row.get('render_to_qa_transfer_rate'))} |"
        )
    return lines


def _category_table(rows: list[dict[str, Any]]) -> list[str]:
    categories = [
        "T0_NO_POOL_GAIN",
        "T1_POOL_GAIN_NOT_RENDERED",
        "T2_POOL_GAIN_RENDERED_NOT_QA",
        "T3_POOL_GAIN_RENDERED_QA_IMPROVED",
        "T4_POOL_GAIN_RENDERED_QA_REGRESSED",
        "T5_NO_POOL_GAIN_BUT_QA_CHANGED",
        "T6_CONTEXT_TOKEN_BLOWUP",
        "T7_ANSWER_RENDERED_LATE",
        "T8_WRONG_ENTITY_AFTER_D2",
    ]
    lines = ["| dataset | " + " | ".join(categories) + " |", "| --- | " + " | ".join("---:" for _ in categories) + " |"]
    for row in sorted(rows, key=lambda item: str(item["dataset"])):
        dist = row.get("transfer_category_distribution") or {}
        lines.append("| " + str(row["dataset"]) + " | " + " | ".join(str(dist.get(name, 0)) for name in categories) + " |")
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


def _pool_recap(root: Path, dataset: str) -> str:
    path = root.parent / "b2_support_tree_objective" / dataset / "support_tree_objective_metrics.json"
    metrics = _load_json(path)
    d0 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D0"), {})
    d2 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D2"), {})
    d5 = next((row for row in metrics.get("aggregates", []) if row.get("terminal_variant") == "D5_ORACLE"), {})
    return (
        f"D0 answer pool {_fmt(d0.get('answer_in_Tq_union_S1_rate'))}; "
        f"D2 {_fmt(d2.get('answer_in_Tq_union_S1_rate'))}; "
        f"D5 oracle {_fmt(d5.get('answer_in_Tq_union_S1_rate'))}; "
        f"D2 pool ratio {_fmt(d2.get('candidate_pool_growth_ratio'))}."
    )


def build_report(*, root: Path, datasets: list[str], baseline_table: Path | None, out: Path) -> str:
    trace_rows: list[dict[str, Any]] = []
    metrics_by_dataset = {}
    for dataset in datasets:
        metrics_path = root / dataset / "d2_rendering_transfer_metrics.json"
        metrics = _load_json(metrics_path)
        if metrics:
            metrics_by_dataset[dataset] = metrics
        trace_rows.extend(_load_jsonl(root / dataset / "d2_rendering_transfer_trace.jsonl"))
    aggregates = aggregate_transfer_rows(trace_rows)
    summaries = transfer_dataset_summary(trace_rows)
    signal = transfer_signal(aggregates, summaries)
    baseline = _load_baseline(baseline_table)
    branch, commit = _git_ref()
    decision = signal.get("decision", "INSUFFICIENT_ORACLE_DATA")
    recommendation = signal.get("recommended_next_diagnostic", "NO_SAFE_NEXT_STEP")
    lines = [
        "# D2 Rendering Transfer Diagnostic Report",
        "",
        f"- Branch: `{branch}`",
        f"- Commit: `{commit}`",
        f"- Prompt: `common_qa` / `{EXPECTED_COMMON_QA_HASH}`",
        f"- Decision: `{decision}`",
        f"- Recommended unified next diagnostic: `{recommendation}`",
        "",
        "## Current Method State",
        "",
        "Default remains `current_renderer`; B2 remains opt-in as `tree_shell1_semantic_query_order`.",
        "D2 is rendered only as `D2_RENDER_PROBE` in this diagnostic. No production retrieval, terminal rule, B2 renderer, prompt, generator, evaluator, default config, or context budget was changed.",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic asks whether the D2 residual support-tree terminal signal transfers from answer-pool inclusion to rendered answer context and final QA. It does not adopt D2 and does not create a production feature flag.",
        "",
        "## Fixed B2/Prompt/Generator/Evaluator Invariants",
        "",
        f"- Fixed prompt hash: `{EXPECTED_COMMON_QA_HASH}`.",
        "- Renderer: existing B2 query-angular lexicographic renderer.",
        "- Budget: same `max_context_tokens` and `max_context_nodes` as production B2 configs.",
        "- Generator/evaluator: existing deterministic `common_qa` QA runner.",
        "- Baseline comparisons are `aggregate_reference_only`.",
        "",
        "## D0 Production Replay Check",
        "",
        "| dataset | support-tree match | shell1 match | rendered IDs match | rendered order match |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset in datasets:
        d0 = next((row for row in aggregates if row.get("dataset") == dataset and row.get("variant") == D0_VARIANT), {})
        lines.append(
            f"| {dataset} | {_fmt(d0.get('d0_support_tree_match_rate'))} | {_fmt(d0.get('d0_shell1_match_rate'))} | "
            f"{_fmt(d0.get('d0_rendered_chunk_id_match_rate'))} | {_fmt(d0.get('d0_rendered_chunk_order_match_rate'))} |"
        )

    lines.extend(
        [
            "",
            "## D2 Diagnostic Terminal Selection",
            "",
            "D2 uses the previously verified residual support-tree coverage representative: select one active non-medoid terminal minimizing diagnostic `Psi_q(Theta_refined union {v})`, tie-broken by higher `rho_q`, smaller distance to current `T_q`, then deterministic chunk id. D2 does not access answer, gold, supporting facts, oracle labels, or dataset name.",
            "",
            "## D2 Pool-Level Gain Recap",
        ]
    )
    for dataset in datasets:
        lines.append(f"- {dataset}: {_pool_recap(root, dataset)}")

    for dataset in datasets:
        lines.extend(["", f"## {dataset} D0 Vs D2 Rendered QA"])
        if dataset not in metrics_by_dataset:
            lines.append("Not available.")
            continue
        lines.extend(_variant_table(aggregates, dataset))

    lines.extend(["", "## Pool-To-Render And Render-To-QA Transfer"])
    lines.extend(_summary_table(summaries))
    lines.extend(["", "## Transfer Category Distribution"])
    lines.extend(_category_table(summaries))

    lines.extend(["", "## Answer Position And Token Growth"])
    for row in sorted(summaries, key=lambda item: str(item["dataset"])):
        lines.append(
            f"- {row['dataset']}: context token ratio `{_fmt(row.get('context_token_ratio'))}`, "
            f"context blowup rate `{_fmt(row.get('context_token_blowup_rate'))}`, "
            f"pool-gain-not-rendered rate `{_fmt(row.get('pool_gain_not_rendered_rate'))}`."
        )

    lines.extend(["", "## Wrong-Entity/Context-Use After D2"])
    for row in sorted(summaries, key=lambda item: str(item["dataset"])):
        lines.append(f"- {row['dataset']}: rendered-but-wrong-entity rate `{_fmt(row.get('rendered_but_wrong_entity_rate'))}`.")

    lines.extend(["", "## Oracle Answer-Terminal Upper Bound"])
    for row in sorted(summaries, key=lambda item: str(item["dataset"])):
        lines.append(
            f"- {row['dataset']}: D5 oracle F1 `{_fmt(row.get('d5_oracle_answer_terminal_f1'))}`, "
            f"D2 fraction of oracle F1 gain `{_fmt(row.get('d2_fraction_of_oracle_f1_gain'))}`, "
            f"D2 fraction of oracle answer-context gain `{_fmt(row.get('d2_fraction_of_oracle_answer_context_gain'))}`."
        )

    lines.extend(["", "## Aggregate Baseline Context"])
    lines.append("Aggregate reference only; no paired superiority/inferiority is claimed.")
    for dataset in datasets:
        lines.extend(["", f"### {dataset}"])
        lines.extend(_baseline_table(baseline, dataset))

    lines.extend(["", "## Shared Vs Dataset-Specific D2 Transfer Signal"])
    lines.append(f"- QA improves or ties on primary datasets: `{bool(signal.get('improves_qa_on_primary'))}`.")
    lines.append(f"- Answer context improves or ties on primary datasets: `{bool(signal.get('improves_answer_context_on_primary'))}`.")
    lines.append(f"- Rendered recall improves or ties on primary datasets: `{bool(signal.get('improves_rendered_recall_on_primary'))}`.")
    lines.append(f"- Token growth controlled on primary datasets: `{bool(signal.get('token_growth_controlled_on_primary'))}`.")
    lines.append(f"- Retrieval time controlled on primary datasets: `{bool(signal.get('retrieval_time_controlled_on_primary'))}`.")
    lines.append("Dataset-specific improvement rules remain disallowed.")

    lines.extend(
        [
            "",
            "## Recommended Unified Next Diagnostic",
            "",
            f"`{recommendation}`",
            "",
            "## Why D2 Was Not Adopted",
            "",
            "This branch is diagnostic-only. Even a positive D2 transfer signal would only justify a future multi-objective diagnostic; it would not justify production D2 adoption here.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change production retrieval? No.",
            "- Did we change production B2? No.",
            "- Did we change prompt? No.",
            "- Did we change generator/evaluator? No.",
            "- Did we add D2 as a production terminal rule? No.",
            "- Did we render D2 only as a diagnostic probe? Yes.",
            "- Did D2 avoid answer/gold leakage? Yes for D2; D5 is explicitly oracle-only.",
            f"- Did D0 exactly reproduce production B2? {'Yes' if signal.get('d0_replay_ok') else 'No'}.",
            f"- Did D2 improve both Hotpot and 2Wiki? {'Yes' if signal.get('decision') == 'D2_RENDERING_TRANSFER_DIAGNOSED' else 'No'}.",
            f"- Did D2 avoid uncontrolled token/context growth? {'Yes' if signal.get('token_growth_controlled_on_primary') else 'No'}.",
            "- Did we reject dataset-specific improvement rules? Yes.",
            "- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.",
            "",
            "## Final Decision",
            "",
            f"`{decision}`",
        ]
    )
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare D2 rendering transfer diagnostics.")
    parser.add_argument("--root", default="outputs/d2_rendering_transfer")
    parser.add_argument("--datasets", nargs="*", default=list(PRIMARY_DATASETS))
    parser.add_argument("--baseline-table")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build_report(
        root=Path(args.root),
        datasets=[str(value) for value in args.datasets],
        baseline_table=Path(args.baseline_table) if args.baseline_table else None,
        out=Path(args.out),
    )


if __name__ == "__main__":
    main()
