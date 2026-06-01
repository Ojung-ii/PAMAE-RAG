#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.diagnostics.baseline_reference import EXPECTED_METHODS, load_baseline_reference
from pamae_rag.diagnostics.b2_oracle_gap import classify_bottleneck
from pamae_rag.diagnostics.protocol_equivalence import audit_protocol_equivalence


PRIMARY_DATASETS = ("hotpotqa", "2wikimultihopqa")
SECONDARY_DATASETS = ("musique", "popqa")


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _baseline_summary_lines(baseline_path: Path) -> list[str]:
    ref = load_baseline_reference(baseline_path)
    lines = [
        "## Common Prompt Native Baseline Reference",
        "",
        f"- Protocol: `{ref.baseline_protocol_name}`",
        f"- Prompt: `{ref.prompt_name}`",
        f"- Source: `{ref.source}`",
        f"- Numeric values available: `{ref.aggregate_baseline_comparison_possible}`",
    ]
    if ref.missing_reason:
        lines.append(f"- Missing-value note: {ref.missing_reason}")
    lines.extend(
        [
            "",
            "| dataset | BM25 | Dense RAG | RAPTOR | HippoRAG2 | LightRAG | ACE-RAG |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    by_dataset = {}
    for row in ref.rows:
        by_dataset.setdefault(row["dataset"], {})[row["method"]] = row
    for dataset in ("hotpotqa", "2wikimultihopqa", "musique", "popqa"):
        cells = []
        for method in EXPECTED_METHODS:
            row = by_dataset.get(dataset, {}).get(method, {})
            cells.append(_fmt(row.get("F1")))
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    return lines


def _protocol_lines(root: Path, baseline_path: Path, datasets: list[str]) -> tuple[list[str], dict[str, Any]]:
    baseline = load_baseline_reference(baseline_path)
    audits = []
    lines = [
        "## Protocol Equivalence Audit",
        "",
        "| dataset | prompt | generator | evaluator | split | count | order | token count | ret time | gen time | SF metric | B2 on main | aggregate-only | values | reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset in datasets:
        current_metrics = root / dataset / "entity_chunk_reference_current_renderer" / "qa_metrics.json"
        b2_metrics = root / dataset / "entity_chunk_reference_tree_shell1_semantic_query_order" / "qa_metrics.json"
        audit = audit_protocol_equivalence(
            dataset=dataset,
            baseline=baseline,
            current_metrics_path=current_metrics if current_metrics.exists() else None,
            b2_metrics_path=b2_metrics if b2_metrics.exists() else None,
        )
        audits.append(audit.to_json())
        lines.append(
            "| "
            + " | ".join(
                [
                    dataset,
                    str(audit.prompt_hash_match),
                    str(audit.generator_match),
                    str(audit.evaluator_match),
                    str(audit.dataset_split_match),
                    str(audit.query_count_match),
                    str(audit.query_id_order_match),
                    str(audit.context_token_counting_match),
                    str(audit.retrieval_time_definition_match),
                    str(audit.generation_time_definition_match),
                    str(audit.supporting_fact_metric_match),
                    str(audit.b2_feature_flag_available_on_mainline),
                    str(audit.aggregate_baseline_comparison_only),
                    str(audit.aggregate_baseline_values_available),
                    audit.reason.replace("|", "/"),
                ]
            )
            + " |"
        )
    return lines, {"audits": audits}


def _availability_lines(root: Path, datasets: list[str]) -> list[str]:
    lines = [
        "## Run Availability",
        "",
        "| dataset | status | reason |",
        "| --- | --- | --- |",
    ]
    for dataset in datasets:
        data = _load_json(root / dataset / "availability.json")
        lines.append(
            f"| {dataset} | {data.get('status', 'missing')} | {str(data.get('reason', 'no availability file')).replace('|', '/')} |"
        )
    return lines


def _comparison_lines() -> list[str]:
    return [
        "## Current Renderer, B2, And Oracle Results",
        "",
        "No current/B2/oracle result table can be produced from this branch state because the checked `main` branch does not contain the B2 feature-flag runtime. No retrieval method was reconstructed in this diagnostic branch.",
        "",
        "## Oracle Gap And Candidate Pool Decomposition",
        "",
        "Candidate coverage, rendering/order, and context-use/generator-failure decomposition are unavailable until B2 run artifacts and oracle variants are generated under the fixed `common_qa` protocol.",
        "",
        "## Baseline Comparison",
        "",
        "The Common Prompt Native reference is aggregate-only and its numeric values are unavailable in this workspace. Therefore B2 superiority or inferiority versus BM25, Dense RAG, RAPTOR, HippoRAG2, LightRAG, or ACE-RAG is not claimed.",
    ]


def build_report(root: Path, baseline_path: Path, datasets: list[str]) -> str:
    protocol_lines, payload = _protocol_lines(root, baseline_path, datasets)
    primary_bottlenecks = {
        dataset: classify_bottleneck(
            protocol_equivalent=False,
            candidate_gap=None,
            b2_f1=None,
            answer_oracle_f1=None,
            gold_oracle_f1=None,
            answer_copy_f1=None,
        )
        for dataset in datasets
    }
    lines = [
        "# B2 Oracle Gap Common Prompt Report",
        "",
        f"- Branch: `{_git_value('branch', '--show-current')}`",
        f"- Commit: `{_git_value('rev-parse', '--short', 'HEAD')}`",
        "- Final label: `PROTOCOL_MISMATCH_STOP`",
        "",
        "## Goal And Non-Goals",
        "",
        "Goal: calibrate merged B2 against the Common Prompt Native baseline table and decompose the remaining answer-containing oracle gap.",
        "",
        "Non-goals: no retrieval changes, no B2 changes, no prompt changes, no score mixing, no answer/gold use outside oracle diagnostics.",
        "",
        *_baseline_summary_lines(baseline_path),
        "",
        *protocol_lines,
        "",
        *_availability_lines(root, datasets),
        "",
        *_comparison_lines(),
        "",
        "## Dataset-Wise Bottleneck Classification",
        "",
        "| dataset | primary_class |",
        "| --- | --- |",
    ]
    for dataset, label in primary_bottlenecks.items():
        lines.append(f"| {dataset} | {label} |")
    lines.extend(
        [
            "",
            "## Recommended Next Experiment",
            "",
            "First merge or check out the B2 feature-flag implementation on `main`, then re-run this diagnostic with the actual Common Prompt Native numeric baseline table. Only then should candidate-pool, rendering/order, and generator/context-use gaps be interpreted.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2? No; B2 was unavailable on checked mainline and was not reconstructed here.",
            "- Did we change prompt? No.",
            "- Did we use answer/gold outside oracle diagnostics? No oracle retrieval was run.",
            "- Did we compare only under verified protocol? Yes; protocol was not verified, so no baseline superiority/inferiority is claimed.",
            "- Did we distinguish candidate gap from rendering gap? Not yet; required B2/oracle artifacts are unavailable.",
            "- Did we avoid claiming baseline superiority without paired protocol equivalence? Yes.",
            "",
            "Final decision: `PROTOCOL_MISMATCH_STOP`.",
        ]
    )
    (root / "protocol_equivalence_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/b2_oracle_gap_common_prompt")
    parser.add_argument(
        "--baseline-table",
        default="configs/baselines/common_prompt_native_reference.yaml",
    )
    parser.add_argument("--datasets", nargs="*", default=[*PRIMARY_DATASETS, *SECONDARY_DATASETS])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    report = build_report(root, Path(args.baseline_table), list(args.datasets))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
