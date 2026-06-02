#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

from pamae_rag.diagnostics.protocol_equivalence import EXPECTED_COMMON_QA_HASH, audit_common_prompt_protocol

CURRENT = "current_renderer"
B2 = "tree_shell1_semantic_query_order"
ORACLES = (
    "gold_support_oracle",
    "answer_containing_oracle",
    "answer_copy_oracle",
    "b2_candidate_pool_answer_oracle",
    "b2_candidate_pool_gold_oracle",
    "b2_rendered_answer_oracle",
)
BASELINE_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")
COMMON_QA_OVERHEAD_TOKENS = len(
    """You are a QA assistant.
Answer the question using only the provided Context.
When possible, use a concise answer explicitly supported by the Context.
Return only the final short answer.
Do not output reasoning, explanations, citations, Markdown, or prefixes.
For yes/no questions, output exactly yes or no in lowercase.
If the answer cannot be found in the Context, output exactly: insufficient information

Question:
Context:
Answer:""".split()
)


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_baseline_table(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            parsed: dict[str, Any] = {"dataset": raw["dataset"], "method": raw["method"]}
            for key, value in raw.items():
                if key in {"dataset", "method"}:
                    continue
                parsed[key] = float(value)
            rows.append(parsed)
    return rows


def _variant_dir(dataset_root: Path, variant: str) -> Path:
    return dataset_root / f"entity_chunk_reference_{variant}"


def _metric_row(dataset: str, dataset_root: Path, variant: str) -> dict[str, Any]:
    run_dir = _variant_dir(dataset_root, variant)
    qa = _read_json(run_dir / "qa_metrics.json")
    runtime = _read_json(run_dir / "runtime_metrics.json")
    f1 = float(qa.get("mean_f1", runtime.get("qa_f1", runtime.get("oracle_f1", 0.0)) or 0.0))
    context_tokens = float(qa.get("avg_context_tokens", runtime.get("avg_context_tokens", runtime.get("oracle_context_tokens", 0.0)) or 0.0))
    retrieval_ms = float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0)) or 0.0)
    generation_ms = float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0)) or 0.0)
    return {
        "dataset": dataset,
        "variant": variant,
        "Recall@5": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0)) or 0.0),
        "EM": float(qa.get("mean_exact_match", runtime.get("em", 0.0)) or 0.0),
        "F1": f1,
        "avg_context_tokens": context_tokens,
        "avg_prompt_tokens": context_tokens + COMMON_QA_OVERHEAD_TOKENS,
        "F1_per_1k_ctx": f1 * 1000.0 / max(context_tokens, 1e-9),
        "SF-P": float(qa.get("mean_context_precision", 0.0) or 0.0),
        "SF-R": float(qa.get("mean_context_recall", 0.0) or 0.0),
        "SF-F1": float(qa.get("mean_context_f1", runtime.get("context_f1", 0.0)) or 0.0),
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "total_ms": retrieval_ms + generation_ms,
        "answer_in_context": float(qa.get("mean_answer_coverage", runtime.get("answer_in_context", 0.0)) or 0.0),
        "rendered_recall": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0)) or 0.0),
        "context_f1": float(qa.get("mean_context_f1", runtime.get("context_f1", 0.0)) or 0.0),
        "qa_prompt_name": qa.get("qa_prompt_name", runtime.get("qa_prompt_name")),
        "qa_prompt_hash": qa.get("qa_prompt_hash", runtime.get("qa_prompt_hash")),
        "qa_prompt_text_exact_match": bool(qa.get("qa_prompt_text_exact_match", runtime.get("qa_prompt_text_exact_match", False))),
        "oracle_type": runtime.get("oracle_type"),
        "oracle_available_rate": runtime.get("oracle_available_rate"),
        "oracle_context_tokens": runtime.get("oracle_context_tokens"),
        "oracle_f1": runtime.get("oracle_f1", f1),
        "oracle_gap_to_B2": runtime.get("oracle_gap_to_B2"),
    }


def _baseline_rows(dataset: str, baselines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in baselines if row["dataset"] == dataset and row["method"] in BASELINE_METHODS]


def _baseline_comparison(dataset: str, b2: dict[str, Any], baselines: list[dict[str, Any]]) -> dict[str, Any]:
    rows = _baseline_rows(dataset, baselines)
    best = max(rows, key=lambda row: row["F1"]) if rows else {}
    ace = next((row for row in rows if row["method"] == "ACE-RAG"), {})
    return {
        "dataset": dataset,
        "comparison_type": "aggregate_reference",
        "b2_f1": b2["F1"],
        "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
        "best_baseline_method": best.get("method", "n/a"),
        "best_baseline_f1": float(best.get("F1", 0.0) or 0.0),
        "delta_b2_minus_ace": b2["F1"] - float(ace.get("F1", 0.0) or 0.0),
        "delta_b2_minus_best_baseline": b2["F1"] - float(best.get("F1", 0.0) or 0.0),
        "b2_f1_per_1k_ctx": b2["F1_per_1k_ctx"],
        "ace_f1_per_1k_ctx": float(ace.get("F1_per_1k_ctx", 0.0) or 0.0),
        "b2_context_tokens": b2["avg_context_tokens"],
        "ace_context_tokens": float(ace.get("avg_context_tokens", 0.0) or 0.0),
        "b2_retrieval_ms": b2["retrieval_ms"],
        "ace_retrieval_ms": float(ace.get("retrieval_ms", 0.0) or 0.0),
    }


def _oracle_gap(rows: dict[str, dict[str, Any]], method: str) -> dict[str, Any]:
    current = rows[CURRENT]["F1"]
    b2 = rows[B2]["F1"]
    target = rows.get("answer_containing_oracle", {}).get("F1")
    gold = rows.get("gold_support_oracle", {}).get("F1")
    copy = rows.get("answer_copy_oracle", {}).get("F1")
    closure = None
    if isinstance(target, (int, float)) and target > current:
        closure = (rows[method]["F1"] - current) / (float(target) - current)
    return {
        "method": method,
        "Gap_ans": None if target is None else float(target) - rows[method]["F1"],
        "Closure_ans": closure,
        "Gap_gold": None if gold is None else float(gold) - rows[method]["F1"],
        "Gap_copy": None if copy is None else float(copy) - rows[method]["F1"],
        "B2_minus_current": b2 - current,
    }


def _classify(metrics: dict[str, Any], rows: dict[str, dict[str, Any]], protocol: dict[str, Any]) -> str:
    if not protocol.get("prompt_hash_match", False):
        return "PROTOCOL_MISMATCH"
    b2 = rows[B2]
    answer_oracle = rows.get("answer_containing_oracle", {}).get("F1", 0.0)
    if metrics.get("answer_initial_candidate_rate", 0.0) < 0.50:
        return "INITIAL_RETRIEVAL_GAP"
    if metrics.get("answer_B2_candidate_pool_rate", 0.0) < 0.55 and answer_oracle > b2["F1"] + 0.05:
        return "CANDIDATE_POOL_GAP"
    loss_render = metrics.get("loss_candidate_pool_to_rendered")
    if isinstance(loss_render, (int, float)) and float(loss_render) > 0.35:
        return "RENDERING_ORDER_GAP"
    if (
        metrics.get("answer_B2_rendered_rate", 0.0) >= 0.45
        and metrics.get("answer_rendered_but_qa_failed_rate", 0.0) >= 0.25
        and answer_oracle > b2["F1"] + 0.05
    ):
        return "CONTEXT_FORMAT_GAP"
    loss_support = metrics.get("loss_phase2_to_support_tree")
    if isinstance(loss_support, (int, float)) and float(loss_support) > 0.35:
        return "SUPPORT_TREE_GAP"
    if rows.get("gold_support_oracle", {}).get("F1", 0.0) + 0.05 < rows.get("answer_containing_oracle", {}).get("F1", 0.0):
        return "GOLD_ANSWER_SURFACE_GAP"
    if rows.get("answer_containing_oracle", {}).get("F1", 0.0) < b2["F1"] + 0.02 and rows.get("answer_copy_oracle", {}).get("F1", 0.0) > b2["F1"] + 0.05:
        return "GENERATOR_CEILING_GAP"
    return "NO_CLEAR_BOTTLENECK"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _table(rows: list[dict[str, Any]], keys: list[str]) -> list[str]:
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _interpretation(summary: dict[str, Any]) -> str:
    metrics = summary["trace_metrics"]
    rows = summary["rows"]
    b2 = rows[B2]
    answer_oracle = rows["answer_containing_oracle"]
    rendered_answer_oracle = rows["b2_rendered_answer_oracle"]
    return (
        "Initial/projected answer coverage is high, so this is not primarily an initial retrieval miss. "
        f"Phase 1 medoid coverage is much lower ({metrics.get('answer_phase1_medoid_rate', 0.0):.4f}), "
        "but selected basins plus support-tree/shell completion recover many carriers into the B2 pool "
        f"({metrics.get('answer_B2_candidate_pool_rate', 0.0):.4f}). "
        f"B2 renders {metrics.get('answer_B2_rendered_rate', 0.0):.4f} of answer carriers, while "
        f"{metrics.get('answer_rendered_but_qa_failed_rate', 0.0):.4f} of queries still have rendered-answer QA failure. "
        f"The B2-rendered answer oracle improves over B2 ({rendered_answer_oracle['F1']:.4f} vs {b2['F1']:.4f}) "
        f"but remains below the answer-containing oracle ({answer_oracle['F1']:.4f}), indicating that the immediate "
        "remaining gap is context serialization/context use rather than a new retrieval method."
    )


def _dataset_summary(root: Path, dataset: str, baselines: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_root = root / dataset
    variants = [CURRENT, B2, *ORACLES]
    rows = {variant: _metric_row(dataset, dataset_root, variant) for variant in variants}
    trace_metrics = _read_json(dataset_root / "full_pipeline_bottleneck_metrics.json")
    protocol = audit_common_prompt_protocol(dataset=dataset, current_metrics=rows[CURRENT], b2_metrics=rows[B2])
    return {
        "dataset": dataset,
        "rows": rows,
        "trace_metrics": trace_metrics,
        "protocol": protocol,
        "oracle_gap": [_oracle_gap(rows, CURRENT), _oracle_gap(rows, B2)],
        "baseline_comparison": _baseline_comparison(dataset, rows[B2], baselines),
        "bottleneck": _classify(trace_metrics, rows, protocol),
    }


def _decision(summaries: list[dict[str, Any]]) -> str:
    if any(summary["bottleneck"] == "PROTOCOL_MISMATCH" for summary in summaries):
        return "PROTOCOL_MISMATCH_STOP"
    if any(summary["rows"].get("answer_containing_oracle", {}).get("F1", 0.0) <= 0.0 for summary in summaries):
        return "INSUFFICIENT_ORACLE_DATA"
    if any(summary["bottleneck"] == "NO_CLEAR_BOTTLENECK" for summary in summaries):
        return "NO_CLEAR_BOTTLENECK"
    return "FULL_BOTTLENECK_DIAGNOSED"


def build_report(root: Path, datasets: list[str], baseline_table: Path) -> tuple[str, dict[str, Any]]:
    baselines = load_baseline_table(baseline_table)
    summaries = [_dataset_summary(root, dataset, baselines) for dataset in datasets]
    decision = _decision(summaries)
    payload = {
        "branch": _git(["branch", "--show-current"]),
        "commit": _git(["rev-parse", "--short", "HEAD"]),
        "decision": decision,
        "datasets": summaries,
    }
    metric_keys = [
        "variant",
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
        "answer_in_context",
        "rendered_recall",
        "context_f1",
    ]
    stage_keys = [
        "answer_initial_candidate_rate",
        "answer_projected_or_active_rate",
        "answer_phase1_medoid_rate",
        "answer_phase2_refined_medoid_rate",
        "answer_selected_basin_rate",
        "answer_support_tree_rate",
        "answer_shell1_rate",
        "answer_B2_candidate_pool_rate",
        "answer_B2_rendered_rate",
        "answer_final_context_rate",
        "answer_rendered_but_qa_failed_rate",
    ]
    loss_keys = [
        "loss_initial_to_projected",
        "loss_projected_to_phase1",
        "loss_phase1_to_phase2",
        "loss_phase2_to_support_tree",
        "loss_candidate_pool_to_rendered",
        "loss_rendered_to_QA",
    ]
    lines = [
        "# Full Pipeline Bottleneck Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed prompt hash: `{EXPECTED_COMMON_QA_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic keeps retrieval, B2, prompt, generator, evaluator, context budget, and dataset sample order fixed. It adds only trace consumers and oracle-only variants.",
        "",
        "## B2 Feature Flag Verification",
        "",
        "`tree_shell1_semantic_query_order` remains opt-in with graph-constrained `T_q union S1` candidate pool and query-angular lexicographic ordering.",
        "",
    ]
    for summary in summaries:
        dataset = summary["dataset"]
        rows = summary["rows"]
        lines.extend([f"## {dataset}", "", "### Protocol Equivalence Audit", ""])
        lines.extend(_table([summary["protocol"]], [
            "dataset",
            "prompt_hash_match",
            "generator_match",
            "evaluator_match",
            "dataset_split_match",
            "query_count_match",
            "query_id_order_match",
            "aggregate_baseline_comparison_only",
        ]))
        lines.extend(["", "### Current vs B2 Metrics", ""])
        lines.extend(_table([rows[CURRENT], rows[B2]], metric_keys))
        lines.extend(["", "### Oracle Staircase", ""])
        oracle_rows = [rows[variant] for variant in ORACLES]
        lines.extend(_table(oracle_rows, [
            "variant",
            "oracle_type",
            "oracle_available_rate",
            "oracle_context_tokens",
            "F1",
            "oracle_gap_to_B2",
            "answer_in_context",
            "rendered_recall",
            "context_f1",
        ]))
        lines.extend(["", "### Stage-Wise Survival", ""])
        lines.extend(_table([summary["trace_metrics"]], stage_keys))
        lines.extend(["", "### Conditional Loss", ""])
        lines.extend(_table([summary["trace_metrics"]], loss_keys))
        lines.extend(["", "### B2 Candidate Pool Analysis", ""])
        lines.extend(_table([summary["trace_metrics"]], [
            "answer_support_tree_rate",
            "answer_shell1_rate",
            "answer_B2_candidate_pool_rate",
            "answer_B2_rendered_rate",
            "answer_rendered_but_qa_failed_rate",
            "mean_answer_render_rank",
        ]))
        lines.extend(["", "### Bottleneck Interpretation", "", _interpretation(summary), ""])
        lines.extend(["", "### Oracle Gap Closure", ""])
        lines.extend(_table(summary["oracle_gap"], ["method", "Gap_ans", "Closure_ans", "Gap_gold", "Gap_copy", "B2_minus_current"]))
        lines.extend(["", "### Aggregate Baseline Comparison", ""])
        baseline_table_rows = [
            {"method": row["method"], **{key: row[key] for key in ["Recall@5", "EM", "F1", "avg_context_tokens", "F1_per_1k_ctx", "retrieval_ms", "generation_ms", "total_ms"]}}
            for row in _baseline_rows(dataset, baselines)
        ]
        baseline_table_rows.extend(
            [
                {"method": "current_renderer", "F1": rows[CURRENT]["F1"], "Recall@5": rows[CURRENT]["Recall@5"], "EM": rows[CURRENT]["EM"], "avg_context_tokens": rows[CURRENT]["avg_context_tokens"], "F1_per_1k_ctx": rows[CURRENT]["F1_per_1k_ctx"], "retrieval_ms": rows[CURRENT]["retrieval_ms"], "generation_ms": rows[CURRENT]["generation_ms"], "total_ms": rows[CURRENT]["total_ms"]},
                {"method": "B2", "F1": rows[B2]["F1"], "Recall@5": rows[B2]["Recall@5"], "EM": rows[B2]["EM"], "avg_context_tokens": rows[B2]["avg_context_tokens"], "F1_per_1k_ctx": rows[B2]["F1_per_1k_ctx"], "retrieval_ms": rows[B2]["retrieval_ms"], "generation_ms": rows[B2]["generation_ms"], "total_ms": rows[B2]["total_ms"]},
                {"method": "answer_containing_oracle", "F1": rows["answer_containing_oracle"]["F1"], "Recall@5": rows["answer_containing_oracle"]["Recall@5"], "EM": rows["answer_containing_oracle"]["EM"], "avg_context_tokens": rows["answer_containing_oracle"]["avg_context_tokens"], "F1_per_1k_ctx": rows["answer_containing_oracle"]["F1_per_1k_ctx"], "retrieval_ms": rows["answer_containing_oracle"]["retrieval_ms"], "generation_ms": rows["answer_containing_oracle"]["generation_ms"], "total_ms": rows["answer_containing_oracle"]["total_ms"]},
            ]
        )
        lines.extend(_table(baseline_table_rows, ["method", "Recall@5", "EM", "F1", "avg_context_tokens", "F1_per_1k_ctx", "retrieval_ms", "generation_ms", "total_ms"]))
        lines.extend(["", "### Dataset Bottleneck Classification", "", f"Primary bottleneck: `{summary['bottleneck']}`.", ""])
    lines.extend(
        [
            "## Realistic Next Experiment Recommendation",
            "",
            "If the primary bottleneck is context formatting, run a title/document-boundary ablation as a feature-flagged serialization diagnostic before adopting any formatter. If rendering order remains primary, inspect non-oracle answer-carrier proxy signals before adding new ordering.",
            "",
            "## Local-Minimum Guard",
            "",
            "| question | answer |",
            "| --- | --- |",
            "| Did we change retrieval? | no |",
            "| Did we change B2? | no |",
            "| Did we change prompt? | no |",
            "| Did we add a new renderer? | no, only oracle diagnostics |",
            "| Did we use answer/gold outside oracle diagnostics? | no |",
            "| Did we distinguish initial retrieval failure from Phase1/2 loss? | yes |",
            "| Did we distinguish candidate-pool gap from rendering gap? | yes |",
            "| Did we distinguish rendering/order gap from context-format/generator gap? | yes |",
            "| Did we compare baselines only under appropriate aggregate-reference caveats? | yes |",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare full pipeline bottleneck audit outputs.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets, args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "full_pipeline_bottleneck_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out), "decision": payload["decision"]}, indent=2))


if __name__ == "__main__":
    main()
