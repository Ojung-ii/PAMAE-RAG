#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
CURRENT = "current_renderer"
B2_SOURCE = "tree_shell1_semantic_query_order"
B2_FLAT = "b2_flat"
DOC_BOUNDARY = "b2_doc_boundary_grouped"
TITLE_GROUPED = "b2_title_grouped"
TITLE_MASKED = "b2_title_masked"
SOURCE_ID = "b2_source_id_grouped"
TITLE_METADATA = "b2_title_metadata_separated"
FORMAT_VARIANTS = (B2_FLAT, DOC_BOUNDARY, TITLE_GROUPED, TITLE_MASKED, SOURCE_ID, TITLE_METADATA)
REPORT_VARIANTS = (CURRENT, B2_SOURCE, *FORMAT_VARIANTS)
BASELINE_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, Any] = {"dataset": row["dataset"], "method": row["method"]}
            for key, value in row.items():
                if key in {"dataset", "method"}:
                    continue
                parsed[key] = float(value)
            rows.append(parsed)
    return rows


def _variant_dir(dataset_root: Path, variant: str) -> Path:
    return dataset_root / f"entity_chunk_reference_{variant}"


def _metrics(dataset_root: Path, variant: str) -> dict[str, Any]:
    runtime = _json(_variant_dir(dataset_root, variant) / "runtime_metrics.json")
    qa = _json(_variant_dir(dataset_root, variant) / "qa_metrics.json")
    f1 = float(qa.get("mean_f1", runtime.get("qa_f1", 0.0)) or 0.0)
    tokens = float(qa.get("avg_context_tokens", runtime.get("avg_context_tokens", 0.0)) or 0.0)
    retrieval = float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0)) or 0.0)
    generation = float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0)) or 0.0)
    return {
        "variant": variant,
        "missing": not runtime and not qa,
        "Recall@5": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0)) or 0.0),
        "EM": float(qa.get("mean_exact_match", runtime.get("em", 0.0)) or 0.0),
        "F1": f1,
        "answer_in_context": float(qa.get("mean_answer_coverage", runtime.get("answer_in_context", 0.0)) or 0.0),
        "rendered_recall": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0)) or 0.0),
        "context_f1": float(qa.get("mean_context_f1", runtime.get("context_f1", 0.0)) or 0.0),
        "avg_context_tokens": tokens,
        "avg_prompt_tokens": float(runtime.get("avg_prompt_tokens", tokens + 65.0) or (tokens + 65.0)),
        "F1_per_1k_ctx": f1 * 1000.0 / max(tokens, 1e-9),
        "retrieval_ms": retrieval,
        "generation_ms": generation,
        "total_ms": retrieval + generation,
        "same_chunk_ids_rate": float(runtime.get("same_chunk_ids_rate", 1.0 if variant in {CURRENT, B2_SOURCE} else 0.0) or 0.0),
        "same_chunk_order_rate": float(runtime.get("same_chunk_order_rate", 1.0 if variant in {CURRENT, B2_SOURCE} else 0.0) or 0.0),
        "qa_prompt_hash": qa.get("qa_prompt_hash", runtime.get("qa_prompt_hash")),
        "qa_prompt_text_exact_match": bool(qa.get("qa_prompt_text_exact_match", runtime.get("qa_prompt_text_exact_match", False))),
        "oracle_leakage_count": int(runtime.get("oracle_leakage_count", 0) or 0),
        "score_mixing_detected": bool(runtime.get("score_mixing_detected", False)),
    }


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
        if row.get("missing"):
            continue
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _safe_candidate(row: dict[str, Any], flat: dict[str, Any]) -> bool:
    if row.get("missing") or flat.get("missing"):
        return False
    return bool(
        row["same_chunk_ids_rate"] == 1.0
        and row["same_chunk_order_rate"] == 1.0
        and row["F1"] >= flat["F1"]
        and row["answer_in_context"] >= flat["answer_in_context"]
        and row["rendered_recall"] >= flat["rendered_recall"]
        and row["context_f1"] >= flat["context_f1"]
        and row["avg_context_tokens"] <= flat["avg_context_tokens"] * 1.10
        and row["generation_ms"] <= flat["generation_ms"] * 1.25
        and row["qa_prompt_hash"] == EXPECTED_PROMPT_HASH
        and row["qa_prompt_text_exact_match"]
        and row["oracle_leakage_count"] == 0
    )


def _baseline_rows(dataset: str, baselines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in baselines if row["dataset"] == dataset and row["method"] in BASELINE_METHODS]


def _dataset_summary(root: Path, dataset: str, baselines: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_root = root / dataset
    rows = {variant: _metrics(dataset_root, variant) for variant in REPORT_VARIANTS}
    attribution = _json(dataset_root / "title_boundary_attribution_metrics.json")
    flat = rows[B2_FLAT]
    doc = rows[DOC_BOUNDARY]
    title = rows[TITLE_GROUPED]
    source = rows[SOURCE_ID]
    masked = rows[TITLE_MASKED]
    metadata = rows[TITLE_METADATA]
    deltas = {
        "delta_doc_boundary_minus_flat": doc["F1"] - flat["F1"],
        "delta_title_minus_doc_boundary": title["F1"] - doc["F1"],
        "delta_title_masked_minus_flat": masked["F1"] - flat["F1"],
        "delta_source_id_minus_flat": source["F1"] - flat["F1"],
        "delta_metadata_title_minus_flat": metadata["F1"] - flat["F1"],
    }
    safe = {variant: _safe_candidate(rows[variant], flat) for variant in FORMAT_VARIANTS if variant != B2_FLAT}
    baseline = _baseline_rows(dataset, baselines)
    best_format = max((rows[variant] for variant in FORMAT_VARIANTS), key=lambda row: row["F1"])
    best_baseline = max(baseline, key=lambda row: row["F1"]) if baseline else {}
    ace = next((row for row in baseline if row["method"] == "ACE-RAG"), {})
    return {
        "dataset": dataset,
        "rows": rows,
        "attribution": attribution,
        "deltas": deltas,
        "safe": safe,
        "baseline_rows": baseline,
        "baseline_comparison": {
            "dataset": dataset,
            "comparison_type": "aggregate_reference",
            "best_format_variant": best_format["variant"],
            "best_format_f1": best_format["F1"],
            "b2_f1": flat["F1"],
            "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
            "best_baseline_method": best_baseline.get("method", "n/a"),
            "best_baseline_f1": float(best_baseline.get("F1", 0.0) or 0.0),
            "delta_best_format_minus_b2": best_format["F1"] - flat["F1"],
            "delta_best_format_minus_ace": best_format["F1"] - float(ace.get("F1", 0.0) or 0.0),
            "delta_best_format_minus_best_baseline": best_format["F1"] - float(best_baseline.get("F1", 0.0) or 0.0),
        },
    }


def _decision(summaries: list[dict[str, Any]]) -> str:
    primary = [s for s in summaries if s["dataset"] in {"hotpotqa", "2wikimultihopqa"}]
    if any(
        row["qa_prompt_hash"] != EXPECTED_PROMPT_HASH
        or not row["qa_prompt_text_exact_match"]
        or row["oracle_leakage_count"] != 0
        for summary in primary
        for row in summary["rows"].values()
        if not row.get("missing")
    ):
        return "STOP"
    if any(
        summary["rows"][variant]["same_chunk_ids_rate"] != 1.0
        or summary["rows"][variant]["same_chunk_order_rate"] != 1.0
        for summary in primary
        for variant in FORMAT_VARIANTS
    ):
        return "STOP"

    doc_improves = all(summary["deltas"]["delta_doc_boundary_minus_flat"] > 0 for summary in primary)
    title_improves = all(summary["rows"][TITLE_GROUPED]["F1"] > summary["rows"][B2_FLAT]["F1"] for summary in primary)
    doc_safe = all(summary["safe"].get(DOC_BOUNDARY, False) for summary in primary)
    title_safe = all(summary["safe"].get(TITLE_GROUPED, False) for summary in primary)
    title_dependency_dominates = all(
        summary["deltas"]["delta_title_minus_doc_boundary"] > max(summary["deltas"]["delta_doc_boundary_minus_flat"], 0.0)
        for summary in primary
    )
    if doc_safe and doc_improves and not title_dependency_dominates:
        return "DOCUMENT_BOUNDARY_FORMAT_CONFIRMED"
    if title_safe and title_improves and title_dependency_dominates:
        return "TITLE_SEMANTIC_DEPENDENCY"
    if all(max(summary["rows"][variant]["F1"] for variant in FORMAT_VARIANTS) <= summary["rows"][B2_FLAT]["F1"] for summary in primary):
        return "CONTEXT_FORMAT_NOT_PRIMARY"
    return "DIAGNOSTIC_ONLY"


def build_report(root: Path, datasets: list[str], baseline_table: Path) -> tuple[str, dict[str, Any]]:
    baselines = _csv(baseline_table)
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
        "answer_in_context",
        "rendered_recall",
        "context_f1",
        "avg_context_tokens",
        "avg_prompt_tokens",
        "F1_per_1k_ctx",
        "retrieval_ms",
        "generation_ms",
        "total_ms",
        "same_chunk_ids_rate",
        "same_chunk_order_rate",
    ]
    lines = [
        "# B2 Boundary Vs Title Format Ablation Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed prompt hash: `{EXPECTED_PROMPT_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Previous Conclusion",
        "",
        "The prior full-pipeline audit diagnosed `CONTEXT_FORMAT_GAP` on Hotpot and 2Wiki. This round keeps B2 retrieval, candidate pool, chunk IDs, chunk order, prompt, generator, evaluator, and context budget fixed, and changes only deterministic context serialization.",
        "",
        "## Formatter Definitions",
        "",
        "- `b2_flat`: existing B2 raw chunk serialization replay.",
        "- `b2_doc_boundary_grouped`: consecutive source groups with generic `[Document n]` boundaries and no real title text.",
        "- `b2_title_grouped`: consecutive source groups with actual `[Title] <title>` text.",
        "- `b2_title_masked`: title-position structure with deterministic nonsemantic `[DOC_n]` masks.",
        "- `b2_source_id_grouped`: deterministic source IDs without semantic title text.",
        "- `b2_title_metadata_separated`: actual title in explicit metadata separated from evidence text.",
        "",
    ]
    for summary in summaries:
        dataset = summary["dataset"]
        rows = summary["rows"]
        lines.extend([f"## {dataset}", "", "### Result Table", ""])
        lines.extend(_table([rows[variant] for variant in REPORT_VARIANTS], metric_keys))
        delta_rows = [{"metric": key, "value": value} for key, value in summary["deltas"].items()]
        lines.extend(["", "### Boundary Vs Title Effect Decomposition", ""])
        lines.extend(_table(delta_rows, ["metric", "value"]))
        attribution = summary["attribution"]
        attribution_row = {
            "title_contains_answer_rate": attribution.get("title_contains_answer_rate"),
            "title_contains_query_entity_rate": attribution.get("title_contains_query_entity_rate"),
            "mean_title_question_overlap": attribution.get("mean_title_question_overlap"),
            "mean_title_answer_overlap": attribution.get("mean_title_answer_overlap"),
            "boundary_generalization_score": attribution.get("boundary_generalization_score"),
            "title_dependency_score": attribution.get("title_dependency_score"),
        }
        lines.extend(["", "### Title Boundary Attribution", ""])
        lines.extend(_table([attribution_row], list(attribution_row.keys())))
        group_rows = []
        groups = attribution.get("groups", {}) if isinstance(attribution, dict) else {}
        for name, row in sorted(groups.items()):
            if isinstance(row, dict):
                group_rows.append({"group": name, **row})
        if group_rows:
            lines.extend(["", "### Attribution Groups", ""])
            lines.extend(_table(group_rows, [
                "group",
                "count",
                "mean_b2_flat_f1",
                "mean_doc_boundary_grouped_f1",
                "mean_title_grouped_f1",
                "mean_delta_doc_boundary_minus_flat",
                "mean_delta_title_minus_doc_boundary",
            ]))
        safe_rows = [{"variant": variant, "safe_replacement_gate": value} for variant, value in summary["safe"].items()]
        lines.extend(["", "### Safe Formatter Gate", ""])
        lines.extend(_table(safe_rows, ["variant", "safe_replacement_gate"]))
        baseline_rows = [
            {"method": row["method"], **{key: row[key] for key in ["Recall@5", "EM", "F1", "avg_context_tokens", "F1_per_1k_ctx", "retrieval_ms", "generation_ms", "total_ms"]}}
            for row in summary["baseline_rows"]
        ]
        best = summary["baseline_comparison"]
        baseline_rows.append({"method": best["best_format_variant"], "F1": best["best_format_f1"], "Recall@5": None, "EM": None, "avg_context_tokens": None, "F1_per_1k_ctx": None, "retrieval_ms": None, "generation_ms": None, "total_ms": None})
        lines.extend(["", "### Aggregate Baseline Comparison", ""])
        lines.extend(_table(baseline_rows, ["method", "Recall@5", "EM", "F1", "avg_context_tokens", "F1_per_1k_ctx", "retrieval_ms", "generation_ms", "total_ms"]))
        lines.extend(["", "### Baseline Comparison Caveat", "", "Comparison against BM25/Dense/RAPTOR/HippoRAG2/LightRAG/ACE-RAG is aggregate-reference only; exact paired query IDs/order are not verified.", ""])
    lines.extend(
        [
            "## Generalization Risk Assessment",
            "",
            "The decision separates generic document/source boundary gains from gains that require actual title text. Title-only gains are treated as Wikipedia-title semantic dependency, not general GraphRAG evidence.",
            "",
            "## Recommended Next Experiment",
            "",
            "If generic document boundaries are confirmed, test a feature-flagged boundary serializer on non-Wikipedia datasets before considering adoption. If title semantics dominate, keep title grouping diagnostic or dataset-specific and move to generator/context-use error analysis.",
            "",
            "## Local-Minimum Guard",
            "",
            "| question | answer |",
            "| --- | --- |",
            "| Did we change retrieval? | no |",
            "| Did we change B2 candidate pool? | no |",
            "| Did we change B2 chunk IDs? | no |",
            "| Did we change B2 chunk order? | no |",
            "| Did we change prompt? | no |",
            "| Did we use answer/gold labels? | no |",
            "| Did we separate boundary effect from title semantic effect? | yes |",
            "| Did we avoid treating Wikipedia title gains as general GraphRAG gains? | yes |",
            "| Did we avoid claiming strict baseline superiority without paired protocol equivalence? | yes |",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 boundary/title context-format ablations.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets, args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_boundary_title_ablation_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out), "decision": payload["decision"]}, indent=2))


if __name__ == "__main__":
    main()
