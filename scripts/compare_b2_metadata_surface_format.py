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
TITLE_GROUPED = "b2_title_grouped"
TITLE_MASKED = "b2_title_masked"
CHUNK_ENTITY = "b2_chunk_entity_header"
SOURCE_PATH = "b2_source_path_header"
ENTITY_SOURCE = "b2_entity_plus_source_header"
TITLE_ENTITY = "b2_title_plus_entity_header"

FORMAT_VARIANTS = (
    B2_FLAT,
    TITLE_GROUPED,
    TITLE_MASKED,
    CHUNK_ENTITY,
    SOURCE_PATH,
    ENTITY_SOURCE,
    TITLE_ENTITY,
)
REPORT_VARIANTS = (CURRENT, B2_SOURCE, *FORMAT_VARIANTS)
PRIMARY_DATASETS = {"hotpotqa", "2wikimultihopqa"}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def _variant_dir(dataset_root: Path, variant: str) -> Path:
    if variant == CURRENT:
        return dataset_root / "entity_chunk_reference_current_renderer_production"
    if variant == B2_SOURCE:
        return dataset_root / "entity_chunk_reference_tree_shell1_semantic_query_order_production"
    return dataset_root / f"entity_chunk_reference_{variant}"


def _metrics(dataset_root: Path, variant: str) -> dict[str, Any]:
    path = _variant_dir(dataset_root, variant) / "runtime_metrics.json"
    row = _load_json(path)
    row["variant"] = variant
    row["missing"] = not path.exists()
    if "qa_f1" not in row and "mean_f1" in row:
        row["qa_f1"] = row["mean_f1"]
    if "em" not in row and "mean_exact_match" in row:
        row["em"] = row["mean_exact_match"]
    row.setdefault("avg_prompt_tokens", float(row.get("avg_context_tokens", 0.0)) + 65.0)
    row.setdefault("total_ms", float(row.get("retrieval_ms", 0.0)) + float(row.get("generation_ms", 0.0)))
    row["F1_per_1k_ctx"] = _f1_per_1k(row)
    return row


def _f1_per_1k(row: dict[str, Any]) -> float:
    tokens = float(row.get("avg_context_tokens", 0.0) or 0.0)
    if tokens <= 0.0:
        return 0.0
    return float(row.get("qa_f1", 0.0) or 0.0) * 1000.0 / tokens


def _read_baselines(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return {}
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = dict(row)
            for key, value in list(parsed.items()):
                if key in {"dataset", "method"}:
                    continue
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    parsed[key] = value
            by_dataset.setdefault(str(parsed["dataset"]), []).append(parsed)
    return by_dataset


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def _safe_gate(row: dict[str, Any], flat: dict[str, Any]) -> dict[str, Any]:
    if row.get("missing") or flat.get("missing"):
        return {"pass": False, "blockers": ["missing_metrics"], "checks": {}}
    checks = {
        "same_chunk_ids": _metric(row, "same_chunk_ids_rate") == 1.0,
        "same_chunk_order": _metric(row, "same_chunk_order_rate") == 1.0,
        "qa_f1": _metric(row, "qa_f1") >= _metric(flat, "qa_f1"),
        "answer_in_context": _metric(row, "answer_in_context") >= _metric(flat, "answer_in_context"),
        "rendered_recall": _metric(row, "rendered_recall") >= _metric(flat, "rendered_recall"),
        "context_f1": _metric(row, "context_f1") >= _metric(flat, "context_f1"),
        "tokens": _metric(row, "avg_context_tokens") <= _metric(flat, "avg_context_tokens") * 1.10,
        "generation_ms": _metric(row, "generation_ms") <= _metric(flat, "generation_ms") * 1.25,
        "prompt": row.get("qa_prompt_hash") == EXPECTED_PROMPT_HASH and bool(row.get("qa_prompt_text_exact_match")),
        "oracle_leakage": int(row.get("oracle_leakage_count", 0) or 0) == 0,
    }
    blockers = [key for key, value in checks.items() if not value]
    return {"pass": not blockers, "blockers": blockers, "checks": checks}


def _dataset_summary(root: Path, dataset: str, baselines: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    dataset_root = root / dataset
    metrics = {variant: _metrics(dataset_root, variant) for variant in REPORT_VARIANTS}
    attribution = _load_json(dataset_root / "metadata_surface_attribution_metrics.json")
    gates = {variant: _safe_gate(metrics[variant], metrics[B2_FLAT]) for variant in FORMAT_VARIANTS if variant != B2_FLAT}
    title_gain = _metric(metrics[TITLE_GROUPED], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1")
    entity_gain = _metric(metrics[CHUNK_ENTITY], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1")
    source_gain = _metric(metrics[SOURCE_PATH], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1")
    entity_source_gain = _metric(metrics[ENTITY_SOURCE], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1")
    title_entity_gain = _metric(metrics[TITLE_ENTITY], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1")
    best_safe = None
    safe_rows = [
        (variant, metrics[variant])
        for variant, gate in gates.items()
        if gate.get("pass") and variant != TITLE_ENTITY
    ]
    if safe_rows:
        best_safe = max(safe_rows, key=lambda item: _metric(item[1], "qa_f1"))[0]
    baseline_rows = baselines.get(dataset, [])
    best_baseline = max(baseline_rows, key=lambda row: float(row.get("F1", 0.0) or 0.0), default={})
    ace = next((row for row in baseline_rows if row.get("method") == "ACE-RAG"), {})
    comparison = {
        "comparison_type": "aggregate_reference",
        "best_baseline_method": best_baseline.get("method", "n/a"),
        "best_baseline_f1": float(best_baseline.get("F1", 0.0) or 0.0),
        "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
        "best_safe_formatter": best_safe or "none",
        "best_safe_formatter_f1": _metric(metrics[best_safe], "qa_f1") if best_safe else 0.0,
        "b2_flat_f1": _metric(metrics[B2_FLAT], "qa_f1"),
        "title_grouped_f1": _metric(metrics[TITLE_GROUPED], "qa_f1"),
    }
    comparison["delta_best_safe_minus_b2"] = comparison["best_safe_formatter_f1"] - comparison["b2_flat_f1"]
    comparison["delta_best_safe_minus_ace"] = comparison["best_safe_formatter_f1"] - comparison["ace_rag_f1"]
    comparison["delta_best_safe_minus_best_baseline"] = (
        comparison["best_safe_formatter_f1"] - comparison["best_baseline_f1"]
    )
    return {
        "dataset": dataset,
        "metrics": metrics,
        "attribution": attribution,
        "gates": gates,
        "decomposition": {
            "delta_title_minus_flat": title_gain,
            "delta_entity_minus_flat": entity_gain,
            "delta_source_minus_flat": source_gain,
            "delta_entity_source_minus_flat": entity_source_gain,
            "delta_title_minus_entity_source": _metric(metrics[TITLE_GROUPED], "qa_f1") - _metric(metrics[ENTITY_SOURCE], "qa_f1"),
            "delta_title_entity_minus_title": title_entity_gain - title_gain,
            "title_dependency_score": float(attribution.get("title_dependency_score", 0.0) or 0.0),
            "entity_replacement_score": float(attribution.get("entity_replacement_score", 0.0) or 0.0),
            "source_boundary_score": float(attribution.get("source_boundary_score", 0.0) or 0.0),
            "metadata_generalization_score": float(attribution.get("metadata_generalization_score", 0.0) or 0.0),
        },
        "baseline_comparison": comparison,
    }


def _all_primary(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summary for summary in summaries if summary["dataset"] in PRIMARY_DATASETS]


def _final_decision(summaries: list[dict[str, Any]]) -> str:
    primary = _all_primary(summaries)
    if len(primary) < 2:
        return "METADATA_FORMAT_DIAGNOSTIC_ONLY"
    for summary in primary:
        for variant, row in summary["metrics"].items():
            if variant in FORMAT_VARIANTS and variant != B2_FLAT:
                if _metric(row, "same_chunk_ids_rate") != 1.0 or _metric(row, "same_chunk_order_rate") != 1.0:
                    return "STOP"
                if row.get("qa_prompt_hash") != EXPECTED_PROMPT_HASH or not row.get("qa_prompt_text_exact_match"):
                    return "STOP"
                if int(row.get("oracle_leakage_count", 0) or 0) != 0:
                    return "STOP"
    entity_source_safe = all(summary["gates"].get(ENTITY_SOURCE, {}).get("pass") for summary in primary)
    entity_source_improves = all(summary["decomposition"]["delta_entity_source_minus_flat"] > 0.0 for summary in primary)
    title_improves = all(summary["decomposition"]["delta_title_minus_flat"] > 0.0 for summary in primary)
    metadata_approaches_title = all(
        _metric(summary["metrics"][ENTITY_SOURCE], "qa_f1") >= _metric(summary["metrics"][TITLE_GROUPED], "qa_f1")
        for summary in primary
    )
    if entity_source_safe and entity_source_improves and metadata_approaches_title:
        return "GENERAL_METADATA_FORMAT_CONFIRMED"
    metadata_any_improves = any(
        all(summary["decomposition"][key] > 0.0 for summary in primary)
        for key in ("delta_entity_minus_flat", "delta_source_minus_flat", "delta_entity_source_minus_flat")
    )
    if title_improves and not metadata_any_improves:
        return "TITLE_ONLY_SEMANTIC_DEPENDENCY"
    any_safe_improvement = any(
        all(
            summary["gates"].get(variant, {}).get("pass")
            and _metric(summary["metrics"][variant], "qa_f1") > _metric(summary["metrics"][B2_FLAT], "qa_f1")
            for summary in primary
        )
        for variant in (TITLE_GROUPED, TITLE_MASKED, CHUNK_ENTITY, SOURCE_PATH, ENTITY_SOURCE)
    )
    if not any_safe_improvement:
        return "CONTEXT_FORMAT_NOT_PRIMARY"
    return "METADATA_FORMAT_DIAGNOSTIC_ONLY"


def _metrics_table(summary: dict[str, Any]) -> list[str]:
    keys = [
        "variant",
        "em",
        "qa_f1",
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
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for variant in REPORT_VARIANTS:
        row = summary["metrics"][variant]
        if row.get("missing"):
            continue
        lines.append("| " + " | ".join(_fmt(row.get(key, "")) for key in keys) + " |")
    return lines


def _decomposition_table(summary: dict[str, Any]) -> list[str]:
    pairs = [
        ("title - flat", summary["decomposition"]["delta_title_minus_flat"]),
        ("entity - flat", summary["decomposition"]["delta_entity_minus_flat"]),
        ("source - flat", summary["decomposition"]["delta_source_minus_flat"]),
        ("entity+source - flat", summary["decomposition"]["delta_entity_source_minus_flat"]),
        ("title - entity+source", summary["decomposition"]["delta_title_minus_entity_source"]),
        ("title+entity - title", summary["decomposition"]["delta_title_entity_minus_title"]),
    ]
    lines = ["| effect | F1 delta |", "| --- | ---: |"]
    for name, value in pairs:
        lines.append(f"| {name} | {float(value):.4f} |")
    return lines


def _attribution_table(summary: dict[str, Any]) -> list[str]:
    attr = summary["attribution"]
    keys = [
        "title_contains_answer_rate",
        "title_contains_query_entity_rate",
        "entity_header_contains_answer_rate",
        "entity_header_contains_query_entity_rate",
        "mean_title_question_overlap",
        "mean_entity_question_overlap",
        "entity_header_truncation_rate",
        "source_path_equals_title_rate",
        "title_dependency_score",
        "entity_replacement_score",
        "metadata_generalization_score",
    ]
    lines = ["| metric | value |", "| --- | ---: |"]
    for key in keys:
        lines.append(f"| {key} | {_fmt(attr.get(key, 0.0))} |")
    return lines


def _baseline_table(summary: dict[str, Any]) -> list[str]:
    comp = summary["baseline_comparison"]
    keys = [
        "comparison_type",
        "best_safe_formatter",
        "best_safe_formatter_f1",
        "b2_flat_f1",
        "ace_rag_f1",
        "best_baseline_method",
        "best_baseline_f1",
        "delta_best_safe_minus_b2",
        "delta_best_safe_minus_ace",
        "delta_best_safe_minus_best_baseline",
    ]
    lines = ["| field | value |", "| --- | --- |"]
    for key in keys:
        lines.append(f"| {key} | {_fmt(comp.get(key, ''))} |")
    return lines


def _gate_table(summary: dict[str, Any]) -> list[str]:
    lines = ["| variant | pass | blockers |", "| --- | --- | --- |"]
    for variant, gate in summary["gates"].items():
        lines.append(f"| {variant} | {gate.get('pass')} | {', '.join(gate.get('blockers', [])) or 'none'} |")
    return lines


def build_report(root: Path, datasets: list[str], baseline_table: Path) -> tuple[str, dict[str, Any]]:
    baselines = _read_baselines(baseline_table)
    summaries = [_dataset_summary(root, dataset, baselines) for dataset in datasets]
    decision = _final_decision(summaries)
    payload = {
        "branch": _git(["branch", "--show-current"]),
        "commit": _git(["rev-parse", "--short", "HEAD"]),
        "decision": decision,
        "datasets": summaries,
    }
    lines = [
        "# B2 Metadata Surface Format Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed `common_qa` prompt hash: `{EXPECTED_PROMPT_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Previous Conclusion",
        "",
        "The previous boundary/title diagnostic ended with `TITLE_SEMANTIC_DEPENDENCY`: actual title text, not generic document boundaries, explained the title-grouped gain.",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic keeps B2 retrieval, the `T_q ∪ S1` candidate pool, selected chunk IDs, selected chunk order, prompt, generator, evaluator, and context budget fixed. Only deterministic context serialization changes.",
        "",
        "No retrieval method, candidate source, threshold, score mixing, global dense retrieval, answer-aware retrieval, or gold-aware retrieval was added.",
        "",
        "## Fixed B2 Chunk-Set Invariant",
        "",
        "All metadata/title/source/entity variants are required to preserve `selected_chunk_ids == B2 selected_chunk_ids` and `selected_chunk_order == B2 selected_chunk_order` for every query.",
        "",
        "## Formatter Definitions",
        "",
        "- `b2_flat`: existing B2 serialization.",
        "- `b2_title_grouped`: actual source title grouped reference.",
        "- `b2_title_masked`: title position retained with title text masked.",
        "- `b2_chunk_entity_header`: chunk-local graph/index text entities only, capped at five.",
        "- `b2_source_path_header`: non-title source path/id where available, otherwise deterministic source id.",
        "- `b2_entity_plus_source_header`: non-title source id plus chunk-local entities.",
        "- `b2_title_plus_entity_header`: actual title plus chunk-local entities, diagnostic only.",
        "",
        "## Test And Invariant Status",
        "",
        "Verification command: `python -m compileall src tests scripts && pytest -q`.",
        "The report should be treated as valid only with passing tests and all same-chunk rates equal to `1.0`.",
        "",
    ]
    for summary in summaries:
        lines.extend([f"## {summary['dataset']}", "", "### Result Table", ""])
        lines.extend(_metrics_table(summary))
        lines.extend(["", "### Title Vs Entity/Source Metadata Effect", ""])
        lines.extend(_decomposition_table(summary))
        lines.extend(["", "### Metadata Surface Attribution", ""])
        lines.extend(_attribution_table(summary))
        lines.extend(["", "### Format Gates", ""])
        lines.extend(_gate_table(summary))
        lines.extend(["", "### Aggregate Baseline Reference", ""])
        lines.extend(_baseline_table(summary))
        lines.append("")
    lines.extend(
        [
            "## Best Safe Formatter Vs B2",
            "",
            "A formatter is only considered safe if it preserves B2 chunk IDs/order, does not reduce answer coverage, rendered recall, or context F1, stays within the token and generation-time gates, and has no oracle leakage.",
            "",
            "## Generalization Risk Assessment",
            "",
            "If actual-title formats improve while entity/source metadata does not, the gain remains tied to Wikipedia-style title semantics rather than a general metadata reconstruction principle.",
            "",
            "## Recommended Next Experiment",
            "",
            "If metadata/entity surface variants do not recover the title-grouped gain, keep title formatting diagnostic or dataset-specific and move next to generator/context-use error analysis or non-oracle answer-carrier proxy design.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2 candidate pool? No.",
            "- Did we change B2 chunk IDs? No, same-chunk invariants are required and reported.",
            "- Did we change B2 chunk order? No, same-order invariants are required and reported.",
            "- Did we change prompt? No, the fixed `common_qa` hash is required.",
            "- Did we use answer/gold labels? Only in diagnostics, not format construction.",
            "- Did we use query-specific metadata selection? No.",
            "- Did we separate title semantics from general metadata/entity context? Yes, through title, masked-title, source-id, entity, and entity+source ablations.",
            "- Did we avoid treating Wikipedia title gains as general GraphRAG gains? Yes; aggregate comparisons are caveated and final labels distinguish title-only dependence from general metadata confirmation.",
            "- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes; baseline comparison is aggregate reference only.",
            "",
            f"Final decision: `{decision}`",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 metadata/entity surface context-format ablations.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets, args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_metadata_surface_format_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
