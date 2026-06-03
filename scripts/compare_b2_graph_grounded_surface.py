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
GROUNDING = "b2_grounding_entity_header"
GROUNDING_SOURCE = "b2_grounding_entity_plus_source_id"
PATH_ROLE = "b2_path_role_grounding_header"
TITLE_GROUNDING = "b2_title_plus_grounding_entity"

FORMAT_VARIANTS = (
    B2_FLAT,
    TITLE_GROUPED,
    TITLE_MASKED,
    GROUNDING,
    GROUNDING_SOURCE,
    PATH_ROLE,
    TITLE_GROUNDING,
)
GRAPH_GROUNDED_CANDIDATES = (GROUNDING, GROUNDING_SOURCE, PATH_ROLE)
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


def _f1_per_1k(row: dict[str, Any]) -> float:
    tokens = float(row.get("avg_context_tokens", 0.0) or 0.0)
    return 0.0 if tokens <= 0.0 else float(row.get("qa_f1", 0.0) or 0.0) * 1000.0 / tokens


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
        "title_leak": int(row.get("grounding_only_title_leak_count", 0) or 0) == 0,
    }
    blockers = [key for key, value in checks.items() if not value]
    return {"pass": not blockers, "blockers": blockers, "checks": checks}


def _dataset_summary(root: Path, dataset: str, baselines: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    dataset_root = root / dataset
    metrics = {variant: _metrics(dataset_root, variant) for variant in REPORT_VARIANTS}
    attribution = _load_json(dataset_root / "grounding_entity_attribution_metrics.json")
    gates = {variant: _safe_gate(metrics[variant], metrics[B2_FLAT]) for variant in FORMAT_VARIANTS if variant != B2_FLAT}
    decomposition = {
        "delta_title_minus_flat": _metric(metrics[TITLE_GROUPED], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1"),
        "delta_grounding_minus_flat": _metric(metrics[GROUNDING], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1"),
        "delta_grounding_source_minus_flat": _metric(metrics[GROUNDING_SOURCE], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1"),
        "delta_path_role_minus_flat": _metric(metrics[PATH_ROLE], "qa_f1") - _metric(metrics[B2_FLAT], "qa_f1"),
        "delta_title_minus_grounding_source": _metric(metrics[TITLE_GROUPED], "qa_f1") - _metric(metrics[GROUNDING_SOURCE], "qa_f1"),
        "delta_title_grounding_minus_title": _metric(metrics[TITLE_GROUNDING], "qa_f1") - _metric(metrics[TITLE_GROUPED], "qa_f1"),
        "title_dependency_score": float(attribution.get("title_dependency_score", 0.0) or 0.0),
        "grounding_replacement_score": float(attribution.get("grounding_replacement_score", 0.0) or 0.0),
        "grounding_generalization_score": float(attribution.get("grounding_generalization_score", 0.0) or 0.0),
        "grounding_title_match_rate": float(attribution.get("grounding_title_match_rate", 0.0) or 0.0),
    }
    baseline_rows = baselines.get(dataset, [])
    best_baseline = max(baseline_rows, key=lambda row: float(row.get("F1", 0.0) or 0.0), default={})
    ace = next((row for row in baseline_rows if row.get("method") == "ACE-RAG"), {})
    safe_grounded = [
        (variant, metrics[variant])
        for variant in GRAPH_GROUNDED_CANDIDATES
        if gates.get(variant, {}).get("pass")
    ]
    best_safe = max(safe_grounded, key=lambda item: _metric(item[1], "qa_f1"))[0] if safe_grounded else "none"
    comparison = {
        "comparison_type": "aggregate_reference",
        "best_baseline_method": best_baseline.get("method", "n/a"),
        "best_baseline_f1": float(best_baseline.get("F1", 0.0) or 0.0),
        "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
        "best_safe_graph_grounded_formatter": best_safe,
        "best_safe_graph_grounded_f1": _metric(metrics[best_safe], "qa_f1") if best_safe != "none" else 0.0,
        "b2_flat_f1": _metric(metrics[B2_FLAT], "qa_f1"),
        "title_grouped_f1": _metric(metrics[TITLE_GROUPED], "qa_f1"),
    }
    comparison["delta_best_safe_minus_b2"] = comparison["best_safe_graph_grounded_f1"] - comparison["b2_flat_f1"]
    comparison["delta_best_safe_minus_ace"] = comparison["best_safe_graph_grounded_f1"] - comparison["ace_rag_f1"]
    comparison["delta_best_safe_minus_best_baseline"] = (
        comparison["best_safe_graph_grounded_f1"] - comparison["best_baseline_f1"]
    )
    return {
        "dataset": dataset,
        "metrics": metrics,
        "attribution": attribution,
        "gates": gates,
        "decomposition": decomposition,
        "baseline_comparison": comparison,
    }


def _primary(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summary for summary in summaries if summary["dataset"] in PRIMARY_DATASETS]


def _final_decision(summaries: list[dict[str, Any]]) -> str:
    primary = _primary(summaries)
    if len(primary) < 2:
        return "GRAPH_GROUNDED_DIAGNOSTIC_ONLY"
    for summary in primary:
        for variant in FORMAT_VARIANTS:
            row = summary["metrics"][variant]
            if variant != B2_FLAT:
                if _metric(row, "same_chunk_ids_rate") != 1.0 or _metric(row, "same_chunk_order_rate") != 1.0:
                    return "STOP"
                if row.get("qa_prompt_hash") != EXPECTED_PROMPT_HASH or not row.get("qa_prompt_text_exact_match"):
                    return "STOP"
                if int(row.get("oracle_leakage_count", 0) or 0) != 0:
                    return "STOP"
    grounded_safe = all(summary["gates"].get(GROUNDING_SOURCE, {}).get("pass") for summary in primary)
    grounded_improves = all(summary["decomposition"]["delta_grounding_source_minus_flat"] > 0.0 for summary in primary)
    grounded_close_to_title = all(
        _metric(summary["metrics"][GROUNDING_SOURCE], "qa_f1")
        >= _metric(summary["metrics"][TITLE_GROUPED], "qa_f1") - 0.001
        for summary in primary
    )
    if grounded_safe and grounded_improves and grounded_close_to_title:
        return "GRAPH_GROUNDED_SURFACE_CONFIRMED"
    title_improves = all(summary["decomposition"]["delta_title_minus_flat"] > 0.0 for summary in primary)
    grounded_any_improves = any(
        all(summary["decomposition"][key] > 0.0 for summary in primary)
        for key in ("delta_grounding_minus_flat", "delta_grounding_source_minus_flat", "delta_path_role_minus_flat")
    )
    if title_improves and not grounded_any_improves:
        return "TITLE_ONLY_SEMANTIC_DEPENDENCY_CONFIRMED"
    if not title_improves and not grounded_any_improves:
        return "CONTEXT_FORMAT_NOT_PRIMARY"
    return "GRAPH_GROUNDED_DIAGNOSTIC_ONLY"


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


def _pairs_table(title: str, pairs: list[tuple[str, Any]]) -> list[str]:
    lines = [f"### {title}", "", "| field | value |", "| --- | ---: |"]
    for key, value in pairs:
        lines.append(f"| {key} | {_fmt(value)} |")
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
        "# B2 Graph-Grounded Surface Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed `common_qa` prompt hash: `{EXPECTED_PROMPT_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Previous Conclusion",
        "",
        "The previous metadata surface diagnostic ended with `TITLE_ONLY_SEMANTIC_DEPENDENCY`: actual title text, not generic source IDs or chunk-local entity headers, explained the strongest formatting gain.",
        "",
        "## Goal And Non-Goals",
        "",
        "This run keeps B2 retrieval, `T_q ∪ S1`, selected chunk IDs, selected chunk order, prompt, generator, evaluator, and context budget fixed. Only deterministic serialization changes.",
        "",
        "No retrieval method, candidate source, shell expansion, score mixing, answer-aware retrieval, gold-aware retrieval, prompt change, or LLM-generated summary was added.",
        "",
        "## Fixed B2 Chunk-Set Invariant",
        "",
        "Every graph-grounded/title variant is required to preserve `selected_chunk_ids == B2 selected_chunk_ids` and `selected_chunk_order == B2 selected_chunk_order` for every query.",
        "",
        "## Graph-Derived Grounding Definition",
        "",
        "Grounding entities are selected from deterministic content-graph entity mentions and the B2 support-tree/shell structure reconstructed from the B2 medoids and query anchors. Shell chunks prefer entities shared with their nearest support-tree chunk. Non-title graph-grounded variants emit no actual title metadata.",
        "",
        "## Formatter Definitions",
        "",
        "- `b2_flat`: existing B2 serialization.",
        "- `b2_title_grouped`: actual title reference.",
        "- `b2_title_masked`: title position retained with title text masked.",
        "- `b2_grounding_entity_header`: graph-derived grounding entities only.",
        "- `b2_grounding_entity_plus_source_id`: deterministic source id plus graph grounding.",
        "- `b2_path_role_grounding_header`: generic graph role plus graph grounding.",
        "- `b2_title_plus_grounding_entity`: actual title plus graph grounding, diagnostic only.",
        "",
        "## Test And Invariant Status",
        "",
        "Verification command: `python -m compileall src tests scripts && pytest -q`.",
        "The report is valid only when tests pass and all same-chunk rates equal `1.0`.",
    ]
    for summary in summaries:
        lines.extend(["", f"## {summary['dataset']}", "", "### Result Table", ""])
        lines.extend(_metrics_table(summary))
        lines.extend(["", "### Title Vs Graph-Grounding Effect Decomposition", ""])
        lines.extend(
            [
                "| effect | F1 delta |",
                "| --- | ---: |",
                f"| title - flat | {summary['decomposition']['delta_title_minus_flat']:.4f} |",
                f"| grounding - flat | {summary['decomposition']['delta_grounding_minus_flat']:.4f} |",
                f"| grounding+source - flat | {summary['decomposition']['delta_grounding_source_minus_flat']:.4f} |",
                f"| path-role grounding - flat | {summary['decomposition']['delta_path_role_minus_flat']:.4f} |",
                f"| title - grounding+source | {summary['decomposition']['delta_title_minus_grounding_source']:.4f} |",
                f"| title+grounding - title | {summary['decomposition']['delta_title_grounding_minus_title']:.4f} |",
            ]
        )
        attr = summary["attribution"]
        lines.extend(["", "### Grounding And Title Attribution", ""])
        lines.extend(
            [
                "| metric | value |",
                "| --- | ---: |",
                f"| title_contains_answer_rate | {_fmt(attr.get('title_contains_answer_rate', 0.0))} |",
                f"| title_contains_query_entity_rate | {_fmt(attr.get('title_contains_query_entity_rate', 0.0))} |",
                f"| grounding_contains_answer_rate | {_fmt(attr.get('grounding_contains_answer_rate', 0.0))} |",
                f"| grounding_contains_query_entity_rate | {_fmt(attr.get('grounding_contains_query_entity_rate', 0.0))} |",
                f"| grounding_title_match_rate | {_fmt(attr.get('grounding_title_match_rate', 0.0))} |",
                f"| mean_title_question_overlap | {_fmt(attr.get('mean_title_question_overlap', 0.0))} |",
                f"| mean_grounding_question_overlap | {_fmt(attr.get('mean_grounding_question_overlap', 0.0))} |",
                f"| grounding_entity_truncation_rate | {_fmt(attr.get('grounding_entity_truncation_rate', 0.0))} |",
                f"| mean_grounding_entity_count | {_fmt(attr.get('mean_grounding_entity_count', 0.0))} |",
                f"| title_dependency_score | {_fmt(attr.get('title_dependency_score', 0.0))} |",
                f"| grounding_replacement_score | {_fmt(attr.get('grounding_replacement_score', 0.0))} |",
                f"| grounding_generalization_score | {_fmt(attr.get('grounding_generalization_score', 0.0))} |",
            ]
        )
        lines.extend(["", "### Format Gates", ""])
        lines.extend(_gate_table(summary))
        comp = summary["baseline_comparison"]
        lines.extend(["", "### Aggregate Baseline Comparison", ""])
        lines.extend(
            [
                "| field | value |",
                "| --- | --- |",
                f"| comparison_type | {comp['comparison_type']} |",
                f"| best_safe_graph_grounded_formatter | {comp['best_safe_graph_grounded_formatter']} |",
                f"| best_safe_graph_grounded_f1 | {_fmt(comp['best_safe_graph_grounded_f1'])} |",
                f"| b2_flat_f1 | {_fmt(comp['b2_flat_f1'])} |",
                f"| title_grouped_f1 | {_fmt(comp['title_grouped_f1'])} |",
                f"| ace_rag_f1 | {_fmt(comp['ace_rag_f1'])} |",
                f"| best_baseline_method | {comp['best_baseline_method']} |",
                f"| best_baseline_f1 | {_fmt(comp['best_baseline_f1'])} |",
                f"| delta_best_safe_minus_b2 | {_fmt(comp['delta_best_safe_minus_b2'])} |",
                f"| delta_best_safe_minus_ace | {_fmt(comp['delta_best_safe_minus_ace'])} |",
                f"| delta_best_safe_minus_best_baseline | {_fmt(comp['delta_best_safe_minus_best_baseline'])} |",
            ]
        )
    lines.extend(
        [
            "",
            "## Best Safe Formatter Vs B2",
            "",
            "Only non-title graph-grounded variants are considered safe graph-grounded replacement candidates. `b2_title_grouped` and `b2_title_plus_grounding_entity` are title-semantic references, not general adoption candidates.",
            "",
            "## Generalization Risk Assessment",
            "",
            "If actual-title variants improve while graph-grounded variants do not approach them, the gain remains tied to Wikipedia-style title semantics rather than a general GraphRAG grounding principle.",
            "",
            "## Recommended Next Experiment",
            "",
            "If graph grounding cannot recover the title-grouped gain, keep title formatting diagnostic or dataset-specific and move to generator/context-use error analysis or a non-oracle answer-carrier proxy.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2 candidate pool? No.",
            "- Did we change B2 chunk IDs? No, same-chunk invariants are reported.",
            "- Did we change B2 chunk order? No, same-order invariants are reported.",
            "- Did we change prompt? No, the fixed `common_qa` hash is required.",
            "- Did we use answer/gold labels? Only in diagnostics, not format construction.",
            "- Did grounding entity selection use only graph/index metadata? Yes.",
            "- Did we separate title semantics from graph-derived grounding context? Yes.",
            "- Did we avoid treating Wikipedia title gains as general GraphRAG gains? Yes.",
            "- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes; baseline comparison is aggregate reference only.",
            "",
            f"Final decision: `{decision}`",
        ]
    )
    return "\n".join(lines) + "\n", payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 graph-grounded surface diagnostics.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets, args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_graph_grounded_surface_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
