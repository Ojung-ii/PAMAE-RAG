#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.diagnostics.context_use_failures import (
    EXPECTED_COMMON_QA_HASH,
    FAILURE_CATEGORIES,
    analyze_context_use_failures,
    choose_context_use_decision,
    export_compact_examples,
    top_failure_categories,
)


CURRENT = "current_renderer"
B2 = "tree_shell1_semantic_query_order"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _git(args: list[str], fallback: str = "unknown") -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return fallback


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _qa_summary(path: Path) -> dict[str, Any]:
    rows = _read_jsonl(path)
    if not rows:
        return {
            "num_queries": 0,
            "em": 0.0,
            "f1": 0.0,
            "answer_in_context": 0.0,
            "rendered_recall": 0.0,
            "context_f1": 0.0,
            "avg_context_tokens": 0.0,
            "avg_prompt_tokens": 0.0,
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
            "total_ms": 0.0,
            "prompt_hash": None,
            "prompt_exact": False,
        }
    prompt_hashes = {
        row.get("diagnostics", {}).get("qa_prompt_hash")
        for row in rows
        if isinstance(row.get("diagnostics"), dict)
    }
    prompt_exact = all(
        bool(row.get("diagnostics", {}).get("qa_prompt_text_exact_match"))
        for row in rows
        if isinstance(row.get("diagnostics"), dict)
    )
    retrieval_ms = [_float(row.get("retrieval_ms")) for row in rows if row.get("retrieval_ms") is not None]
    generation_ms = [_float(row.get("generation_ms")) for row in rows if row.get("generation_ms") is not None]
    return {
        "num_queries": len(rows),
        "em": _mean([_float(row.get("exact_match")) for row in rows]),
        "f1": _mean([_float(row.get("f1")) for row in rows]),
        "answer_in_context": _mean([_float(row.get("answer_coverage")) for row in rows]),
        "rendered_recall": _mean([_float(row.get("context_recall")) for row in rows]),
        "context_f1": _mean([_float(row.get("context_f1")) for row in rows]),
        "avg_context_tokens": _mean([_float(row.get("context_tokens")) for row in rows]),
        "avg_prompt_tokens": _mean([_float(row.get("context_tokens")) + 65.0 for row in rows]),
        "retrieval_ms": _mean(retrieval_ms),
        "generation_ms": _mean(generation_ms),
        "total_ms": _mean(retrieval_ms) + _mean(generation_ms),
        "prompt_hash": next(iter(prompt_hashes)) if len(prompt_hashes) == 1 else None,
        "prompt_exact": prompt_exact,
    }


def _float(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _source_paths(dataset_root: Path) -> dict[str, Path]:
    manifest = _read_json(dataset_root / "source_paths.json")
    if manifest:
        return {key: Path(value) for key, value in manifest.items() if key not in {"dataset", "max_queries"}}
    return {
        "input": dataset_root / "inputs" / "examples_500.jsonl",
        "current_qa": dataset_root / "entity_chunk_reference_current_renderer" / "qa.jsonl",
        "current_retrieval": dataset_root / "entity_chunk_reference_current_renderer" / "retrieval_trace.jsonl",
        "b2_qa": dataset_root / "entity_chunk_reference_tree_shell1_semantic_query_order" / "qa.jsonl",
        "b2_retrieval": dataset_root / "entity_chunk_reference_tree_shell1_semantic_query_order" / "retrieval_trace.jsonl",
        "answer_containing_oracle_qa": dataset_root / "entity_chunk_reference_answer_containing_oracle" / "qa.jsonl",
        "answer_copy_oracle_qa": dataset_root / "entity_chunk_reference_answer_copy_oracle" / "qa.jsonl",
        "b2_rendered_answer_oracle_qa": dataset_root / "entity_chunk_reference_b2_rendered_answer_oracle" / "qa.jsonl",
        "title_grouped_prior_qa": Path(""),
    }


def _load_baseline(path: Path | None) -> dict[str, list[dict[str, str]]]:
    if path is None or not path.exists():
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(str(row.get("dataset", "")), []).append(dict(row))
    return out


def _baseline_table(dataset: str, rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return [
            "| comparison_type | status |",
            "| --- | --- |",
            "| aggregate_reference | baseline CSV unavailable |",
        ]
    lines = ["| method | F1 | avg_context_tokens | retrieval_ms |", "| --- | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("method", "")),
                    _fmt(_float_str(row.get("F1"))),
                    _fmt(_float_str(row.get("avg_context_tokens"))),
                    _fmt(_float_str(row.get("retrieval_ms"))),
                ]
            )
            + " |"
        )
    return lines


def _float_str(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _metrics_table(rows: list[dict[str, Any]]) -> list[str]:
    keys = [
        "variant",
        "num_queries",
        "em",
        "f1",
        "answer_in_context",
        "rendered_recall",
        "context_f1",
        "avg_context_tokens",
        "retrieval_ms",
        "generation_ms",
        "total_ms",
    ]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key, "")) for key in keys) + " |")
    return lines


def _taxonomy_table(distribution: Mapping[str, Any]) -> list[str]:
    lines = ["| category | count |", "| --- | ---: |"]
    for category in FAILURE_CATEGORIES:
        lines.append(f"| {category} | {int(distribution.get(category, 0) or 0)} |")
    return lines


def build_dataset_analysis(dataset: str, dataset_root: Path) -> dict[str, Any]:
    paths = _source_paths(dataset_root)
    required = ["input", "b2_qa", "b2_retrieval"]
    missing = [key for key in required if not paths.get(key) or not paths[key].exists()]
    if missing:
        return {
            "dataset": dataset,
            "missing": missing,
            "aggregate": {"num_queries": 0, "failure_taxonomy_distribution": {}},
            "metrics": [],
        }
    result = analyze_context_use_failures(
        input_path=paths["input"],
        b2_retrieval_path=paths["b2_retrieval"],
        b2_qa_path=paths["b2_qa"],
        answer_oracle_qa_path=paths.get("answer_containing_oracle_qa"),
        answer_copy_oracle_qa_path=paths.get("answer_copy_oracle_qa"),
        b2_rendered_answer_oracle_qa_path=paths.get("b2_rendered_answer_oracle_qa"),
        title_grouped_qa_path=paths.get("title_grouped_prior_qa"),
    )
    _write_jsonl(dataset_root / "context_use_failure_trace.jsonl", result.rows)
    metrics = [
        {"variant": CURRENT, **_qa_summary(paths.get("current_qa", Path("")))},
        {"variant": B2, **_qa_summary(paths["b2_qa"])},
        {"variant": "answer_containing_oracle", **_qa_summary(paths.get("answer_containing_oracle_qa", Path("")))},
        {"variant": "answer_copy_oracle", **_qa_summary(paths.get("answer_copy_oracle_qa", Path("")))},
        {"variant": "b2_rendered_answer_oracle", **_qa_summary(paths.get("b2_rendered_answer_oracle_qa", Path("")))},
    ]
    payload = {
        "dataset": dataset,
        "missing": [],
        "source_paths": {key: str(value) for key, value in paths.items()},
        "aggregate": result.aggregate,
        "metrics": metrics,
    }
    (dataset_root / "context_use_failure_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    export_compact_examples(dataset_root / "examples" / f"{dataset}_context_use_examples.md", result.rows)
    return payload


def _dataset_roots(root: Path, datasets: list[str]) -> dict[str, Path]:
    if datasets:
        return {dataset: root / dataset for dataset in datasets}
    return {path.name: path for path in sorted(root.iterdir()) if path.is_dir()}


def build_report(root: Path, datasets: list[str], baseline_table: Path | None) -> tuple[str, dict[str, Any]]:
    dataset_roots = _dataset_roots(root, datasets)
    analyses = [build_dataset_analysis(dataset, dataset_root) for dataset, dataset_root in dataset_roots.items()]
    aggregate_by_dataset = {
        row["dataset"]: row["aggregate"]
        for row in analyses
        if not row.get("missing") and int(row.get("aggregate", {}).get("num_queries", 0)) > 0
    }
    decision = choose_context_use_decision(aggregate_by_dataset)
    baselines = _load_baseline(baseline_table)
    payload = {
        "branch": _git(["branch", "--show-current"]),
        "commit": _git(["rev-parse", "--short", "HEAD"]),
        "decision": decision,
        "datasets": analyses,
        "baseline_table_available": bool(baselines),
    }
    lines = [
        "# B2 Context-Use Failure Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed `common_qa` prompt hash: `{EXPECTED_COMMON_QA_HASH}`",
        f"- Decision label: `{decision}`",
        "",
        "## Previous Method State Summary",
        "",
        "- Default remains `current_renderer`.",
        "- Validated opt-in B2 remains `tree_shell1_semantic_query_order`.",
        "- Title, metadata/entity, graph-grounded surface variants, and oracle renderers remain diagnostic-only.",
        "",
        "## Goal And Non-Goals",
        "",
        "This report diagnoses why QA fails when B2 already renders answer-bearing context. It does not change retrieval, B2 candidate pool, B2 rendered chunk IDs/order, prompt, generator, evaluator, context budget, or dataset order.",
        "",
        "## Fixed B2/Prompt Invariants",
        "",
        "- B2 candidate pool remains `T_q union S1`.",
        "- B2 ordering remains query-angular lexicographic inside the graph-defined pool.",
        "- Oracle rows are used only as diagnostics.",
        "- Existing title-grouped rows are used only as prior metadata, not as a method variant.",
        "",
        "## Secondary Dataset Availability",
        "",
        "MuSiQue and PopQA are not treated as method failures when matching B2/oracle/common-prompt artifacts or NV-Embed-v2 cache metadata are unavailable. This report's primary diagnosed datasets are the explicitly requested `hotpotqa` and `2wikimultihopqa` roots.",
        "",
    ]
    for analysis in analyses:
        dataset = analysis["dataset"]
        lines.extend([f"## {dataset}", ""])
        if analysis.get("missing"):
            lines.extend([f"Missing required artifacts: `{analysis['missing']}`", ""])
            continue
        lines.extend(["### Current Vs B2 Metrics", "", *_metrics_table(analysis["metrics"][:2]), ""])
        lines.extend(["### Oracle Staircase", "", *_metrics_table(analysis["metrics"][2:]), ""])
        aggregate = analysis["aggregate"]
        lines.extend(
            [
                "### Answer-In-Context Failure Rates",
                "",
                "| metric | value |",
                "| --- | ---: |",
                f"| b2_f1 | {_fmt(float(aggregate.get('b2_f1', 0.0)))} |",
                f"| b2_answer_in_context_rate | {_fmt(float(aggregate.get('b2_answer_in_context_rate', 0.0)))} |",
                f"| answer_in_context_but_f1_zero_rate | {_fmt(float(aggregate.get('answer_in_context_but_f1_zero_rate', 0.0)))} |",
                f"| answer_in_context_but_insufficient_rate | {_fmt(float(aggregate.get('answer_in_context_but_insufficient_rate', 0.0)))} |",
                f"| answer_in_context_wrong_entity_rate | {_fmt(float(aggregate.get('answer_in_context_wrong_entity_rate', 0.0)))} |",
                f"| multiple_plausible_answers_rate | {_fmt(float(aggregate.get('multiple_plausible_answers_rate', 0.0)))} |",
                f"| answer_late_in_context_rate | {_fmt(float(aggregate.get('answer_late_in_context_rate', 0.0)))} |",
                f"| mean_answer_chunk_rank_when_failed | {_fmt(float(aggregate.get('mean_answer_chunk_rank_when_failed', 0.0)))} |",
                f"| mean_answer_token_offset_when_failed | {_fmt(float(aggregate.get('mean_answer_token_offset_when_failed', 0.0)))} |",
                f"| title_needed_prior_success_rate | {_fmt(float(aggregate.get('title_needed_prior_success_rate', 0.0)))} |",
                f"| answer_containing_oracle_success_rate | {_fmt(float(aggregate.get('answer_containing_oracle_success_rate', 0.0)))} |",
                f"| answer_copy_oracle_success_rate | {_fmt(float(aggregate.get('answer_copy_oracle_success_rate', 0.0)))} |",
                "",
            ]
        )
        lines.extend(["### Failure Taxonomy Distribution", "", *_taxonomy_table(aggregate.get("failure_taxonomy_distribution", {})), ""])
        top = ", ".join(f"{name}={count}" for name, count in top_failure_categories(aggregate))
        lines.extend(["### Qualitative Examples Summary", "", f"Compact examples were written under `{root / dataset / 'examples'}`. Top categories: {top or 'n/a'}.", ""])
        lines.extend(["### Common Prompt Native Aggregate Baselines", "", *_baseline_table(dataset, baselines.get(dataset, [])), ""])
    lines.extend(
        [
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2? No.",
            "- Did we change prompt? No; prompt hash is checked in QA rows.",
            "- Did we add a new renderer? No.",
            "- Did we use answer/gold outside diagnostics? No; answer/gold are used only to classify failures and oracle gaps.",
            "- Did we distinguish context-use failure from retrieval failure? Yes; `A_ANSWER_NOT_IN_CONTEXT` is separated from answer-present categories.",
            "- Did we avoid adopting title_grouped or metadata variants? Yes; title prior is metadata only.",
            "- Did we keep exported examples compact? Yes; examples contain excerpts/sentences, not full trace payloads.",
            "",
            "## Recommended Next Experiment",
            "",
            "Inspect the dominant failure categories with the compact examples. If wrong-entity or isolated-answer cases dominate, focus on generator/context-use behavior and subject disambiguation before changing retrieval.",
            "",
            f"Final decision: `{decision}`",
        ]
    )
    return "\n".join(lines) + "\n", payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 context-use failure diagnostics.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--baseline-table", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets, args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_context_use_failure_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
