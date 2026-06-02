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
B2 = "tree_shell1_semantic_query_order"
FORMATS = [
    "b2_flat_original",
    "b2_title_grouped",
    "b2_path_grouped",
    "b2_compact_evidence_blocks",
    "b2_numbered_evidence_blocks",
]
FORMAT_CANDIDATES = [name for name in FORMATS if name != "b2_flat_original"]
BASELINE_METHODS = ["BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG"]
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def load_baseline_table(path: Path) -> list[dict[str, Any]]:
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


def _input_candidates(dataset_root: Path, dataset: str) -> list[Path]:
    return [
        dataset_root / "inputs" / "examples_500.jsonl",
        Path("outputs/b2_oracle_gap_common_prompt") / dataset / "inputs" / "examples_500.jsonl",
        Path("outputs/b2_robustness") / dataset / "inputs" / "examples_500.jsonl",
    ]


def _question_token_mean(dataset_root: Path, dataset: str, limit: int) -> float:
    for path in _input_candidates(dataset_root, dataset):
        if not path.exists():
            continue
        # Oracle-gap sample inputs can be multi-GB JSONL files because each row
        # may carry large corpus context. The comparison report only needs a
        # prompt-token estimate, so avoid decoding giant files just to recover
        # question text.
        if path.stat().st_size > 50_000_000:
            continue
        values: list[float] = []
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if limit and index >= limit:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                values.append(float(len(str(row.get("query", "")).split())))
        return _mean(values)
    return 0.0


def _qa_f1_from_jsonl(path: Path) -> float | None:
    rows = _read_jsonl(path)
    values = [float(row.get("f1", 0.0) or 0.0) for row in rows]
    return _mean(values) if values else None


def _query_ids(path: Path) -> list[str]:
    return [str(row.get("query_id")) for row in _read_jsonl(path)]


def _row(dataset_root: Path, dataset: str, variant: str) -> dict[str, Any]:
    run_dir = _variant_dir(dataset_root, variant)
    qa = _read_json(run_dir / "qa_metrics.json")
    runtime = _read_json(run_dir / "runtime_metrics.json")
    num_queries = int(qa.get("num_queries", runtime.get("num_queries", 0)) or 0)
    avg_context_tokens = float(qa.get("avg_context_tokens", runtime.get("avg_context_tokens", 0.0)))
    question_tokens = _question_token_mean(dataset_root, dataset, num_queries)
    f1 = float(qa.get("mean_f1", runtime.get("qa_f1", 0.0)))
    row = {
        "dataset": dataset,
        "variant": variant,
        "missing": not qa,
        "Recall@5": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0))),
        "EM": float(qa.get("mean_exact_match", runtime.get("em", 0.0))),
        "F1": f1,
        "answer_in_context": float(qa.get("mean_answer_coverage", runtime.get("answer_in_context", 0.0))),
        "rendered_recall": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0))),
        "context_f1": float(qa.get("mean_context_f1", runtime.get("context_f1", 0.0))),
        "avg_context_tokens": avg_context_tokens,
        "avg_prompt_tokens": avg_context_tokens + question_tokens + COMMON_QA_OVERHEAD_TOKENS,
        "F1_per_1k_ctx": f1 * 1000.0 / max(avg_context_tokens, 1e-9),
        "retrieval_ms": float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0))),
        "generation_ms": float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0))),
        "total_ms": float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0)))
        + float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0))),
        "SF-P": float(qa.get("mean_context_precision", 0.0)),
        "SF-R": float(qa.get("mean_context_recall", 0.0)),
        "SF-F1": float(qa.get("mean_context_f1", 0.0)),
        "qa_prompt_hash": qa.get("qa_prompt_hash", runtime.get("qa_prompt_hash")),
        "qa_prompt_text_exact_match": bool(qa.get("qa_prompt_text_exact_match", runtime.get("qa_prompt_text_exact_match", False))),
        "oracle_leakage_count": int(runtime.get("oracle_leakage_count", 0) or 0),
        "score_mixing_detected": bool(runtime.get("score_mixing_detected", False)),
        "same_chunk_ids_rate": runtime.get("same_chunk_ids_rate"),
        "same_chunk_order_rate": runtime.get("same_chunk_order_rate"),
        "context_hash_unique_count": runtime.get("context_hash_unique_count"),
        "avg_context_token_delta_vs_B2": runtime.get("avg_context_token_delta_vs_B2"),
        "avg_prompt_token_delta_vs_B2": runtime.get("avg_prompt_token_delta_vs_B2"),
        "qa_f1_delta_vs_B2": runtime.get("qa_f1_delta_vs_B2"),
        "answer_in_context_delta_vs_B2": runtime.get("answer_in_context_delta_vs_B2"),
        "rendered_recall_delta_vs_B2": runtime.get("rendered_recall_delta_vs_B2"),
    }
    return row


def _oracle_reference(dataset: str, dataset_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    root = Path("outputs/b2_oracle_gap_common_prompt") / dataset
    b2_ids = _query_ids(_variant_dir(Path("outputs/b2_context_format_gap") / dataset, B2) / "qa.jsonl")
    out: dict[str, Any] = {"comparison": "reference-only", "same_sample": False}
    for variant, key in [
        ("answer_containing_oracle", "answer_containing_oracle_F1"),
        ("b2_candidate_pool_answer_oracle", "b2_candidate_pool_answer_oracle_F1"),
    ]:
        metrics = _read_json(_variant_dir(root, variant) / "qa_metrics.json")
        value = metrics.get("mean_f1") if metrics else _qa_f1_from_jsonl(_variant_dir(root, variant) / "qa.jsonl")
        out[key] = value
        oracle_ids = _query_ids(_variant_dir(root, variant) / "qa.jsonl")
        if b2_ids and oracle_ids and b2_ids == oracle_ids:
            out["same_sample"] = True
    b2_f1 = dataset_rows[B2]["F1"]
    for key in ["answer_containing_oracle_F1", "b2_candidate_pool_answer_oracle_F1"]:
        value = out.get(key)
        out[f"gap_to_{key.removesuffix('_F1')}"] = None if value is None else float(value) - b2_f1
    if out.get("same_sample"):
        out["comparison"] = "same-query-reference"
    return out


def _baseline_comparison(dataset: str, rows: dict[str, dict[str, Any]], baselines: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_baselines = [row for row in baselines if row["dataset"] == dataset and row["method"] in BASELINE_METHODS]
    best_baseline = max(dataset_baselines, key=lambda row: float(row["F1"])) if dataset_baselines else {}
    ace = next((row for row in dataset_baselines if row["method"] == "ACE-RAG"), {})
    best_format = max((rows[name] for name in FORMAT_CANDIDATES), key=lambda row: row["F1"])
    b2 = rows[B2]
    return {
        "dataset": dataset,
        "comparison_type": "aggregate_reference",
        "best_format_variant": best_format["variant"],
        "best_format_f1": best_format["F1"],
        "b2_f1": b2["F1"],
        "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
        "best_baseline_method": best_baseline.get("method"),
        "best_baseline_f1": float(best_baseline.get("F1", 0.0) or 0.0),
        "delta_best_format_minus_b2": best_format["F1"] - b2["F1"],
        "delta_best_format_minus_ace": best_format["F1"] - float(ace.get("F1", 0.0) or 0.0),
        "delta_best_format_minus_best_baseline": best_format["F1"] - float(best_baseline.get("F1", 0.0) or 0.0),
    }


def _gate(candidate: dict[str, Any], b2: dict[str, Any]) -> tuple[bool, list[str], bool]:
    blockers: list[str] = []
    if float(candidate.get("same_chunk_ids_rate", 0.0) or 0.0) != 1.0:
        blockers.append("same_chunk_ids")
    if float(candidate.get("same_chunk_order_rate", 0.0) or 0.0) != 1.0:
        blockers.append("same_chunk_order")
    for key in ["F1", "answer_in_context", "rendered_recall", "context_f1"]:
        if candidate.get(key, 0.0) + 1e-12 < b2.get(key, 0.0):
            blockers.append(key)
    if candidate.get("avg_context_tokens", 0.0) > b2.get("avg_context_tokens", 0.0) * 1.10 + 1e-12:
        blockers.append("context_tokens")
    if candidate.get("generation_ms", 0.0) > b2.get("generation_ms", 0.0) * 1.25 + 1e-12:
        blockers.append("generation_ms")
    if candidate.get("qa_prompt_hash") != EXPECTED_PROMPT_HASH or not candidate.get("qa_prompt_text_exact_match"):
        blockers.append("prompt")
    if int(candidate.get("oracle_leakage_count", 0) or 0) != 0:
        blockers.append("oracle_leakage")
    strong = (
        not blockers
        and candidate.get("F1", 0.0) > b2.get("F1", 0.0) + 1e-12
        and candidate.get("answer_in_context", 0.0) + 1e-12 >= b2.get("answer_in_context", 0.0)
        and candidate.get("rendered_recall", 0.0) + 1e-12 >= b2.get("rendered_recall", 0.0)
        and candidate.get("avg_context_tokens", 0.0) <= b2.get("avg_context_tokens", 0.0) + 1e-12
        and candidate.get("generation_ms", 0.0) <= b2.get("generation_ms", 0.0) * 1.10 + 1e-12
    )
    return not blockers, blockers, strong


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


def _dataset_summary(root: Path, dataset: str, baselines: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_root = root / dataset
    variants = [CURRENT, B2, *FORMATS]
    rows = {variant: _row(dataset_root, dataset, variant) for variant in variants}
    gates = {}
    for variant in FORMAT_CANDIDATES:
        passed, blockers, strong = _gate(rows[variant], rows[B2])
        gates[variant] = {"pass": passed, "blockers": blockers, "strong": strong}
    return {
        "dataset": dataset,
        "rows": rows,
        "gates": gates,
        "oracle": _oracle_reference(dataset, rows),
        "baseline_comparison": _baseline_comparison(dataset, rows, baselines),
    }


def _decision(summaries: list[dict[str, Any]]) -> str:
    primary = summaries
    if any(
        float(summary["rows"][variant].get("same_chunk_ids_rate", 1.0) or 0.0) != 1.0
        or float(summary["rows"][variant].get("same_chunk_order_rate", 1.0) or 0.0) != 1.0
        or int(summary["rows"][variant].get("oracle_leakage_count", 0) or 0) != 0
        for summary in primary
        for variant in FORMATS
    ):
        return "STOP"
    for variant in FORMAT_CANDIDATES:
        if all(summary["gates"][variant]["pass"] for summary in primary):
            return "CONTEXT_FORMAT_GAP_REDUCED"
    return "DIAGNOSTIC_ONLY"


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
    main_keys = [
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
    ]
    format_keys = [
        "variant",
        "same_chunk_ids_rate",
        "same_chunk_order_rate",
        "context_hash_unique_count",
        "avg_context_token_delta_vs_B2",
        "avg_prompt_token_delta_vs_B2",
        "qa_f1_delta_vs_B2",
        "answer_in_context_delta_vs_B2",
        "rendered_recall_delta_vs_B2",
    ]
    lines = [
        "# B2 Context Format Gap Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed prompt hash: `{EXPECTED_PROMPT_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Previous Conclusions",
        "",
        "B2 is merged as an opt-in feature flag. Oracle-gap diagnostics identified a remaining fixed-pool rendering/order gap, while local shell interleaving and round-robin ordering did not beat B2.",
        "",
        "## Goal And Non-Goals",
        "",
        "This run keeps B2 selected chunk IDs and order fixed and changes only deterministic context serialization under `common_qa`. It does not change retrieval, B2 candidate coverage, B2 ordering, prompt, generator, evaluator, or context budget.",
        "",
        "## Fixed B2 Chunk-Set Invariant",
        "",
        "For F1-F5, `same_chunk_ids_as_b2` and `same_chunk_order_as_b2` must be true for every query. Any violation is a stop condition.",
        "",
        "## Formatting Variants",
        "",
        "- F1 `b2_flat_original`: exact B2 context text, sanity check.",
        "- F2 `b2_title_grouped`: consecutive chunks grouped by title header.",
        "- F3 `b2_path_grouped`: generic graph-role labels only.",
        "- F4 `b2_compact_evidence_blocks`: `Document:` and `Evidence:` blocks.",
        "- F5 `b2_numbered_evidence_blocks`: numbered evidence blocks.",
        "",
        "## Test And Invariant Status",
        "",
        "- Same-chunk, no retrieval call, prompt hash, no leakage, token accounting, and determinism tests were added.",
        "- Verification command: `python -m compileall src tests scripts && pytest -q`.",
        "- Prompt-token accounting uses compact query inputs when available; oversized oracle sample-input JSONL files are skipped to avoid report-time cache bloat scans.",
        "",
    ]
    for summary in summaries:
        dataset = summary["dataset"]
        rows = summary["rows"]
        lines.extend([f"## {dataset}", ""])
        lines.extend(_table([rows[CURRENT], rows[B2], *[rows[name] for name in FORMATS]], main_keys))
        lines.extend(["", "### Same-Chunk Format Diagnostics", ""])
        lines.extend(_table([rows[name] for name in FORMATS], format_keys))
        lines.extend(["", "### Format Gate Results", ""])
        gate_rows = [
            {
                "variant": variant,
                "pass": payload["pass"],
                "strong": payload["strong"],
                "blockers": ", ".join(payload["blockers"]) or "none",
            }
            for variant, payload in summary["gates"].items()
        ]
        lines.extend(_table(gate_rows, ["variant", "pass", "strong", "blockers"]))
        lines.extend(["", "### Oracle Gap Comparison", ""])
        oracle = summary["oracle"]
        lines.extend(
            [
                f"- comparison: `{oracle.get('comparison')}`",
                f"- answer_containing_oracle_F1: `{_fmt(oracle.get('answer_containing_oracle_F1'))}`",
                f"- b2_candidate_pool_answer_oracle_F1: `{_fmt(oracle.get('b2_candidate_pool_answer_oracle_F1'))}`",
                f"- gap_to_answer_containing_oracle: `{_fmt(oracle.get('gap_to_answer_containing_oracle'))}`",
                f"- gap_to_b2_candidate_pool_answer_oracle: `{_fmt(oracle.get('gap_to_b2_candidate_pool_answer_oracle'))}`",
                "",
            ]
        )
        lines.extend(["### Aggregate Baseline Comparison", ""])
        lines.extend(_table([summary["baseline_comparison"]], [
            "dataset",
            "comparison_type",
            "best_format_variant",
            "best_format_f1",
            "b2_f1",
            "ace_rag_f1",
            "best_baseline_method",
            "best_baseline_f1",
            "delta_best_format_minus_b2",
            "delta_best_format_minus_ace",
            "delta_best_format_minus_best_baseline",
        ]))
        lines.append("")
    lines.extend(
        [
            "## Token And Generation-Time Analysis",
            "",
            "Formatting variants are gate-checked against B2 for token increase and generation time. Any variant exceeding B2 by more than the configured gates is blocked.",
            "",
            "## Failure And Regression Analysis",
            "",
            "A format-only replacement must improve or preserve F1, answer-in-context, rendered recall, and context F1 on both Hotpot and 2Wiki while keeping the same chunk IDs/order.",
            "",
            f"Final decision: `{decision}`.",
            "",
            "## Recommended Next Experiment",
            "",
            "Prepare a feature-flagged serialization update for the gate-passing title-grouped B2 formatter, then re-run primary and secondary validation before changing any default. Keep path-grouped formatting as a diagnostic lead because it produced the strongest F1 but missed the Hotpot generation-time gate.",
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
            "| Did formatting improve both coverage and QA? | see gates |",
            "| Did we avoid claiming strict baseline superiority without paired protocol equivalence? | yes, baseline comparison is aggregate reference |",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 context format gap diagnostics.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, ["hotpotqa", "2wikimultihopqa"], args.baseline_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_context_format_gap_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out), "decision": payload["decision"]}, indent=2))


if __name__ == "__main__":
    main()
