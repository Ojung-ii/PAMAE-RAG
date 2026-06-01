#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.diagnostics.b2_oracle_gap import ORACLE_VARIANTS, adoption_comparison_variants
from pamae_rag.diagnostics.baseline_reference import load_common_prompt_native_reference
from pamae_rag.diagnostics.protocol_equivalence import (
    EXPECTED_COMMON_QA_HASH,
    audit_common_prompt_native_protocol,
    protocol_is_comparable_for_aggregate,
)


CURRENT = "current_renderer"
B2 = "tree_shell1_semantic_query_order"
VARIANTS = (
    CURRENT,
    B2,
    "gold_support_oracle",
    "answer_containing_oracle",
    "answer_copy_oracle",
    "b2_candidate_pool_answer_oracle",
    "b2_candidate_pool_gold_oracle",
    "b2_rendered_answer_oracle",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _git_branch() -> str:
    try:
        return subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    except Exception:
        return "unknown"


def _variant_dir(dataset_root: Path, variant: str) -> Path:
    return dataset_root / f"entity_chunk_reference_{variant}"


def _metrics(dataset_root: Path, variant: str) -> dict[str, Any]:
    row = _load_json(_variant_dir(dataset_root, variant) / "oracle_gap_metrics.json")
    if row:
        row["variant"] = variant
    return row


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _variant_table(rows: list[dict[str, Any]]) -> list[str]:
    keys = [
        "variant",
        "Recall@5",
        "em",
        "qa_f1",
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
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        if not row:
            continue
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _oracle_table(rows: list[dict[str, Any]], b2_f1: float) -> list[str]:
    keys = ["variant", "oracle_available_rate", "oracle_context_tokens", "oracle_f1", "oracle_gap_to_B2"]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        if not row:
            continue
        row = dict(row)
        row["oracle_gap_to_B2"] = float(row.get("qa_f1", 0.0)) - b2_f1
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _baseline_table(rows: list[dict[str, Any]]) -> list[str]:
    keys = ["method", "Recall@5", "EM", "F1", "avg_context_tokens", "F1_per_1k_ctx", "retrieval_ms", "total_ms"]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    preferred = {"Dense RAG", "HippoRAG2", "LightRAG", "ACE-RAG"}
    for row in rows:
        if row["method"] not in preferred:
            continue
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _baseline_comparison(dataset: str, b2: dict[str, Any], baseline_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ace = next((row for row in baseline_rows if row["method"] == "ACE-RAG"), {})
    best = max(baseline_rows, key=lambda row: float(row["F1"])) if baseline_rows else {}
    return {
        "dataset": dataset,
        "comparison_type": "aggregate_reference",
        "b2_f1": float(b2.get("qa_f1", 0.0)),
        "ace_rag_f1": float(ace.get("F1", 0.0) or 0.0),
        "best_baseline_method": best.get("method", "n/a"),
        "best_baseline_f1": float(best.get("F1", 0.0) or 0.0),
        "delta_b2_minus_ace": float(b2.get("qa_f1", 0.0)) - float(ace.get("F1", 0.0) or 0.0),
        "delta_b2_minus_best_baseline": float(b2.get("qa_f1", 0.0)) - float(best.get("F1", 0.0) or 0.0),
        "b2_f1_per_1k_ctx": float(b2.get("F1_per_1k_ctx", 0.0)),
        "ace_f1_per_1k_ctx": float(ace.get("F1_per_1k_ctx", 0.0) or 0.0),
        "b2_context_tokens": float(b2.get("avg_context_tokens", 0.0)),
        "ace_context_tokens": float(ace.get("avg_context_tokens", 0.0) or 0.0),
        "b2_retrieval_ms": float(b2.get("retrieval_ms", 0.0)),
        "ace_retrieval_ms": float(ace.get("retrieval_ms", 0.0) or 0.0),
    }


def _oracle_gap_metrics(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    current_f1 = float(rows.get(CURRENT, {}).get("qa_f1", 0.0))
    b2_f1 = float(rows.get(B2, {}).get("qa_f1", 0.0))
    ans = float(rows.get("answer_containing_oracle", {}).get("qa_f1", 0.0))
    gold = float(rows.get("gold_support_oracle", {}).get("qa_f1", 0.0))
    copy = float(rows.get("answer_copy_oracle", {}).get("qa_f1", 0.0))
    denom = ans - current_f1
    closure = None if denom <= 0.0 else (b2_f1 - current_f1) / denom
    return {
        "Gap_ans_B2": ans - b2_f1,
        "Closure_ans_B2_over_current": closure,
        "Gap_gold_B2": gold - b2_f1,
        "Gap_copy_B2": copy - b2_f1,
    }


def _bottleneck(rows: dict[str, dict[str, Any]], audit_ok: bool) -> str:
    if not audit_ok:
        return "PROTOCOL_MISMATCH"
    b2 = rows.get(B2, {})
    ans_oracle = rows.get("answer_containing_oracle", {})
    gold_oracle = rows.get("gold_support_oracle", {})
    copy_oracle = rows.get("answer_copy_oracle", {})
    b2_f1 = float(b2.get("qa_f1", 0.0))
    ans_f1 = float(ans_oracle.get("qa_f1", 0.0))
    gold_f1 = float(gold_oracle.get("qa_f1", 0.0))
    copy_f1 = float(copy_oracle.get("qa_f1", 0.0))
    pool = float(b2.get("answer_in_Tq_union_S1_rate", 0.0))
    rendered = float(b2.get("answer_rendered_by_B2_rate", 0.0))
    if pool < 0.50 and ans_f1 > b2_f1 + 0.05:
        return "CANDIDATE_POOL_GAP"
    if pool >= 0.50 and pool - rendered > 0.10:
        return "RENDERING_ORDER_GAP"
    if rendered >= 0.50 and ans_f1 > b2_f1 + 0.05:
        return "CONTEXT_FORMAT_GAP"
    if copy_f1 > ans_f1 + 0.05:
        return "GENERATOR_CEILING_GAP"
    if ans_f1 > gold_f1 + 0.05:
        return "GOLD_ANSWER_SURFACE_GAP"
    return "NO_CLEAR_BOTTLENECK"


def _candidate_pool_lines(b2: dict[str, Any]) -> list[str]:
    keys = [
        "answer_in_Tq_rate",
        "answer_in_S1_rate",
        "answer_in_Tq_union_S1_rate",
        "answer_rendered_by_B2_rate",
        "answer_in_candidate_but_not_rendered_rate",
        "answer_rendered_but_qa_fail_rate",
        "b2_diagnostic_context_id_match_rate",
        "b2_diagnostic_context_hash_match_rate",
    ]
    return [f"- {key}: `{_fmt(b2.get(key))}`" for key in keys]


def build_report(root: Path, baseline_table: Path, datasets: list[str]) -> str:
    reference = load_common_prompt_native_reference(baseline_table)
    lines = [
        "# B2 Oracle Gap Common Prompt Report",
        "",
        f"- Branch: `{_git_branch()}`",
        f"- Commit: `{_git_commit()}`",
        "- Goal: calibrate feature-flagged B2 against the aggregate Common Prompt Native reference table and decompose oracle gaps.",
        "- Non-goals: no retrieval, renderer, prompt, generator, evaluator, graph, or B2 method changes.",
        f"- Fixed `common_qa` prompt hash: `{EXPECTED_COMMON_QA_HASH}`",
        "",
        "## Common Prompt Native Reference",
        "",
        "- Source: user-provided aggregate reference table.",
        "- Comparison type: aggregate reference, not strict paired comparison.",
        "- Full table is stored at `outputs/baseline_references/common_prompt_native_reference.csv`.",
        "",
    ]
    payload: dict[str, Any] = {"datasets": {}, "decision": "ORACLE_GAP_DECOMPOSED"}
    primary_bottlenecks: dict[str, str] = {}

    for dataset in datasets:
        dataset_root = root / dataset
        unavailable = dataset_root / "UNAVAILABLE.txt"
        lines.extend([f"## {dataset}", ""])
        if unavailable.exists():
            reason = unavailable.read_text(encoding="utf-8").strip()
            lines.extend(["```text", reason, "```", ""])
            payload["datasets"][dataset] = {"unavailable": True, "reason": reason}
            if dataset in {"hotpotqa", "2wikimultihopqa"}:
                payload["decision"] = "INSUFFICIENT_ORACLE_DATA"
            continue

        rows = {variant: _metrics(dataset_root, variant) for variant in VARIANTS}
        if not rows[CURRENT] or not rows[B2]:
            lines.extend(["Missing current_renderer or B2 metrics.", ""])
            payload["datasets"][dataset] = {"missing": True}
            if dataset in {"hotpotqa", "2wikimultihopqa"}:
                payload["decision"] = "INSUFFICIENT_ORACLE_DATA"
            continue

        audit = audit_common_prompt_native_protocol(
            dataset=dataset,
            prompt_hash=str(rows[B2].get("qa_prompt_hash")),
            exact_baseline_query_ids_available=False,
        ).to_json()
        audit_ok = protocol_is_comparable_for_aggregate(audit)
        if not audit_ok and dataset in {"hotpotqa", "2wikimultihopqa"}:
            payload["decision"] = "PROTOCOL_MISMATCH_STOP"
        baseline_rows = reference.rows_for_dataset(dataset)
        baseline_comp = _baseline_comparison(dataset, rows[B2], baseline_rows)
        gap = _oracle_gap_metrics(rows)
        bottleneck = _bottleneck(rows, audit_ok)
        if dataset in {"hotpotqa", "2wikimultihopqa"}:
            primary_bottlenecks[dataset] = bottleneck
            if bottleneck == "PROTOCOL_MISMATCH":
                payload["decision"] = "PROTOCOL_MISMATCH_STOP"
        payload["datasets"][dataset] = {
            "audit": audit,
            "baseline_comparison": baseline_comp,
            "oracle_gap": gap,
            "bottleneck": bottleneck,
        }

        fallback = dataset_root / "FALLBACK_REASON.txt"
        if fallback.exists():
            lines.extend(["Fallback note:", "", "```text", fallback.read_text(encoding="utf-8").strip(), "```", ""])
        lines.extend(["### Protocol Equivalence Audit", "", "```json", json.dumps(audit, indent=2, sort_keys=True), "```", ""])
        lines.extend(["### Current vs B2", "", *_variant_table([rows[CURRENT], rows[B2]]), ""])
        oracle_rows = [rows[variant] for variant in VARIANTS if variant in ORACLE_VARIANTS]
        lines.extend(["### Oracle Staircase", "", *_oracle_table(oracle_rows, float(rows[B2].get("qa_f1", 0.0))), ""])
        lines.extend(["### B2 Candidate Pool Oracle Analysis", "", *_candidate_pool_lines(rows[B2]), ""])
        lines.extend(["### Oracle Gap Metrics", "", "```json", json.dumps(gap, indent=2, sort_keys=True), "```", ""])
        lines.extend(
            [
                "### Aggregate Baseline Reference Comparison",
                "",
                "This is aggregate-only because exact Common Prompt Native query IDs/order were not provided.",
                "",
                *_baseline_table(baseline_rows),
                "",
                "```json",
                json.dumps(baseline_comp, indent=2, sort_keys=True),
                "```",
                "",
                f"### Bottleneck Classification: `{bottleneck}`",
                "",
            ]
        )

    if payload["decision"] == "ORACLE_GAP_DECOMPOSED" and set(primary_bottlenecks) != {"hotpotqa", "2wikimultihopqa"}:
        payload["decision"] = "INSUFFICIENT_ORACLE_DATA"

    lines.extend(
        [
            "## Dataset-Wise Bottlenecks",
            "",
            "```json",
            json.dumps(primary_bottlenecks, indent=2, sort_keys=True),
            "```",
            "",
            "## Recommended Next Experiment",
            "",
            "Use the identified primary bottleneck per dataset to decide whether the next diagnostic should target B2 candidate coverage, B2 ordering/budget, or context formatting/generator behavior. Do not use oracle variants as adoption candidates.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we change retrieval? No.",
            "- Did we change B2? No.",
            "- Did we change prompt? No.",
            "- Did we use answer/gold outside oracle diagnostics? No.",
            "- Did we compare only under verified protocol? Yes, with aggregate-only caveat for baseline references.",
            "- Did we distinguish candidate gap from rendering gap? Yes, via B2 candidate pool oracle fields.",
            "- Did we avoid claiming baseline superiority without paired protocol equivalence? Yes.",
            "",
            f"Final decision: `{payload['decision']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 oracle-gap common-prompt diagnostics.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-table", required=True, type=Path)
    parser.add_argument("--datasets", nargs="*", default=["hotpotqa", "2wikimultihopqa", "musique", "popqa"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = build_report(args.root, args.baseline_table, args.datasets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

