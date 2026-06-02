#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.qa.runner import run_qa
from pamae_rag.rendering.context_format_serializers import (
    B2_CONTEXT_FORMATS,
    context_text_hash,
    serialize_b2_context_nodes,
)

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
B2_RENDERER = "tree_shell1_semantic_query_order"


def _read_jsonl_dict(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["query_id"])] = row
    return rows


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _metric_summary(
    *,
    format_name: str,
    qa_metrics: dict[str, Any],
    retrieval_rows: list[dict[str, Any]],
    b2_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    diagnostics = [row.get("diagnostics", {}) for row in retrieval_rows if isinstance(row.get("diagnostics"), dict)]
    same_ids = [bool(diag.get("same_chunk_ids_as_b2", False)) for diag in diagnostics]
    same_order = [bool(diag.get("same_chunk_order_as_b2", False)) for diag in diagnostics]
    hashes = {str(diag.get("context_text_hash")) for diag in diagnostics if diag.get("context_text_hash")}
    context_tokens = [float(diag.get("context_tokens", 0.0) or 0.0) for diag in diagnostics]
    b2_context_tokens = [float(diag.get("b2_context_tokens", 0.0) or 0.0) for diag in diagnostics]
    formatting_ms = [float(diag.get("formatting_ms", 0.0) or 0.0) for diag in diagnostics]
    b2 = b2_metrics or {}
    qa_f1 = float(qa_metrics.get("mean_f1", 0.0))
    answer_in_context = float(qa_metrics.get("mean_answer_coverage", 0.0))
    rendered_recall = float(qa_metrics.get("mean_context_recall", 0.0))
    avg_tokens = float(qa_metrics.get("avg_context_tokens", 0.0))
    return {
        "num_queries": int(qa_metrics.get("num_queries", len(retrieval_rows))),
        "graph_variant": "entity_chunk_reference",
        "renderer_mode": B2_RENDERER,
        "context_format_name": format_name,
        "format_variant": format_name,
        "qa_prompt_name": qa_metrics.get("qa_prompt_name", qa_metrics.get("prompt_id")),
        "qa_prompt_hash": qa_metrics.get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": bool(qa_metrics.get("qa_prompt_text_exact_match", False)),
        "qa_f1": qa_f1,
        "em": float(qa_metrics.get("mean_exact_match", 0.0)),
        "answer_in_context": answer_in_context,
        "rendered_recall": rendered_recall,
        "context_f1": float(qa_metrics.get("mean_context_f1", 0.0)),
        "avg_context_tokens": avg_tokens,
        "retrieval_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)),
        "generation_ms": float(qa_metrics.get("avg_generation_ms", 0.0)),
        "total_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)) + float(qa_metrics.get("avg_generation_ms", 0.0)),
        "same_chunk_ids_rate": _mean([1.0 if value else 0.0 for value in same_ids]),
        "same_chunk_order_rate": _mean([1.0 if value else 0.0 for value in same_order]),
        "context_hash_unique_count": len(hashes),
        "avg_context_token_delta_vs_B2": avg_tokens - float(b2.get("avg_context_tokens", _mean(b2_context_tokens))),
        "avg_prompt_token_delta_vs_B2": avg_tokens - float(b2.get("avg_context_tokens", _mean(b2_context_tokens))),
        "qa_f1_delta_vs_B2": qa_f1 - float(b2.get("qa_f1", b2.get("mean_f1", 0.0))),
        "answer_in_context_delta_vs_B2": answer_in_context
        - float(b2.get("answer_in_context", b2.get("mean_answer_coverage", 0.0))),
        "rendered_recall_delta_vs_B2": rendered_recall
        - float(b2.get("rendered_recall", b2.get("mean_context_recall", 0.0))),
        "formatting_ms": _mean(formatting_ms),
        "mean_formatted_context_tokens": _mean(context_tokens),
        "oracle_leakage_count": 0,
        "score_mixing_detected": False,
    }


def run_format_variant(
    *,
    input_path: Path,
    b2_retrieval_path: Path,
    output_dir: Path,
    format_name: str,
    limit: int | None,
    b2_metrics_path: Path | None = None,
) -> dict[str, Any]:
    if format_name not in B2_CONTEXT_FORMATS:
        raise ValueError(f"Unknown B2 context format: {format_name}")
    examples = read_jsonl(input_path, limit=limit)
    b2_rows = _read_jsonl_dict(b2_retrieval_path)
    b2_metrics = json.loads(b2_metrics_path.read_text(encoding="utf-8")) if b2_metrics_path and b2_metrics_path.exists() else {}
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval_rows: list[dict[str, Any]] = []

    for example in examples:
        source = b2_rows.get(str(example.query_id))
        if source is None:
            raise ValueError(f"Missing B2 retrieval row for query_id={example.query_id}")
        started = time.perf_counter()
        context_ids = [str(value) for value in source.get("context_node_ids", [])]
        source_diag = source.get("diagnostics") if isinstance(source.get("diagnostics"), dict) else {}
        role_diag = dict(source_diag)
        role_diag["anchor_node_ids"] = list(source.get("anchor_node_ids", []))
        formatted = serialize_b2_context_nodes(
            nodes=example.nodes,
            context_node_ids=context_ids,
            format_name=format_name,
            diagnostics=role_diag,
        )
        formatted_ids = [node.node_id for node in formatted]
        formatting_ms = (time.perf_counter() - started) * 1000.0
        formatted_text_hash = context_text_hash(node.text for node in formatted)
        original_hash = context_text_hash(
            node.text
            for node_id in context_ids
            for node in example.nodes
            if str(node.node_id) == str(node_id)
        )
        diagnostics = dict(source_diag)
        diagnostics.update(
            {
                "renderer": B2_RENDERER,
                "context_format_name": format_name,
                "format_variant": format_name,
                "same_chunk_ids_as_b2": set(formatted_ids) == set(context_ids),
                "same_chunk_order_as_b2": formatted_ids == context_ids,
                "context_text_hash": formatted_text_hash,
                "b2_original_context_text_hash": original_hash,
                "context_hash_exact_match_b2": formatted_text_hash == original_hash,
                "context_tokens": int(sum(node.token_count for node in formatted)),
                "b2_context_tokens": int(
                    sum(max(1, int(node.token_count)) for node in example.nodes if str(node.node_id) in set(context_ids))
                ),
                "formatting_ms": formatting_ms,
                "uses_answer_string": False,
                "uses_gold_label": False,
                "oracle_renderer": False,
                "oracle_leakage_count": 0,
                "score_mixing_detected": False,
            }
        )
        row = dict(source)
        row["context_node_ids"] = formatted_ids
        row["context_nodes"] = [node.to_json() for node in formatted]
        row["diagnostics"] = diagnostics
        retrieval_rows.append(row)

    retrieval_path = output_dir / "retrieval_trace.jsonl"
    qa_path = output_dir / "qa.jsonl"
    qa_metrics_path = output_dir / "qa_metrics.json"
    write_jsonl(retrieval_path, retrieval_rows)
    qa_metrics = run_qa(
        input_path=input_path,
        prediction_path=retrieval_path,
        output_path=qa_path,
        metrics_output_path=qa_metrics_path,
        limit=limit,
    )
    summary = _metric_summary(
        format_name=format_name,
        qa_metrics=qa_metrics.to_json(),
        retrieval_rows=retrieval_rows,
        b2_metrics=b2_metrics,
    )
    if summary["qa_prompt_hash"] != EXPECTED_PROMPT_HASH or not summary["qa_prompt_text_exact_match"]:
        raise SystemExit(f"common_qa prompt hash mismatch: {summary['qa_prompt_hash']}")
    if summary["same_chunk_ids_rate"] != 1.0 or summary["same_chunk_order_rate"] != 1.0:
        raise SystemExit(f"{format_name} changed B2 chunk ids/order")
    (output_dir / "runtime_metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply deterministic format-only serialization to B2 contexts.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-retrieval", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--format-name", required=True, choices=sorted(B2_CONTEXT_FORMATS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--b2-metrics", type=Path, default=None)
    args = parser.parse_args()
    run_format_variant(
        input_path=args.input,
        b2_retrieval_path=args.b2_retrieval,
        output_dir=args.output_dir,
        format_name=args.format_name,
        limit=args.limit,
        b2_metrics_path=args.b2_metrics,
    )


if __name__ == "__main__":
    main()
