#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.metadata_surface_attribution import (
    aggregate_metadata_surface_rows,
    qa_rows_by_variant,
    query_metadata_surface_row,
)
from pamae_rag.qa.runner import run_qa
from pamae_rag.rendering.b2_metadata_surface_serializers import (
    B2_CHUNK_ENTITY_HEADER,
    B2_ENTITY_PLUS_SOURCE_HEADER,
    B2_FLAT,
    B2_SOURCE_PATH_HEADER,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_TITLE_PLUS_ENTITY_HEADER,
    MetadataSurfaceCache,
    build_metadata_surface_cache,
    format_b2_metadata_surface_context_nodes,
)

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
FORMAT_VARIANTS = (
    B2_FLAT,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_CHUNK_ENTITY_HEADER,
    B2_SOURCE_PATH_HEADER,
    B2_ENTITY_PLUS_SOURCE_HEADER,
    B2_TITLE_PLUS_ENTITY_HEADER,
)


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _node_lookup(example: QueryExample) -> dict[str, EvidenceNode]:
    return {node.node_id: node for node in example.nodes}


def _selected_nodes(example: QueryExample, row: dict[str, Any]) -> list[EvidenceNode]:
    by_id = _node_lookup(example)
    out: list[EvidenceNode] = []
    for node_id in row.get("context_node_ids", []):
        if str(node_id) not in by_id:
            raise ValueError(f"{example.query_id}: B2 context node not in example: {node_id}")
        out.append(by_id[str(node_id)])
    return out


def _context_node_json(node: EvidenceNode) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "text": node.text,
        "token_count": node.token_count,
        "node_type": node.node_type,
        "metadata": dict(node.metadata),
    }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _format_prediction_rows(
    *,
    examples: list[QueryExample],
    b2_rows: list[dict[str, Any]],
    format_name: str,
    surface_caches: dict[str, MetadataSurfaceCache],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(examples) != len(b2_rows):
        raise ValueError(f"Input examples and B2 trace length differ: {len(examples)} != {len(b2_rows)}")
    predictions: list[dict[str, Any]] = []
    invariant_rows: list[dict[str, Any]] = []
    for example, b2_row in zip(examples, b2_rows, strict=True):
        if str(example.query_id) != str(b2_row.get("query_id")):
            raise ValueError(f"Query order mismatch: input={example.query_id} trace={b2_row.get('query_id')}")
        original_ids = [str(node_id) for node_id in b2_row.get("context_node_ids", [])]
        original_nodes = _selected_nodes(example, b2_row)
        formatted = format_b2_metadata_surface_context_nodes(
            original_nodes,
            format_name=format_name,
            graph_nodes=example.nodes,
            surface_cache=surface_caches[str(example.query_id)],
        )
        formatted_ids = [node.node_id for node in formatted.nodes]
        same_ids = formatted_ids == original_ids
        same_order = formatted_ids == original_ids
        if not same_ids or not same_order:
            raise ValueError(f"{example.query_id}: formatter changed B2 chunk ids/order for {format_name}")
        context_tokens = int(formatted.diagnostics["context_tokens"])
        source_path_equals_title_rate = float(formatted.diagnostics.get("source_path_equals_title_rate", 0.0) or 0.0)
        diagnostics = {
            "context_format_name": format_name,
            "same_chunk_ids_as_B2": same_ids,
            "same_chunk_order_as_B2": same_order,
            "context_tokens": context_tokens,
            "prompt_tokens": context_tokens + 65,
            "context_text_hash": formatted.diagnostics["context_text_hash"],
            "source_b2_query_id": b2_row.get("query_id"),
            "oracle_leakage_count": 0,
            "score_mixing_detected": False,
            "uses_answer_or_gold": False,
            "uses_query_specific_metadata_selection": False,
            "entity_count_mean": formatted.diagnostics.get("entity_count_mean", 0.0),
            "entity_header_truncated": bool(formatted.diagnostics.get("entity_header_truncated", False)),
            "entity_header_truncation_count": formatted.diagnostics.get("entity_header_truncation_count", 0),
            "source_path_equals_title_rate": source_path_equals_title_rate,
            "content_graph_title_metadata_used": bool(formatted.diagnostics.get("content_graph_title_metadata_used", False)),
        }
        prediction = {
            "query_id": example.query_id,
            "context_node_ids": original_ids,
            "context_nodes": [_context_node_json(node) for node in formatted.nodes],
            "latency_ms": b2_row.get("latency_ms", 0.0),
            "diagnostics": diagnostics,
        }
        predictions.append(prediction)
        invariant_rows.append(
            {
                "query_id": example.query_id,
                "variant": format_name,
                "same_chunk_ids_as_B2": same_ids,
                "same_chunk_order_as_B2": same_order,
                "context_format_name": format_name,
                "context_tokens": context_tokens,
                "prompt_tokens": context_tokens + 65,
                "context_text_hash": formatted.diagnostics["context_text_hash"],
                "entity_count_mean": formatted.diagnostics.get("entity_count_mean", 0.0),
                "entity_header_truncated": bool(formatted.diagnostics.get("entity_header_truncated", False)),
                "source_path_equals_title_rate": source_path_equals_title_rate,
            }
        )
    return predictions, invariant_rows


def _runtime_metrics(
    *,
    variant: str,
    qa_metrics: dict[str, Any],
    invariant_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    hashes = {str(row["context_text_hash"]) for row in invariant_rows}
    return {
        "variant": variant,
        "renderer_mode": variant,
        "context_format_name": variant,
        "num_queries": int(qa_metrics.get("num_queries", len(invariant_rows))),
        "qa_prompt_name": qa_metrics.get("qa_prompt_name", qa_metrics.get("prompt_id")),
        "qa_prompt_hash": qa_metrics.get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": bool(qa_metrics.get("qa_prompt_text_exact_match", False)),
        "qa_f1": float(qa_metrics.get("mean_f1", 0.0)),
        "em": float(qa_metrics.get("mean_exact_match", 0.0)),
        "answer_in_context": float(qa_metrics.get("mean_answer_coverage", 0.0)),
        "rendered_recall": float(qa_metrics.get("mean_context_recall", 0.0)),
        "context_f1": float(qa_metrics.get("mean_context_f1", 0.0)),
        "avg_context_tokens": float(qa_metrics.get("avg_context_tokens", 0.0)),
        "avg_prompt_tokens": float(qa_metrics.get("avg_context_tokens", 0.0)) + 65.0,
        "retrieval_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)),
        "generation_ms": float(qa_metrics.get("avg_generation_ms", 0.0)),
        "total_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)) + float(qa_metrics.get("avg_generation_ms", 0.0)),
        "same_chunk_ids_rate": _mean([1.0 if row["same_chunk_ids_as_B2"] else 0.0 for row in invariant_rows]),
        "same_chunk_order_rate": _mean([1.0 if row["same_chunk_order_as_B2"] else 0.0 for row in invariant_rows]),
        "context_hash_unique_count": len(hashes),
        "entity_count_mean": _mean([float(row.get("entity_count_mean", 0.0) or 0.0) for row in invariant_rows]),
        "entity_header_truncation_rate": _mean([1.0 if row.get("entity_header_truncated") else 0.0 for row in invariant_rows]),
        "source_path_equals_title_rate": _mean(
            [float(row.get("source_path_equals_title_rate", 0.0) or 0.0) for row in invariant_rows]
        ),
        "oracle_leakage_count": 0,
        "score_mixing_detected": False,
    }


def run_format_variants(
    *,
    input_path: Path,
    b2_trace_path: Path,
    output_root: Path,
    dataset: str,
    limit: int | None,
) -> dict[str, Any]:
    examples = read_jsonl(input_path, limit=limit)
    b2_rows = _read_jsonl_dicts(b2_trace_path)[: len(examples)]
    output_root.mkdir(parents=True, exist_ok=True)
    surface_caches = {str(example.query_id): build_metadata_surface_cache(example.nodes) for example in examples}
    qa_rows_for_attribution: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {"dataset": dataset, "variants": {}}
    for variant in FORMAT_VARIANTS:
        variant_dir = output_root / f"entity_chunk_reference_{variant}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        predictions, invariant_rows = _format_prediction_rows(
            examples=examples,
            b2_rows=b2_rows,
            format_name=variant,
            surface_caches=surface_caches,
        )
        prediction_path = variant_dir / "retrieval_trace.jsonl"
        qa_path = variant_dir / "qa.jsonl"
        qa_metrics_path = variant_dir / "qa_metrics.json"
        invariant_path = variant_dir / "format_invariants.jsonl"
        write_jsonl(prediction_path, predictions)
        write_jsonl(invariant_path, invariant_rows)
        qa_metrics = run_qa(
            input_path=input_path,
            prediction_path=prediction_path,
            output_path=qa_path,
            metrics_output_path=qa_metrics_path,
            limit=limit,
        ).to_json()
        if qa_metrics.get("qa_prompt_hash") != EXPECTED_PROMPT_HASH or not qa_metrics.get("qa_prompt_text_exact_match"):
            raise SystemExit(f"common_qa prompt hash mismatch for {variant}: {qa_metrics.get('qa_prompt_hash')}")
        runtime = _runtime_metrics(variant=variant, qa_metrics=qa_metrics, invariant_rows=invariant_rows)
        (variant_dir / "runtime_metrics.json").write_text(json.dumps(runtime, indent=2, sort_keys=True), encoding="utf-8")
        qa_rows_for_attribution[variant] = _read_jsonl_dicts(qa_path)
        prediction_path.unlink(missing_ok=True)
        qa_path.unlink(missing_ok=True)
        summary["variants"][variant] = runtime

    rows_by_variant = qa_rows_by_variant(qa_rows_for_attribution)
    attribution_rows: list[dict[str, Any]] = []
    for example, b2_row in zip(examples, b2_rows, strict=True):
        attribution_rows.append(
            query_metadata_surface_row(
                example=example,
                selected_nodes=_selected_nodes(example, b2_row),
                qa_rows_by_variant=rows_by_variant,
                surface_cache=surface_caches[str(example.query_id)],
            )
        )
    write_jsonl(output_root / "metadata_surface_attribution.jsonl", attribution_rows)
    attribution_metrics = aggregate_metadata_surface_rows(attribution_rows)
    (output_root / "metadata_surface_attribution_metrics.json").write_text(
        json.dumps(attribution_metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary["metadata_surface_attribution"] = attribution_metrics
    (output_root / "metadata_surface_format_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay fixed B2 chunks with metadata/entity surface context formats.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-trace", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_format_variants(
        input_path=args.input,
        b2_trace_path=args.b2_trace,
        output_root=args.output_root,
        dataset=args.dataset,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
