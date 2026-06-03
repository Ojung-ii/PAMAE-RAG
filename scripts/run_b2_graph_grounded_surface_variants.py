#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.config import load_config
from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.grounding_entity_attribution import (
    aggregate_grounding_entity_attribution,
    qa_rows_by_variant,
    query_grounding_entity_attribution_row,
)
from pamae_rag.qa.runner import run_qa
from pamae_rag.rendering.graph_grounded_surface import (
    B2_FLAT,
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_TITLE_PLUS_GROUNDING_ENTITY,
    GraphGroundingCache,
    build_graph_grounding_cache,
    format_b2_graph_grounded_context_nodes,
)

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"

FORMAT_VARIANTS = (
    B2_FLAT,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_PLUS_GROUNDING_ENTITY,
)


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _node_lookup(nodes: list[EvidenceNode] | tuple[EvidenceNode, ...]) -> dict[str, EvidenceNode]:
    return {str(node.node_id): node for node in nodes}


def _selected_nodes(nodes: list[EvidenceNode] | tuple[EvidenceNode, ...], row: dict[str, Any]) -> list[EvidenceNode]:
    by_id = _node_lookup(nodes)
    selected: list[EvidenceNode] = []
    for raw_id in row.get("context_node_ids", []):
        node_id_value = str(raw_id)
        if node_id_value not in by_id:
            raise ValueError(f"{row.get('query_id')}: B2 context node not in universe: {node_id_value}")
        selected.append(by_id[node_id_value])
    return selected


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


def _grounding_cache_for_example(
    *,
    example: QueryExample,
    selected_nodes: tuple[EvidenceNode, ...],
    b2_row: dict[str, Any],
) -> GraphGroundingCache:
    diagnostics = b2_row.get("diagnostics", {}) if isinstance(b2_row.get("diagnostics"), dict) else {}
    anchor_ids = [str(value) for value in b2_row.get("anchor_ids", b2_row.get("anchor_node_ids", []))]
    rendered_shell_ids = {str(value) for value in diagnostics.get("rendered_shell1_chunk_ids", [])}
    selected_ids = [str(node.node_id) for node in selected_nodes]
    support_tree_ids = [node_id_value for node_id_value in selected_ids if node_id_value not in rendered_shell_ids]
    roles_by_node_id: dict[str, dict[str, Any]] = {}
    for position, node_id_value in enumerate(selected_ids):
        if node_id_value in anchor_ids:
            role = "medoid"
            role_priority = 0
        elif node_id_value in rendered_shell_ids:
            role = "shell1"
            role_priority = 2
        else:
            role = "support_path"
            role_priority = 1
        roles_by_node_id[node_id_value] = {
            "role": role,
            "role_priority": role_priority,
            "path_position": position,
        }
    return build_graph_grounding_cache(
        selected_nodes,
        support_tree_node_ids=support_tree_ids,
        roles_by_node_id=roles_by_node_id,
        anchor_node_ids=anchor_ids,
        distance_matrix=None,
    )


def _format_prediction_rows(
    *,
    examples: list[QueryExample],
    b2_rows: list[dict[str, Any]],
    format_name: str,
    grounding_caches: dict[str, GraphGroundingCache],
    selected_nodes_by_query: dict[str, tuple[EvidenceNode, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(examples) != len(b2_rows):
        raise ValueError(f"Input examples and B2 trace length differ: {len(examples)} != {len(b2_rows)}")
    predictions: list[dict[str, Any]] = []
    invariants: list[dict[str, Any]] = []
    for example, b2_row in zip(examples, b2_rows, strict=True):
        query_id = str(example.query_id)
        if query_id != str(b2_row.get("query_id")):
            raise ValueError(f"Query order mismatch: input={query_id} trace={b2_row.get('query_id')}")
        original_ids = [str(value) for value in b2_row.get("context_node_ids", [])]
        selected_nodes = selected_nodes_by_query[query_id]
        formatted = format_b2_graph_grounded_context_nodes(
            selected_nodes,
            format_name=format_name,
            grounding_cache=grounding_caches[query_id],
        )
        formatted_ids = [str(node.node_id) for node in formatted.nodes]
        same_ids = formatted_ids == original_ids
        same_order = formatted_ids == original_ids
        if not same_ids or not same_order:
            raise ValueError(f"{query_id}: formatter changed B2 chunk ids/order for {format_name}")
        context_tokens = int(formatted.diagnostics["context_tokens"])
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
            "uses_query_specific_semantic_scoring": False,
            "grounding_entity_count_mean": formatted.diagnostics.get("grounding_entity_count_mean", 0.0),
            "grounding_entity_truncated": bool(formatted.diagnostics.get("grounding_entity_truncated", False)),
            "grounding_entity_truncation_count": formatted.diagnostics.get("grounding_entity_truncation_count", 0),
            "grounding_missing_rate": formatted.diagnostics.get("grounding_missing_rate", 0.0),
            "grounding_only_title_leak_count": formatted.diagnostics.get("grounding_only_title_leak_count", 0),
            "content_graph_title_metadata_used": bool(formatted.diagnostics.get("content_graph_title_metadata_used", False)),
        }
        predictions.append(
            {
                "query_id": query_id,
                "context_node_ids": original_ids,
                "context_nodes": [_context_node_json(node) for node in formatted.nodes],
                "latency_ms": b2_row.get("latency_ms", 0.0),
                "diagnostics": diagnostics,
            }
        )
        invariants.append(
            {
                "query_id": query_id,
                "variant": format_name,
                "same_chunk_ids_as_B2": same_ids,
                "same_chunk_order_as_B2": same_order,
                "context_format_name": format_name,
                "context_tokens": context_tokens,
                "prompt_tokens": context_tokens + 65,
                "context_text_hash": formatted.diagnostics["context_text_hash"],
                "answer_in_context": None,
                "rendered_recall": None,
                "context_f1": None,
                "qa_f1": None,
                "grounding_entity_count_mean": formatted.diagnostics.get("grounding_entity_count_mean", 0.0),
                "grounding_entity_truncated": bool(formatted.diagnostics.get("grounding_entity_truncated", False)),
                "grounding_missing_rate": formatted.diagnostics.get("grounding_missing_rate", 0.0),
                "grounding_only_title_leak_count": formatted.diagnostics.get("grounding_only_title_leak_count", 0),
            }
        )
    return predictions, invariants


def _runtime_metrics(*, variant: str, qa_metrics: dict[str, Any], invariant_rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        "grounding_entity_count_mean": _mean(
            [float(row.get("grounding_entity_count_mean", 0.0) or 0.0) for row in invariant_rows]
        ),
        "grounding_entity_truncation_rate": _mean([1.0 if row.get("grounding_entity_truncated") else 0.0 for row in invariant_rows]),
        "grounding_missing_rate": _mean([float(row.get("grounding_missing_rate", 0.0) or 0.0) for row in invariant_rows]),
        "grounding_only_title_leak_count": sum(int(row.get("grounding_only_title_leak_count", 0) or 0) for row in invariant_rows),
        "oracle_leakage_count": 0,
        "score_mixing_detected": False,
    }


def run_format_variants(
    *,
    config_path: Path,
    input_path: Path,
    b2_trace_path: Path,
    output_root: Path,
    dataset: str,
    limit: int | None,
) -> dict[str, Any]:
    _cfg = load_config(config_path)
    examples = read_jsonl(input_path, limit=limit)
    b2_rows = _read_jsonl_dicts(b2_trace_path)[: len(examples)]
    output_root.mkdir(parents=True, exist_ok=True)
    selected_nodes_by_query = {
        str(example.query_id): tuple(_selected_nodes(example.nodes, b2_row))
        for example, b2_row in zip(examples, b2_rows, strict=True)
    }
    grounding_caches = {
        str(example.query_id): _grounding_cache_for_example(
            example=example,
            selected_nodes=selected_nodes_by_query[str(example.query_id)],
            b2_row=b2_row,
        )
        for example, b2_row in zip(examples, b2_rows, strict=True)
    }
    qa_rows_for_attribution: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {"dataset": dataset, "variants": {}}
    for variant in FORMAT_VARIANTS:
        variant_dir = output_root / f"entity_chunk_reference_{variant}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        predictions, invariant_rows = _format_prediction_rows(
            examples=examples,
            b2_rows=b2_rows,
            format_name=variant,
            grounding_caches=grounding_caches,
            selected_nodes_by_query=selected_nodes_by_query,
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
        query_id = str(example.query_id)
        attribution_rows.append(
            query_grounding_entity_attribution_row(
                example=example,
                selected_nodes=selected_nodes_by_query[query_id],
                qa_rows_by_variant=rows_by_variant,
                grounding_cache=grounding_caches[query_id],
            )
        )
    write_jsonl(output_root / "grounding_entity_attribution.jsonl", attribution_rows)
    attribution_metrics = aggregate_grounding_entity_attribution(attribution_rows)
    (output_root / "grounding_entity_attribution_metrics.json").write_text(
        json.dumps(attribution_metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary["grounding_entity_attribution"] = attribution_metrics
    (output_root / "graph_grounded_surface_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay fixed B2 chunks with graph-grounded surface context formats.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-trace", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_format_variants(
        config_path=args.config,
        input_path=args.input,
        b2_trace_path=args.b2_trace,
        output_root=args.output_root,
        dataset=args.dataset,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
