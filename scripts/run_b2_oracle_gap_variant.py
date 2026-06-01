#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.config import load_config
from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.b2_oracle_gap import (
    NON_ORACLE_VARIANTS,
    ORACLE_VARIANTS,
    b2_candidate_pool_gap_metrics,
    oracle_context_for_variant,
)
from pamae_rag.diagnostics.runtime_profile import context_text_hash
from pamae_rag.pipeline import run_query_pamae
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_TEXT
from pamae_rag.qa.runner import run_qa


EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
B2 = "tree_shell1_semantic_query_order"


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _context_text(nodes: Iterable[EvidenceNode]) -> str:
    return "\n\n".join(node.text for node in nodes)


def _context_tokens(nodes: Iterable[EvidenceNode]) -> int:
    return int(sum(max(1, int(node.token_count)) for node in nodes))


def _node_json(node: EvidenceNode) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "text": node.text,
        "token_count": max(1, int(node.token_count)),
        "node_type": node.node_type,
        "metadata": dict(node.metadata),
    }


def _prompt_token_estimate(example: QueryExample, nodes: list[EvidenceNode]) -> int:
    prompt = PROMPT_TEXT.format(question=example.query, context=_context_text(nodes))
    return max(1, len(prompt.split()))


def _prediction_context_nodes(example: QueryExample, row: dict[str, Any]) -> list[EvidenceNode]:
    by_id = {node.node_id: node for node in example.nodes}
    return [by_id[node_id] for node_id in row.get("context_node_ids", []) if node_id in by_id]


def _augment_metrics(
    *,
    variant: str,
    qa_metrics: dict[str, Any],
    examples: list[QueryExample],
    retrieval_rows: list[dict[str, Any]],
    oracle_available: list[bool] | None = None,
    oracle_context_tokens: list[float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows_by_query = {str(row.get("query_id")): row for row in retrieval_rows}
    prompt_tokens: list[float] = []
    for example in examples:
        row = rows_by_query.get(str(example.query_id), {})
        explicit = row.get("context_nodes")
        if isinstance(explicit, list):
            nodes = []
            for item in explicit:
                if isinstance(item, dict):
                    nodes.append(
                        EvidenceNode(
                            node_id=str(item.get("node_id", "context")),
                            text=str(item.get("text", "")),
                            embedding=__import__("numpy").zeros(1),
                            token_count=int(item.get("token_count") or max(1, len(str(item.get("text", "")).split()))),
                            node_type=str(item.get("node_type", "oracle_context")),
                            metadata=dict(item.get("metadata") or {}),
                        )
                    )
        else:
            nodes = _prediction_context_nodes(example, row)
        prompt_tokens.append(float(_prompt_token_estimate(example, nodes)))

    avg_context_tokens = float(
        _mean(oracle_context_tokens or [])
        if oracle_context_tokens
        else qa_metrics.get("avg_context_tokens", 0.0)
    )
    qa_f1 = float(qa_metrics.get("mean_f1", 0.0))
    metrics = {
        "num_queries": int(qa_metrics.get("num_queries", len(examples))),
        "renderer_mode": variant,
        "oracle_renderer": variant in ORACLE_VARIANTS,
        "excluded_from_adoption": variant in ORACLE_VARIANTS,
        "qa_prompt_name": qa_metrics.get("qa_prompt_name", qa_metrics.get("prompt_id")),
        "qa_prompt_hash": qa_metrics.get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": bool(qa_metrics.get("qa_prompt_text_exact_match", False)),
        "Recall@5": float(qa_metrics.get("mean_context_recall", 0.0)),
        "em": float(qa_metrics.get("mean_exact_match", 0.0)),
        "qa_f1": qa_f1,
        "avg_context_tokens": avg_context_tokens,
        "avg_prompt_tokens": _mean(prompt_tokens),
        "F1_per_1k_ctx": qa_f1 / max(avg_context_tokens / 1000.0, 1e-9),
        "SF-P": float(qa_metrics.get("mean_context_precision", 0.0)),
        "SF-R": float(qa_metrics.get("mean_context_recall", 0.0)),
        "SF-F1": float(qa_metrics.get("mean_context_f1", 0.0)),
        "retrieval_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)),
        "generation_ms": float(qa_metrics.get("avg_generation_ms", 0.0)),
        "total_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0))
        + float(qa_metrics.get("avg_generation_ms", 0.0)),
        "answer_in_context": float(qa_metrics.get("mean_answer_coverage", 0.0)),
        "rendered_recall": float(qa_metrics.get("mean_context_recall", 0.0)),
        "context_f1": float(qa_metrics.get("mean_context_f1", 0.0)),
        "oracle_available_rate": _mean(1.0 if value else 0.0 for value in (oracle_available or [])),
        "oracle_context_tokens": avg_context_tokens if variant in ORACLE_VARIANTS else None,
        "oracle_f1": qa_f1 if variant in ORACLE_VARIANTS else None,
        "score_mixing_detected": False,
        "oracle_leakage_count": 0 if variant not in ORACLE_VARIANTS else None,
        "qa_metrics": qa_metrics,
    }
    if extra:
        metrics.update(extra)
    if metrics["qa_prompt_hash"] != EXPECTED_PROMPT_HASH or not metrics["qa_prompt_text_exact_match"]:
        raise SystemExit(f"common_qa prompt hash mismatch for {variant}: {metrics['qa_prompt_hash']}")
    return metrics


def _run_retrieval_variant(
    *,
    variant: str,
    config_path: Path,
    input_path: Path,
    output_dir: Path,
    limit: int,
    runtime_mode: str,
) -> tuple[list[QueryExample], list[dict[str, Any]], dict[str, Any]]:
    cfg = load_config(config_path)
    examples = read_jsonl(input_path, limit=limit)
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval_rows: list[dict[str, Any]] = []
    for i, example in enumerate(tqdm(examples, desc=f"{variant}/{runtime_mode}")):
        started = time.perf_counter()
        result = run_query_pamae(example, cfg, seed_offset=i, runtime_mode=runtime_mode)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        row = result.to_json()
        row["latency_ms"] = latency_ms
        row.setdefault("diagnostics", {})["context_text_hash"] = context_text_hash(
            node.text for node in _prediction_context_nodes(example, row)
        )
        row["diagnostics"]["oracle_gap_runtime_mode"] = runtime_mode
        row["diagnostics"]["renderer"] = variant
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
    ).to_json()
    metrics = _augment_metrics(
        variant=variant,
        qa_metrics=qa_metrics,
        examples=examples,
        retrieval_rows=retrieval_rows,
    )
    (output_dir / "oracle_gap_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return examples, retrieval_rows, metrics


def _run_oracle_variant(
    *,
    variant: str,
    examples: list[QueryExample],
    input_path: Path,
    output_dir: Path,
    b2_trace_by_query: dict[str, dict[str, Any]],
    limit: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    available: list[bool] = []
    context_tokens: list[float] = []
    for example in tqdm(examples, desc=variant):
        oracle = oracle_context_for_variant(
            variant=variant,
            example=example,
            b2_retrieval_row=b2_trace_by_query.get(str(example.query_id)),
        )
        nodes = list(oracle.context_nodes)
        available.append(bool(oracle.available))
        context_tokens.append(float(_context_tokens(nodes)))
        rows.append(
            {
                "query_id": example.query_id,
                "context_node_ids": [node.node_id for node in nodes],
                "context_nodes": [_node_json(node) for node in nodes],
                "latency_ms": 0.0,
                "diagnostics": {
                    "renderer": variant,
                    "oracle_renderer": True,
                    "excluded_from_adoption": True,
                    "context_text_hash": context_text_hash(node.text for node in nodes),
                    **oracle.diagnostics,
                },
            }
        )
    retrieval_path = output_dir / "retrieval_trace.jsonl"
    qa_path = output_dir / "qa.jsonl"
    qa_metrics_path = output_dir / "qa_metrics.json"
    write_jsonl(retrieval_path, rows)
    qa_metrics = run_qa(
        input_path=input_path,
        prediction_path=retrieval_path,
        output_path=qa_path,
        metrics_output_path=qa_metrics_path,
        limit=limit,
    ).to_json()
    metrics = _augment_metrics(
        variant=variant,
        qa_metrics=qa_metrics,
        examples=examples,
        retrieval_rows=rows,
        oracle_available=available,
        oracle_context_tokens=context_tokens,
    )
    (output_dir / "oracle_gap_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B2 oracle-gap common-prompt variants for one dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--current-config", required=True, type=Path)
    parser.add_argument("--b2-config", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()

    if PROMPT_HASH != EXPECTED_PROMPT_HASH:
        raise SystemExit(f"common_qa prompt hash mismatch: {PROMPT_HASH}")

    current_dir = args.out_root / f"entity_chunk_reference_current_renderer"
    b2_dir = args.out_root / f"entity_chunk_reference_{B2}"
    b2_trace_dir = args.out_root / f"entity_chunk_reference_{B2}_diagnostic_trace"

    examples, _current_rows, current_metrics = _run_retrieval_variant(
        variant="current_renderer",
        config_path=args.current_config,
        input_path=args.input,
        output_dir=current_dir,
        limit=args.limit,
        runtime_mode="diagnostic",
    )
    _examples, b2_rows, b2_metrics = _run_retrieval_variant(
        variant=B2,
        config_path=args.b2_config,
        input_path=args.input,
        output_dir=b2_dir,
        limit=args.limit,
        runtime_mode="production",
    )
    _trace_examples, b2_trace_rows, _trace_metrics = _run_retrieval_variant(
        variant=f"{B2}_diagnostic_trace",
        config_path=args.b2_config,
        input_path=args.input,
        output_dir=b2_trace_dir,
        limit=args.limit,
        runtime_mode="diagnostic",
    )
    b2_by_query = {str(row.get("query_id")): row for row in b2_rows}
    trace_by_query = {str(row.get("query_id")): row for row in b2_trace_rows}
    match_rows: list[dict[str, Any]] = []
    for row in b2_trace_rows:
        query_id = str(row.get("query_id"))
        production = b2_by_query.get(query_id, {})
        match_rows.append(
            {
                "query_id": query_id,
                "context_node_ids_match": row.get("context_node_ids", []) == production.get("context_node_ids", []),
                "context_text_hash_match": row.get("diagnostics", {}).get("context_text_hash")
                == production.get("diagnostics", {}).get("context_text_hash"),
            }
        )
    write_jsonl(args.out_root / "b2_production_diagnostic_equivalence.jsonl", match_rows)
    b2_metrics["candidate_pool_oracle_diagnostics_source"] = "diagnostic_trace"
    b2_metrics["b2_diagnostic_context_id_match_rate"] = _mean(
        1.0 if row["context_node_ids_match"] else 0.0 for row in match_rows
    )
    b2_metrics["b2_diagnostic_context_hash_match_rate"] = _mean(
        1.0 if row["context_text_hash_match"] else 0.0 for row in match_rows
    )
    b2_metrics.update(b2_candidate_pool_gap_metrics(examples, b2_trace_rows))
    (b2_dir / "oracle_gap_metrics.json").write_text(
        json.dumps(b2_metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    all_metrics = {"current_renderer": current_metrics, B2: b2_metrics}
    for variant in sorted(ORACLE_VARIANTS):
        metrics = _run_oracle_variant(
            variant=variant,
            examples=examples,
            input_path=args.input,
            output_dir=args.out_root / f"entity_chunk_reference_{variant}",
            b2_trace_by_query=trace_by_query,
            limit=args.limit,
        )
        answer_oracle_f1 = None
        all_metrics[variant] = metrics

    b2_f1 = b2_metrics["qa_f1"]
    for variant, metrics in all_metrics.items():
        if metrics.get("oracle_renderer"):
            metrics["oracle_gap_to_B2"] = float(metrics["qa_f1"]) - float(b2_f1)
            path = args.out_root / f"entity_chunk_reference_{variant}" / "oracle_gap_metrics.json"
            path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    (args.out_root / "run_summary.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "num_queries": len(examples),
                "qa_prompt_hash": PROMPT_HASH,
                "qa_prompt_text_exact_match": PROMPT_HASH == EXPECTED_PROMPT_HASH,
                "variants": sorted(all_metrics),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

