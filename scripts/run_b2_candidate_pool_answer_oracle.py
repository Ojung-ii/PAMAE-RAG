#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.diagnostics.path_realizability import answer_containing_chunk_ids
from pamae_rag.qa.runner import run_qa

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _read_jsonl_dict(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["query_id"])] = row
    return rows


def _choose_oracle_context(
    *,
    answer_ids: set[str],
    candidate_ids: set[str],
    node_tokens: dict[str, int],
    max_context_tokens: int,
) -> list[str]:
    selected: list[str] = []
    used = 0
    for node_id in sorted(answer_ids & candidate_ids, key=lambda value: (node_tokens.get(value, 10**9), value)):
        tokens = max(1, int(node_tokens.get(node_id, 1)))
        if used + tokens > max_context_tokens:
            continue
        selected.append(node_id)
        used += tokens
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build B2 candidate-pool answer oracle predictions.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-retrieval", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-context-tokens", type=int, default=512)
    args = parser.parse_args()

    examples = read_jsonl(args.input, limit=args.limit)
    b2_rows = _read_jsonl_dict(args.b2_retrieval)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    available = 0
    rendered = 0
    for example in examples:
        source = b2_rows.get(example.query_id, {})
        diagnostics = source.get("diagnostics") if isinstance(source.get("diagnostics"), dict) else {}
        candidate_ids = set(str(value) for value in diagnostics.get("candidate_pool_chunk_ids", []))
        if not candidate_ids:
            candidate_ids.update(str(value) for value in diagnostics.get("support_tree_chunk_ids", []))
            candidate_ids.update(str(value) for value in diagnostics.get("shell1_chunk_ids", []))
        answer_ids = set(answer_containing_chunk_ids(example, example.nodes))
        node_tokens = {str(node.node_id): max(1, int(node.token_count)) for node in example.nodes}
        context_ids = _choose_oracle_context(
            answer_ids=answer_ids,
            candidate_ids=candidate_ids,
            node_tokens=node_tokens,
            max_context_tokens=args.max_context_tokens,
        )
        candidate_has_answer = bool(answer_ids & candidate_ids)
        available += int(candidate_has_answer)
        rendered += int(bool(context_ids))
        rows.append(
            {
                "query_id": example.query_id,
                "anchor_node_ids": list(source.get("anchor_node_ids", [])),
                "anchor_ids": list(source.get("anchor_ids", source.get("anchor_node_ids", []))),
                "context_node_ids": context_ids,
                "objective_before_refinement": source.get("objective_before_refinement"),
                "objective_after_refinement": source.get("objective_after_refinement"),
                "support_recall": source.get("support_recall"),
                "support_hit": source.get("support_hit"),
                "exact_phase1": source.get("exact_phase1", False),
                "latency_ms": 0.0,
                "diagnostics": {
                    "renderer_mode": "b2_candidate_pool_answer_oracle",
                    "oracle_renderer": True,
                    "uses_answer_string": True,
                    "uses_gold_label": False,
                    "adoption_candidate": False,
                    "score_mixing_detected": False,
                    "oracle_leakage_count": None,
                    "candidate_pool_size": len(candidate_ids),
                    "answer_candidate_available": candidate_has_answer,
                    "answer_candidate_rendered": bool(context_ids),
                    "answer_candidate_count": len(answer_ids & candidate_ids),
                    "candidate_pool_chunk_ids": sorted(candidate_ids),
                    "answer_candidate_chunk_ids": sorted(answer_ids & candidate_ids),
                },
            }
        )

    retrieval_path = args.output_dir / "retrieval_trace.jsonl"
    qa_path = args.output_dir / "qa.jsonl"
    qa_metrics_path = args.output_dir / "qa_metrics.json"
    write_jsonl(retrieval_path, rows)
    qa_metrics = run_qa(
        input_path=args.input,
        prediction_path=retrieval_path,
        output_path=qa_path,
        metrics_output_path=qa_metrics_path,
        limit=args.limit,
    )
    metrics = qa_metrics.to_json()
    if metrics["qa_prompt_hash"] != EXPECTED_PROMPT_HASH or not metrics["qa_prompt_text_exact_match"]:
        raise SystemExit(f"common_qa prompt hash mismatch: {metrics['qa_prompt_hash']}")
    summary = {
        "renderer_mode": "b2_candidate_pool_answer_oracle",
        "num_queries": len(examples),
        "oracle_renderer": True,
        "uses_answer_string": True,
        "oracle_available_rate": float(available / max(len(examples), 1)),
        "oracle_rendered_rate": float(rendered / max(len(examples), 1)),
        "oracle_context_tokens": float(metrics.get("avg_context_tokens", 0.0)),
        "oracle_f1": float(metrics.get("mean_f1", 0.0)),
        "qa_prompt_name": metrics.get("qa_prompt_name"),
        "qa_prompt_hash": metrics.get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": bool(metrics.get("qa_prompt_text_exact_match")),
    }
    (args.output_dir / "runtime_metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
