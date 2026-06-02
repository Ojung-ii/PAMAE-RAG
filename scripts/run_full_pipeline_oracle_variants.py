#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.qa.metrics import gold_answers, normalize_answer
from pamae_rag.qa.runner import run_qa

ORACLE_VARIANTS = (
    "gold_support_oracle",
    "answer_containing_oracle",
    "answer_copy_oracle",
    "b2_candidate_pool_answer_oracle",
    "b2_candidate_pool_gold_oracle",
    "b2_rendered_answer_oracle",
)
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _contains_answer(text: str, answers: Iterable[str]) -> bool:
    text_norm = normalize_answer(text)
    if not text_norm:
        return False
    padded = f" {text_norm} "
    for answer in answers:
        answer_norm = normalize_answer(answer)
        if answer_norm and f" {answer_norm} " in padded:
            return True
    return False


def _sentences(text: str) -> list[str]:
    return [" ".join(match.group(0).split()) for match in _SENTENCE_RE.finditer(str(text)) if match.group(0).strip()]


def _node_payload(node: EvidenceNode, *, text: str | None = None, suffix: str = "") -> dict[str, Any]:
    body = node.text if text is None else text
    return {
        "node_id": f"{node.node_id}{suffix}",
        "text": body,
        "token_count": max(1, len(str(body).split())),
        "node_type": node.node_type,
        "metadata": dict(node.metadata),
    }


def _synthetic_node(node_id: str, text: str) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "text": text,
        "token_count": max(1, len(text.split())),
        "node_type": "oracle_context",
        "metadata": {"oracle_context": True},
    }


def _answer_containing_context(example: QueryExample, pool: set[str] | None = None) -> tuple[list[dict[str, Any]], bool]:
    answers = gold_answers(example)
    if not answers:
        return [], False
    sentence_candidates: list[tuple[int, str, dict[str, Any]]] = []
    chunk_candidates: list[tuple[int, str, dict[str, Any]]] = []
    for node in example.nodes:
        node_id = str(node.node_id)
        if pool is not None and node_id not in pool:
            continue
        if not _contains_answer(node.text, answers):
            continue
        chunk_candidates.append((max(1, len(node.text.split())), node_id, _node_payload(node)))
        for sent_idx, sentence in enumerate(_sentences(node.text)):
            if _contains_answer(sentence, answers):
                sentence_candidates.append(
                    (max(1, len(sentence.split())), node_id, _node_payload(node, text=sentence, suffix=f":sent:{sent_idx}"))
                )
    candidates = sentence_candidates or chunk_candidates
    if not candidates:
        return [], False
    _length, _node_id, payload = min(candidates, key=lambda item: (item[0], item[1], item[2]["text"]))
    return [payload], True


def _gold_context(example: QueryExample, pool: set[str] | None = None) -> tuple[list[dict[str, Any]], bool]:
    gold = set(str(node_id) for node_id in example.gold_node_ids)
    if pool is not None:
        gold &= set(pool)
    nodes = [_node_payload(node) for node in example.nodes if str(node.node_id) in gold]
    return nodes, bool(nodes)


def _answer_copy_context(example: QueryExample) -> tuple[list[dict[str, Any]], bool]:
    answers = gold_answers(example)
    if not answers:
        return [], False
    return [_synthetic_node(f"{example.query_id}:answer_copy_oracle", f"The answer is: {answers[0]}")], True


def _b2_pool(row: dict[str, Any]) -> set[str]:
    diagnostics = row.get("diagnostics") if isinstance(row.get("diagnostics"), dict) else {}
    return set(str(x) for x in diagnostics.get("support_tree_chunk_ids", [])).union(
        str(x) for x in diagnostics.get("shell1_chunk_ids", [])
    )


def _b2_rendered_answer_context(example: QueryExample, row: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    rendered = [str(node_id) for node_id in row.get("context_node_ids", [])]
    rendered_set = set(rendered)
    answers = gold_answers(example)
    nodes_by_id = {str(node.node_id): node for node in example.nodes}
    payloads: list[dict[str, Any]] = []
    for node_id in rendered:
        node = nodes_by_id.get(node_id)
        if node is not None and node_id in rendered_set and _contains_answer(node.text, answers):
            payloads.append(_node_payload(node))
    return payloads, bool(payloads)


def _variant_context(example: QueryExample, b2_row: dict[str, Any], variant: str) -> tuple[list[dict[str, Any]], bool]:
    if variant == "answer_containing_oracle":
        return _answer_containing_context(example)
    if variant == "answer_copy_oracle":
        return _answer_copy_context(example)
    if variant == "b2_candidate_pool_answer_oracle":
        return _answer_containing_context(example, _b2_pool(b2_row))
    if variant == "b2_candidate_pool_gold_oracle":
        return _gold_context(example, _b2_pool(b2_row))
    if variant == "b2_rendered_answer_oracle":
        return _b2_rendered_answer_context(example, b2_row)
    raise ValueError(f"Unsupported explicit oracle variant: {variant}")


def _prediction_rows(
    examples: list[QueryExample],
    b2_rows: list[dict[str, Any]],
    variant: str,
) -> tuple[list[dict[str, Any]], float, float]:
    by_id = {str(row.get("query_id")): row for row in b2_rows}
    rows: list[dict[str, Any]] = []
    found_values: list[float] = []
    token_values: list[float] = []
    for example in examples:
        b2_row = by_id.get(example.query_id, {})
        context_nodes, found = _variant_context(example, b2_row, variant)
        found_values.append(1.0 if found else 0.0)
        token_values.append(float(sum(int(item.get("token_count", 0) or 0) for item in context_nodes)))
        rows.append(
            {
                "query_id": example.query_id,
                "context_node_ids": [item["node_id"] for item in context_nodes],
                "context_nodes": context_nodes,
                "latency_ms": 0.0,
                "diagnostics": {
                    "oracle_renderer": True,
                    "diagnostic_renderer": True,
                    "oracle_type": variant,
                    "uses_answer_string": variant
                    in {"answer_containing_oracle", "answer_copy_oracle", "b2_candidate_pool_answer_oracle", "b2_rendered_answer_oracle"},
                    "uses_gold_label": variant in {"gold_support_oracle", "b2_candidate_pool_gold_oracle"},
                    "adoption_candidate": False,
                },
            }
        )
    denom = max(1, len(found_values))
    return rows, float(sum(found_values) / denom), float(sum(token_values) / denom)


def _write_runtime_metrics(
    *,
    path: Path,
    variant: str,
    qa_metrics: dict[str, Any],
    oracle_available_rate: float,
    oracle_context_tokens: float,
    b2_f1: float,
) -> None:
    payload = {
        "renderer_mode": variant,
        "oracle_type": variant,
        "oracle_renderer": True,
        "adoption_candidate": False,
        "oracle_available_rate": oracle_available_rate,
        "oracle_context_tokens": oracle_context_tokens,
        "oracle_f1": float(qa_metrics.get("mean_f1", 0.0)),
        "oracle_gap_to_B2": float(qa_metrics.get("mean_f1", 0.0)) - float(b2_f1),
        "qa_prompt_name": qa_metrics.get("qa_prompt_name"),
        "qa_prompt_hash": qa_metrics.get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": bool(qa_metrics.get("qa_prompt_text_exact_match", False)),
        "qa_f1": float(qa_metrics.get("mean_f1", 0.0)),
        "em": float(qa_metrics.get("mean_exact_match", 0.0)),
        "answer_in_context": float(qa_metrics.get("mean_answer_coverage", 0.0)),
        "rendered_recall": float(qa_metrics.get("mean_context_recall", 0.0)),
        "context_f1": float(qa_metrics.get("mean_context_f1", 0.0)),
        "avg_context_tokens": float(qa_metrics.get("avg_context_tokens", 0.0)),
        "retrieval_ms": float(qa_metrics.get("avg_retrieval_ms", 0.0)),
        "generation_ms": float(qa_metrics.get("avg_generation_ms", 0.0)),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run_oracles(input_path: Path, b2_dir: Path, out_root: Path, limit: int | None) -> None:
    examples = read_jsonl(input_path, limit=limit)
    b2_rows = _read_jsonl(b2_dir / "retrieval_trace.jsonl")
    b2_metrics = _read_json(b2_dir / "qa_metrics.json")
    b2_f1 = float(b2_metrics.get("mean_f1", 0.0))
    for variant in ORACLE_VARIANTS:
        out_dir = out_root / f"entity_chunk_reference_{variant}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if variant == "gold_support_oracle":
            qa_metrics = run_qa(
                input_path=input_path,
                prediction_path=None,
                output_path=out_dir / "qa.jsonl",
                metrics_output_path=out_dir / "qa_metrics.json",
                limit=limit,
                oracle_context=True,
            ).to_json()
            available = float(qa_metrics.get("mean_context_recall", 0.0))
            context_tokens = float(qa_metrics.get("avg_context_tokens", 0.0))
        else:
            rows, available, context_tokens = _prediction_rows(examples, b2_rows, variant)
            write_jsonl(out_dir / "retrieval_trace.jsonl", rows)
            qa_metrics = run_qa(
                input_path=input_path,
                prediction_path=out_dir / "retrieval_trace.jsonl",
                output_path=out_dir / "qa.jsonl",
                metrics_output_path=out_dir / "qa_metrics.json",
                limit=limit,
            ).to_json()
        _write_runtime_metrics(
            path=out_dir / "runtime_metrics.json",
            variant=variant,
            qa_metrics=qa_metrics,
            oracle_available_rate=available,
            oracle_context_tokens=context_tokens,
            b2_f1=b2_f1,
        )
        print(json.dumps({"variant": variant, "oracle_f1": qa_metrics.get("mean_f1"), "available": available}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-pipeline oracle staircase variants.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-dir", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_oracles(args.input, args.b2_dir, args.out_root, args.limit)


if __name__ == "__main__":
    main()
