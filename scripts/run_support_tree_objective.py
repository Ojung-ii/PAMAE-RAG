#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pamae_rag.config import load_config
from pamae_rag.data.io import example_from_dict, write_jsonl
from pamae_rag.diagnostics.support_tree_objective_alignment import (
    aggregate_objective_rows,
    objective_alignment_rows,
    objective_alignment_summary,
    support_tree_objective_signal,
)
from pamae_rag.diagnostics.terminal_set_diagnostic import (
    build_query_graph_state,
    terminal_trace_rows,
)


def _read_jsonl_by_query_id(path: Path | None) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path is None or not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["query_id"])] = row
    return rows


def _iter_examples(path: Path, limit: int | None) -> Iterator[Any]:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield example_from_dict(json.loads(line))
            except Exception as exc:  # pragma: no cover - CLI error context.
                raise ValueError(f"Failed to parse {path}:{line_no}: {exc}") from exc
            count += 1
            if limit is not None and count >= limit:
                break


def run_support_tree_objective(
    *,
    dataset: str,
    config_path: Path,
    input_path: Path,
    b2_trace_path: Path,
    b2_qa_path: Path | None,
    out_dir: Path,
    max_queries: int | None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    trace_rows = _read_jsonl_by_query_id(b2_trace_path)
    qa_rows = _read_jsonl_by_query_id(b2_qa_path)
    terminal_rows: list[dict[str, Any]] = []
    missing_trace_ids: list[str] = []
    processed = 0
    for example in _iter_examples(input_path, max_queries):
        trace_row = trace_rows.get(str(example.query_id))
        if trace_row is None:
            missing_trace_ids.append(str(example.query_id))
            continue
        state = build_query_graph_state(example, cfg, trace_row)
        query_rows = terminal_trace_rows(
            example=example,
            dataset=dataset,
            state=state,
            trace_row=trace_row,
        )
        qa_row = qa_rows.get(str(example.query_id), {})
        for row in query_rows:
            row["b2_qa_f1"] = qa_row.get("f1")
            row["b2_answer_in_context"] = qa_row.get("answer_coverage")
            row["b2_rendered_recall"] = qa_row.get("context_recall")
        terminal_rows.extend(query_rows)
        processed += 1
        if processed % 25 == 0:
            print(f"[{dataset}] processed {processed} queries", flush=True)

    objective_rows = objective_alignment_rows(terminal_rows)
    aggregates = aggregate_objective_rows(objective_rows)
    alignment = objective_alignment_summary(objective_rows)
    signal = support_tree_objective_signal(aggregates, alignment)
    metrics = {
        "dataset": dataset,
        "num_queries": processed,
        "missing_trace_query_ids": missing_trace_ids,
        "aggregates": aggregates,
        "objective_alignment": alignment,
        "signal_summary": signal,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "support_tree_objective_trace.jsonl", objective_rows)
    (out_dir / "support_tree_objective_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(signal, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run support-tree objective alignment diagnostics without changing B2.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--b2-trace", required=True)
    parser.add_argument("--b2-qa")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-queries", type=int, default=500)
    args = parser.parse_args()
    run_support_tree_objective(
        dataset=args.dataset,
        config_path=Path(args.config),
        input_path=Path(args.input),
        b2_trace_path=Path(args.b2_trace),
        b2_qa_path=Path(args.b2_qa) if args.b2_qa else None,
        out_dir=Path(args.out_dir),
        max_queries=args.max_queries,
    )


if __name__ == "__main__":
    main()
