#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pamae_rag.data.io import read_jsonl, write_jsonl
from pamae_rag.diagnostics.full_pipeline_bottleneck import (
    aggregate_full_pipeline_trace,
    full_pipeline_trace_row,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_trace(
    *,
    input_path: Path,
    b2_dir: Path,
    out_dir: Path,
    dataset: str,
    limit: int | None,
) -> None:
    examples = read_jsonl(input_path, limit=limit)
    b2_rows = {str(row.get("query_id")): row for row in _read_jsonl(b2_dir / "retrieval_trace.jsonl")}
    qa_rows = {str(row.get("query_id")): row for row in _read_jsonl(b2_dir / "qa.jsonl")}
    rows: list[dict[str, Any]] = []
    for example in examples:
        retrieval_row = b2_rows.get(example.query_id)
        if retrieval_row is None:
            continue
        rows.append(
            full_pipeline_trace_row(
                example=example,
                retrieval_row=retrieval_row,
                qa_row=qa_rows.get(example.query_id),
                dataset=dataset,
            )
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "full_pipeline_trace.jsonl", rows)
    aggregate = aggregate_full_pipeline_trace(rows)
    aggregate["dataset"] = dataset
    aggregate["num_queries"] = len(rows)
    (out_dir / "full_pipeline_bottleneck_metrics.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Write full pipeline bottleneck trace from B2 retrieval outputs.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--b2-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    write_trace(input_path=args.input, b2_dir=args.b2_dir, out_dir=args.out_dir, dataset=args.dataset, limit=args.limit)


if __name__ == "__main__":
    main()
