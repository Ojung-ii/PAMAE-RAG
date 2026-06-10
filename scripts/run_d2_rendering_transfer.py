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
from pamae_rag.diagnostics.d2_rendering_transfer import (
    D0_VARIANT,
    D2_VARIANT,
    D5_VARIANT,
    aggregate_transfer_rows,
    ensure_b2_cache_available,
    ensure_common_prompt,
    prediction_summary_row,
    render_terminal_variant,
    transfer_dataset_summary,
    transfer_signal,
)
from pamae_rag.diagnostics.terminal_set_diagnostic import build_query_graph_state
from pamae_rag.qa.metrics import normalize_answer
from pamae_rag.qa.runner import run_qa


PREDICTION_NAMES = {
    D0_VARIANT: "d0_b2_production_replay",
    D2_VARIANT: "d2_render_probe",
    D5_VARIANT: "d5_oracle_answer_terminal_render_probe",
}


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


def _context_text(example: Any, node_ids: list[str]) -> str:
    by_id = {str(node.node_id): node for node in example.nodes}
    return "\n\n".join(str(by_id[node_id].text) for node_id in node_ids if node_id in by_id)


def _prediction_in_context(prediction: str, context: str) -> bool:
    pred = normalize_answer(prediction)
    return bool(pred and f" {pred} " in f" {normalize_answer(context)} ")


def _augment_qa_rows_with_prediction_context(
    qa_rows: dict[str, dict[str, Any]],
    examples: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for query_id, row in qa_rows.items():
        example = examples.get(query_id)
        item = dict(row)
        if example is not None:
            context = _context_text(example, [str(value) for value in item.get("context_node_ids", [])])
            item["prediction_in_context"] = _prediction_in_context(str(item.get("prediction") or ""), context)
        else:
            item["prediction_in_context"] = False
        out[query_id] = item
    return out


def _write_variant_predictions(out_dir: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = out_dir / f"{name}_predictions.jsonl"
    write_jsonl(path, rows)
    return path


def run_d2_rendering_transfer(
    *,
    dataset: str,
    config_path: Path,
    input_path: Path,
    b2_trace_path: Path,
    out_dir: Path,
    max_queries: int | None,
) -> dict[str, Any]:
    ensure_common_prompt()
    cfg = load_config(config_path)
    cache_validation = ensure_b2_cache_available(cfg)
    trace_rows = _read_jsonl_by_query_id(b2_trace_path)
    examples: dict[str, Any] = {}
    predictions_by_variant: dict[str, list[dict[str, Any]]] = {variant: [] for variant in PREDICTION_NAMES}
    missing_trace_ids: list[str] = []
    processed = 0
    for example in _iter_examples(input_path, max_queries):
        examples[str(example.query_id)] = example
        trace_row = trace_rows.get(str(example.query_id))
        if trace_row is None:
            missing_trace_ids.append(str(example.query_id))
            continue
        state = build_query_graph_state(example, cfg, trace_row)
        for variant in PREDICTION_NAMES:
            predictions_by_variant[variant].append(
                render_terminal_variant(
                    example=example,
                    state=state,
                    cfg=cfg,
                    terminal_variant=variant,
                    trace_row=trace_row,
                )
            )
        processed += 1
        if processed % 25 == 0:
            print(f"[{dataset}] rendered {processed} queries", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_summary_rows: list[dict[str, Any]] = []
    qa_metrics_by_variant: dict[str, dict[str, Any]] = {}
    for variant, rows in predictions_by_variant.items():
        name = PREDICTION_NAMES[variant]
        prediction_path = _write_variant_predictions(out_dir, name, rows)
        qa_path = out_dir / f"{name}_qa.jsonl"
        metrics_path = out_dir / f"{name}_qa_metrics.json"
        qa_metrics = run_qa(
            input_path=input_path,
            prediction_path=prediction_path,
            output_path=qa_path,
            metrics_output_path=metrics_path,
            limit=max_queries,
        )
        qa_metrics_by_variant[variant] = qa_metrics.to_json()
        qa_rows = _augment_qa_rows_with_prediction_context(_read_jsonl_by_query_id(qa_path), examples)
        for prediction in rows:
            query_id = str(prediction["query_id"])
            trace_summary_rows.append(
                prediction_summary_row(
                    dataset=dataset,
                    variant=variant,
                    prediction_row=prediction,
                    qa_row=qa_rows.get(query_id),
                )
            )

    aggregates = aggregate_transfer_rows(trace_summary_rows)
    dataset_summary = transfer_dataset_summary(trace_summary_rows)
    signal = transfer_signal(aggregates, dataset_summary)
    metrics = {
        "dataset": dataset,
        "num_queries": processed,
        "missing_trace_query_ids": missing_trace_ids,
        "cache_validation": cache_validation,
        "qa_metrics_by_variant": qa_metrics_by_variant,
        "aggregates": aggregates,
        "transfer_summary": dataset_summary,
        "signal_summary": signal,
    }
    write_jsonl(out_dir / "d2_rendering_transfer_trace.jsonl", trace_summary_rows)
    (out_dir / "d2_rendering_transfer_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(signal, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D2 rendering transfer diagnostics without production adoption.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--b2-trace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-queries", type=int, default=500)
    args = parser.parse_args()
    run_d2_rendering_transfer(
        dataset=args.dataset,
        config_path=Path(args.config),
        input_path=Path(args.input),
        b2_trace_path=Path(args.b2_trace),
        out_dir=Path(args.out_dir),
        max_queries=args.max_queries,
    )


if __name__ == "__main__":
    main()
