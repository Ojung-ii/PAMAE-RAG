from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_COMMON_PROMPT_NATIVE_COLUMNS = (
    "dataset",
    "method",
    "Recall@5",
    "EM",
    "F1",
    "avg_context_tokens",
    "avg_prompt_tokens",
    "F1_per_1k_ctx",
    "SF-P",
    "SF-R",
    "SF-F1",
    "retrieval_ms",
    "generation_ms",
    "total_ms",
)

COMMON_PROMPT_NATIVE_DATASETS = ("hotpotqa", "2wikimultihopqa", "musique", "popqa")
COMMON_PROMPT_NATIVE_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")
NUMERIC_COMMON_PROMPT_NATIVE_COLUMNS = tuple(
    column for column in REQUIRED_COMMON_PROMPT_NATIVE_COLUMNS if column not in {"dataset", "method"}
)


@dataclass(frozen=True)
class BaselineReference:
    rows: tuple[dict[str, Any], ...]

    def by_dataset_method(self) -> dict[tuple[str, str], dict[str, Any]]:
        return {(str(row["dataset"]), str(row["method"])): row for row in self.rows}

    def rows_for_dataset(self, dataset: str) -> list[dict[str, Any]]:
        return [row for row in self.rows if row["dataset"] == dataset]


def load_common_prompt_native_reference(path: str | Path) -> BaselineReference:
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [column for column in REQUIRED_COMMON_PROMPT_NATIVE_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"Missing Common Prompt Native baseline columns: {missing}")

        rows: list[dict[str, Any]] = []
        for line_no, raw in enumerate(reader, start=2):
            row: dict[str, Any] = {
                "dataset": str(raw.get("dataset") or "").strip(),
                "method": str(raw.get("method") or "").strip(),
            }
            if not row["dataset"] or not row["method"]:
                raise ValueError(f"Baseline row {line_no} has missing dataset or method")
            for column in NUMERIC_COMMON_PROMPT_NATIVE_COLUMNS:
                value = raw.get(column)
                try:
                    row[column] = float(value)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Baseline row {line_no} column {column!r} is not numeric: {value!r}") from exc
            rows.append(row)

    reference = BaselineReference(rows=tuple(rows))
    validate_common_prompt_native_reference(reference)
    return reference


def validate_common_prompt_native_reference(reference: BaselineReference) -> dict[str, Any]:
    rows = list(reference.rows)
    if len(rows) != 24:
        raise ValueError(f"Expected 24 Common Prompt Native rows, found {len(rows)}")
    datasets = sorted({str(row["dataset"]) for row in rows})
    methods_by_dataset: dict[str, set[str]] = {}
    for row in rows:
        methods_by_dataset.setdefault(str(row["dataset"]), set()).add(str(row["method"]))

    expected_datasets = sorted(COMMON_PROMPT_NATIVE_DATASETS)
    if datasets != expected_datasets:
        raise ValueError(f"Expected datasets {expected_datasets}, found {datasets}")

    expected_methods = set(COMMON_PROMPT_NATIVE_METHODS)
    for dataset in COMMON_PROMPT_NATIVE_DATASETS:
        methods = methods_by_dataset.get(dataset, set())
        if methods != expected_methods:
            raise ValueError(f"Dataset {dataset!r} expected methods {sorted(expected_methods)}, found {sorted(methods)}")
        if ("ACE-RAG" not in methods):
            raise ValueError(f"Dataset {dataset!r} is missing ACE-RAG baseline")

    return {
        "row_count": len(rows),
        "dataset_count": len(datasets),
        "methods_per_dataset": {dataset: len(methods_by_dataset[dataset]) for dataset in datasets},
        "ace_rag_dataset_count": sum(1 for dataset in datasets if "ACE-RAG" in methods_by_dataset[dataset]),
    }

