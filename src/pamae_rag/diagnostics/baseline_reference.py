from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REQUIRED_BASELINE_FIELDS = (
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

EXPECTED_DATASETS = ("hotpotqa", "2wikimultihopqa", "musique", "popqa")
EXPECTED_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")
NUMERIC_FIELDS = tuple(field for field in REQUIRED_BASELINE_FIELDS if field not in {"dataset", "method"})


@dataclass(frozen=True)
class BaselineReference:
    baseline_protocol_name: str
    prompt_name: str
    source: str
    notes: str
    rows: tuple[dict[str, Any], ...]
    reference_rows_available: bool = True
    missing_reason: str | None = None

    @property
    def datasets(self) -> set[str]:
        return {str(row["dataset"]) for row in self.rows}

    @property
    def methods(self) -> set[str]:
        return {str(row["method"]) for row in self.rows}

    @property
    def has_numeric_values(self) -> bool:
        return any(row.get("F1") is not None for row in self.rows)

    @property
    def strict_paired_comparison_possible(self) -> bool:
        return False

    @property
    def aggregate_baseline_comparison_possible(self) -> bool:
        return self.reference_rows_available and self.has_numeric_values

    def validate_schema(self) -> None:
        missing_datasets = sorted(set(EXPECTED_DATASETS) - self.datasets)
        missing_methods = sorted(set(EXPECTED_METHODS) - self.methods)
        if missing_datasets:
            raise ValueError(f"Baseline reference missing datasets: {missing_datasets}")
        if missing_methods:
            raise ValueError(f"Baseline reference missing methods: {missing_methods}")
        for i, row in enumerate(self.rows):
            missing = [field for field in REQUIRED_BASELINE_FIELDS if field not in row]
            if missing:
                raise ValueError(f"Baseline row {i} missing fields: {missing}")


def _coerce_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    out = {field: row.get(field) for field in REQUIRED_BASELINE_FIELDS}
    out["dataset"] = str(out["dataset"])
    out["method"] = str(out["method"])
    for field in NUMERIC_FIELDS:
        out[field] = _coerce_number(out[field])
    return out


def _load_csv(path: Path) -> BaselineReference:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = tuple(_normalize_row(row) for row in csv.DictReader(handle))
    ref = BaselineReference(
        baseline_protocol_name="common_prompt_native",
        prompt_name="common_qa",
        source="user_provided_table",
        notes="aggregate reference table; exact query IDs must be verified before strict paired comparison",
        rows=rows,
        reference_rows_available=bool(rows) and any(row.get("F1") is not None for row in rows),
    )
    ref.validate_schema()
    return ref


def _load_yaml(path: Path) -> BaselineReference:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Baseline reference must be a mapping: {path}")
    rows = tuple(_normalize_row(row) for row in data.get("rows", ()))
    ref = BaselineReference(
        baseline_protocol_name=str(data.get("baseline_protocol_name", "common_prompt_native")),
        prompt_name=str(data.get("prompt_name", "common_qa")),
        source=str(data.get("source", "user_provided_table")),
        notes=str(data.get("notes", "")),
        rows=rows,
        reference_rows_available=bool(data.get("reference_rows_available", True)),
        missing_reason=data.get("missing_reason"),
    )
    ref.validate_schema()
    return ref


def load_baseline_reference(path: str | Path) -> BaselineReference:
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        return _load_yaml(path)
    if path.suffix.lower() == ".csv":
        return _load_csv(path)
    raise ValueError(f"Unsupported baseline reference format: {path}")


__all__ = [
    "BaselineReference",
    "EXPECTED_DATASETS",
    "EXPECTED_METHODS",
    "REQUIRED_BASELINE_FIELDS",
    "load_baseline_reference",
]
