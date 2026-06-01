from pathlib import Path

from pamae_rag.diagnostics.baseline_reference import (
    EXPECTED_DATASETS,
    EXPECTED_METHODS,
    REQUIRED_BASELINE_FIELDS,
    load_baseline_reference,
)
from pamae_rag.diagnostics.common_prompt import (
    COMMON_QA_PROMPT_HASH,
    common_qa_prompt_hash,
    common_qa_prompt_text_exact_match,
)


def test_common_prompt_hash_is_fixed() -> None:
    assert common_qa_prompt_hash() == COMMON_QA_PROMPT_HASH
    assert common_qa_prompt_text_exact_match() is True


def test_common_prompt_native_reference_schema_and_coverage() -> None:
    ref = load_baseline_reference("configs/baselines/common_prompt_native_reference.yaml")
    assert ref.baseline_protocol_name == "common_prompt_native"
    assert ref.prompt_name == "common_qa"
    assert ref.source == "user_provided_table"
    assert ref.datasets == set(EXPECTED_DATASETS)
    assert ref.methods == set(EXPECTED_METHODS)
    for row in ref.rows:
        assert set(REQUIRED_BASELINE_FIELDS).issubset(row)
    assert ref.reference_rows_available is False
    assert ref.aggregate_baseline_comparison_possible is False
    assert ref.strict_paired_comparison_possible is False


def test_baseline_csv_parser_accepts_numeric_reference_table(tmp_path: Path) -> None:
    path = tmp_path / "reference.csv"
    header = ",".join(REQUIRED_BASELINE_FIELDS)
    rows = []
    for dataset in EXPECTED_DATASETS:
        for method in EXPECTED_METHODS:
            rows.append(
                ",".join(
                    [
                        dataset,
                        method,
                        "0.5",
                        "0.1",
                        "0.2",
                        "100",
                        "200",
                        "2.0",
                        "0.3",
                        "0.4",
                        "0.34",
                        "10",
                        "20",
                        "30",
                    ]
                )
            )
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    ref = load_baseline_reference(path)
    assert ref.reference_rows_available is True
    assert ref.aggregate_baseline_comparison_possible is True
    assert ref.has_numeric_values is True
