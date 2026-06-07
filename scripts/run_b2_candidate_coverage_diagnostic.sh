#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
OUT_ROOT="outputs/b2_candidate_coverage_diagnostic"
BASELINE_TABLE="outputs/baseline_references/common_prompt_native_reference.csv"
PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/pamae-rag/bin/python}"

export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --max-queries)
      MAX_QUERIES="$2"
      shift 2
      ;;
    --source-root)
      SOURCE_ROOT="$2"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --baseline-table)
      BASELINE_TABLE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "Missing required --dataset" >&2
  exit 2
fi

if [[ ! -f "${SOURCE_ROOT}/${DATASET}/inputs/examples_500.jsonl" ]]; then
  echo "Missing source diagnostic examples for ${DATASET}: ${SOURCE_ROOT}/${DATASET}/inputs/examples_500.jsonl" >&2
  exit 2
fi

"${PYTHON_BIN}" scripts/compare_b2_candidate_coverage_diagnostic.py \
  --root "${OUT_ROOT}" \
  --source-root "${SOURCE_ROOT}" \
  --datasets "${DATASET}" \
  --baseline-table "${BASELINE_TABLE}" \
  --max-queries "${MAX_QUERIES}" \
  --out "${OUT_ROOT}/${DATASET}/B2_CANDIDATE_COVERAGE_DIAGNOSTIC_${MAX_QUERIES}.md"
