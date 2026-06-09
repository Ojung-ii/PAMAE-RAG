#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES="500"
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
OUT_ROOT="outputs/b2_support_tree_objective"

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
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "--dataset is required" >&2
  exit 2
fi

CONFIG="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
INPUT="${SOURCE_ROOT}/${DATASET}/inputs/examples_500.jsonl"
TRACE="${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_tree_shell1_semantic_query_order_diagnostic_trace/retrieval_trace.jsonl"
QA="${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_tree_shell1_semantic_query_order/qa.jsonl"
OUT_DIR="${OUT_ROOT}/${DATASET}"

if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config: ${CONFIG}" >&2
  exit 1
fi
if [[ ! -f "${INPUT}" ]]; then
  echo "Missing input examples: ${INPUT}" >&2
  exit 1
fi
if [[ ! -f "${TRACE}" ]]; then
  echo "Missing B2 diagnostic trace: ${TRACE}" >&2
  exit 1
fi
if [[ ! -f "${QA}" ]]; then
  echo "Missing B2 QA trace: ${QA}" >&2
  exit 1
fi

PYTHONPATH=src python scripts/run_support_tree_objective.py \
  --dataset "${DATASET}" \
  --config "${CONFIG}" \
  --input "${INPUT}" \
  --b2-trace "${TRACE}" \
  --b2-qa "${QA}" \
  --out-dir "${OUT_DIR}" \
  --max-queries "${MAX_QUERIES}"
