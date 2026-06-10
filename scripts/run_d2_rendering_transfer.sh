#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES="500"
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
OUT_ROOT="outputs/d2_rendering_transfer"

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
OUT_DIR="${OUT_ROOT}/${DATASET}"
CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"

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
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing compatible semantic cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  exit 1
fi

export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

PYTHONPATH=src python scripts/run_d2_rendering_transfer.py \
  --dataset "${DATASET}" \
  --config "${CONFIG}" \
  --input "${INPUT}" \
  --b2-trace "${TRACE}" \
  --out-dir "${OUT_DIR}" \
  --max-queries "${MAX_QUERIES}"
