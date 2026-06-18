#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES="500"
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
OUT_ROOT="outputs/chunk_grounded_rho_alignment"
GPU_ID="${CUDA_VISIBLE_DEVICES:-1}"
PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/pamae-rag/bin/python}"
CACHE_ROOT=""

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
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --cache-root)
      CACHE_ROOT="$2"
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

INPUT="${SOURCE_ROOT}/${DATASET}/inputs/examples_500.jsonl"
if [[ ! -f "${INPUT}" ]]; then
  echo "Missing input examples: ${INPUT}" >&2
  exit 1
fi

if [[ -z "${CACHE_ROOT}" ]]; then
  CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
fi
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  exit 1
fi
export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

declare -A CONFIGS
CONFIGS[current]="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
CONFIGS[chunk_text_query]="configs/content_graph/${DATASET}_content_graph_b2_chunk_text_query_rho.yaml"
CONFIGS[chunk_entity_salience]="configs/content_graph/${DATASET}_content_graph_b2_chunk_entity_salience_rho.yaml"
CONFIGS[chunk_grounded_node]="configs/content_graph/${DATASET}_content_graph_b2_chunk_grounded_node_rho.yaml"

for VARIANT in current chunk_text_query chunk_entity_salience chunk_grounded_node; do
  CONFIG="${CONFIGS[${VARIANT}]}"
  if [[ ! -f "${CONFIG}" ]]; then
    echo "Missing config for ${VARIANT}: ${CONFIG}" >&2
    exit 1
  fi
  OUT_DIR="${OUT_ROOT}/${DATASET}/${VARIANT}"
  echo "[${DATASET}] running ${VARIANT} on GPU ${GPU_ID} with ${PYTHON_BIN}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONPATH=src "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${CONFIG}" \
    --input "${INPUT}" \
    --output-dir "${OUT_DIR}" \
    --renderer-mode "tree_shell1_semantic_query_order:${VARIANT}" \
    --runtime-mode diagnostic \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512
done
