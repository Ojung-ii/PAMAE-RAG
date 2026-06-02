#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT="outputs/b2_metadata_surface_format"
INPUT=""
MODE="production"

if [[ -x "/home/ojungii/miniconda3/envs/pamae-rag/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/pamae-rag/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/home/dilab/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/dilab/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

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
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --input)
      INPUT="$2"
      shift 2
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "Missing required --dataset." >&2
  exit 2
fi

case "${DATASET}" in
  hotpotqa)
    CURRENT_CONFIG="configs/content_graph/hotpotqa_content_graph_refine_cell.yaml"
    B2_CONFIG="configs/content_graph/hotpotqa_content_graph_b2_semantic_carrier.yaml"
    ;;
  2wikimultihopqa)
    CURRENT_CONFIG="configs/content_graph/2wikimultihopqa_content_graph_refine_cell.yaml"
    B2_CONFIG="configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml"
    ;;
  *)
    echo "Unsupported dataset for metadata surface format run: ${DATASET}" >&2
    exit 2
    ;;
esac

DATA_ROOT="${OUT_ROOT}/${DATASET}"
CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
export PAMAE_SEMANTIC_CACHE_DIR="${PAMAE_SEMANTIC_CACHE_DIR:-${CACHE_ROOT}}"

if [[ -z "${INPUT}" ]]; then
  CANDIDATES=(
    "${DATA_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/b2_boundary_title_ablation/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/b2_context_format_gap/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/full_pipeline_bottleneck_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/b2_rendering_order_gap/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/b2_oracle_gap_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
    "outputs/b2_robustness/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
  )
  for candidate in "${CANDIDATES[@]}"; do
    if [[ -f "${candidate}" ]]; then
      INPUT="${candidate}"
      break
    fi
  done
fi

if [[ -z "${INPUT}" || ! -f "${INPUT}" ]]; then
  echo "Missing input file for ${DATASET}; pass --input explicitly." >&2
  exit 2
fi
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  exit 2
fi

mkdir -p "${DATA_ROOT}/inputs"
if [[ "${INPUT}" != "${DATA_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl" ]]; then
  cp "${INPUT}" "${DATA_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
  INPUT="${DATA_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
fi

CURRENT_OUT="${DATA_ROOT}/entity_chunk_reference_current_renderer_${MODE}"
B2_OUT="${DATA_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order_${MODE}"

"${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
  --config "${CURRENT_CONFIG}" \
  --input "${INPUT}" \
  --output-dir "${CURRENT_OUT}" \
  --renderer-mode current_renderer \
  --runtime-mode "${MODE}" \
  --limit "${MAX_QUERIES}" \
  --max-context-tokens 512

"${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
  --config "${B2_CONFIG}" \
  --input "${INPUT}" \
  --output-dir "${B2_OUT}" \
  --renderer-mode tree_shell1_semantic_query_order \
  --runtime-mode "${MODE}" \
  --limit "${MAX_QUERIES}" \
  --max-context-tokens 512

"${PYTHON_BIN}" scripts/run_b2_metadata_surface_format_variants.py \
  --dataset "${DATASET}" \
  --input "${INPUT}" \
  --b2-trace "${B2_OUT}/retrieval_trace.jsonl" \
  --output-root "${DATA_ROOT}" \
  --limit "${MAX_QUERIES}"
