#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT="outputs/b2_boundary_title_ablation"
PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/QMRAG/bin/python}"
INPUT=""

export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/home/dilab/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/dilab/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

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
    echo "Unsupported primary dataset for boundary-title ablation: ${DATASET}" >&2
    exit 2
    ;;
esac

CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

if [[ -z "${INPUT}" ]]; then
  for candidate in \
    "outputs/b2_boundary_title_ablation/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_context_format_gap/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/full_pipeline_bottleneck_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_rendering_order_gap/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_oracle_gap_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"; do
    if [[ -f "${candidate}" ]]; then
      INPUT="${candidate}"
      break
    fi
  done
fi

if [[ -z "${INPUT}" || ! -f "${INPUT}" ]]; then
  echo "Missing input file for ${DATASET} ${MAX_QUERIES}; pass --input explicitly." >&2
  exit 2
fi
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  exit 2
fi

DATASET_ROOT="${OUT_ROOT}/${DATASET}"
mkdir -p "${DATASET_ROOT}/inputs"
if [[ ! -e "${DATASET_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl" ]]; then
  ln -s "$(realpath "${INPUT}")" "${DATASET_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
fi

"${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
  --config "${CURRENT_CONFIG}" \
  --input "${INPUT}" \
  --output-dir "${DATASET_ROOT}/entity_chunk_reference_current_renderer" \
  --renderer-mode current_renderer \
  --runtime-mode production \
  --limit "${MAX_QUERIES}" \
  --max-context-tokens 512

"${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
  --config "${B2_CONFIG}" \
  --input "${INPUT}" \
  --output-dir "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order" \
  --renderer-mode tree_shell1_semantic_query_order \
  --runtime-mode production \
  --limit "${MAX_QUERIES}" \
  --max-context-tokens 512

"${PYTHON_BIN}" scripts/run_b2_boundary_title_format_variants.py \
  --dataset "${DATASET}" \
  --input "${INPUT}" \
  --b2-trace "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order/retrieval_trace.jsonl" \
  --output-root "${DATASET_ROOT}" \
  --limit "${MAX_QUERIES}"
