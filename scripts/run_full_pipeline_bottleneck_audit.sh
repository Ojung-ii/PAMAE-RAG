#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT="outputs/full_pipeline_bottleneck_common_prompt"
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
  hotpotqa|2wikimultihopqa)
    ;;
  *)
    echo "Unsupported primary dataset for this audit: ${DATASET}" >&2
    exit 2
    ;;
esac

CURRENT_CONFIG="configs/content_graph/${DATASET}_content_graph_refine_cell.yaml"
B2_CONFIG="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

if [[ -z "${INPUT}" ]]; then
  for candidate in \
    "outputs/full_pipeline_bottleneck_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_oracle_gap_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_rendering_order_gap/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" \
    "outputs/b2_robustness/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"; do
    if [[ -f "${candidate}" ]]; then
      INPUT="${candidate}"
      break
    fi
  done
fi

if [[ -z "${INPUT}" || ! -f "${INPUT}" ]]; then
  echo "Missing input examples for ${DATASET} ${MAX_QUERIES}; pass --input explicitly." >&2
  exit 2
fi
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  exit 2
fi

DATASET_ROOT="${OUT_ROOT}/${DATASET}"
mkdir -p "${DATASET_ROOT}/inputs"
INPUT_LINK="${DATASET_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
if [[ ! -e "${INPUT_LINK}" ]]; then
  ln -s "$(realpath "${INPUT}")" "${INPUT_LINK}"
fi

run_retrieval_if_needed() {
  local variant="$1"
  local config="$2"
  local out_dir="${DATASET_ROOT}/entity_chunk_reference_${variant}"
  if [[ -f "${out_dir}/qa_metrics.json" && -f "${out_dir}/runtime_metrics.json" && -f "${out_dir}/retrieval_trace.jsonl" ]]; then
    echo "Skipping completed run: ${out_dir}"
    return 0
  fi
  "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${config}" \
    --input "${INPUT_LINK}" \
    --output-dir "${out_dir}" \
    --renderer-mode "${variant}" \
    --runtime-mode diagnostic \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512
}

run_retrieval_if_needed "current_renderer" "${CURRENT_CONFIG}"
run_retrieval_if_needed "tree_shell1_semantic_query_order" "${B2_CONFIG}"

"${PYTHON_BIN}" scripts/run_full_pipeline_oracle_variants.py \
  --input "${INPUT_LINK}" \
  --b2-dir "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order" \
  --out-root "${DATASET_ROOT}" \
  --limit "${MAX_QUERIES}"

"${PYTHON_BIN}" scripts/write_full_pipeline_bottleneck_trace.py \
  --input "${INPUT_LINK}" \
  --b2-dir "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order" \
  --out-dir "${DATASET_ROOT}" \
  --dataset "${DATASET}" \
  --limit "${MAX_QUERIES}"
