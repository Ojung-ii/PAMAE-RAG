#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT=""
INPUT=""
MODE="diagnostic"
GENERATE_CACHE="auto"
PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/QMRAG/bin/python}"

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
    --mode)
      MODE="$2"
      shift 2
      ;;
    --generate-cache)
      GENERATE_CACHE="$2"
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

case "${DATASET}" in
  hotpotqa|2wikimultihopqa)
    ;;
  *)
    echo "Unsupported primary dataset for this diagnostic: ${DATASET}" >&2
    exit 2
    ;;
esac

if [[ -z "${OUT_ROOT}" ]]; then
  OUT_ROOT="outputs/b2_rendering_order_gap/${DATASET}"
fi

RAW_QA="data/processed/${DATASET}.json"
RAW_CORPUS="data/processed/${DATASET}_corpus.json"
CURRENT_CONFIG="configs/content_graph/${DATASET}_content_graph_refine_cell.yaml"
B2_CONFIG="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

mkdir -p "${OUT_ROOT}/inputs"
if [[ -z "${INPUT}" ]]; then
  INPUT="${OUT_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
  "${PYTHON_BIN}" scripts/prepare_dataset.py \
    --dataset "${DATASET}" \
    --qa "${RAW_QA}" \
    --corpus "${RAW_CORPUS}" \
    --output "${INPUT}" \
    --limit "${MAX_QUERIES}"
fi

if [[ ! -f "${INPUT}" ]]; then
  echo "Missing input file: ${INPUT}" >&2
  exit 2
fi

case "${GENERATE_CACHE}" in
  auto)
    if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
      GENERATE_CACHE="always"
    else
      GENERATE_CACHE="never"
    fi
    ;;
  always|never)
    ;;
  *)
    echo "--generate-cache must be one of: auto, always, never" >&2
    exit 2
    ;;
esac

if [[ "${GENERATE_CACHE}" == "always" ]]; then
  "${PYTHON_BIN}" scripts/generate_compatible_embedding_cache.py \
    --config "${B2_CONFIG}" \
    --input "${INPUT}" \
    --output-dir "${OUT_ROOT}" \
    --dataset "${DATASET}" \
    --limit "${MAX_QUERIES}" \
    --batch-size "${SEMANTIC_BATCH_SIZE:-8}" \
    --device "${SEMANTIC_DEVICE:-auto}" \
    --max-length "${SEMANTIC_MAX_LENGTH:-1024}"
elif [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  echo "Rerun with --generate-cache always if you intend to fill the compatible cache." >&2
  exit 2
else
  echo "Using existing compatible cache metadata: ${CACHE_ROOT}/metadata.json"
fi

run_variant() {
  local renderer="$1"
  local config="$2"
  local override="${3:-}"
  local out_dir="${OUT_ROOT}/entity_chunk_reference_${renderer}_${MODE}"
  local args=(
    scripts/run_b2_runtime_profile_variant.py
    --config "${config}"
    --input "${INPUT}"
    --output-dir "${out_dir}"
    --renderer-mode "${renderer}"
    --runtime-mode "${MODE}"
    --limit "${MAX_QUERIES}"
    --max-context-tokens 512
  )
  if [[ -n "${override}" ]]; then
    args+=(--renderer-override "${override}")
  fi
  "${PYTHON_BIN}" "${args[@]}"
}

run_variant "current_renderer" "${CURRENT_CONFIG}"
run_variant "tree_shell1_semantic_query_order" "${B2_CONFIG}"
run_variant "tree_local_shell_interleave" "${B2_CONFIG}" "tree_local_shell_interleave"
run_variant "tree_local_shell_round_robin" "${B2_CONFIG}" "tree_local_shell_round_robin"

"${PYTHON_BIN}" scripts/run_b2_candidate_pool_answer_oracle.py \
  --input "${INPUT}" \
  --b2-retrieval "${OUT_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order_${MODE}/retrieval_trace.jsonl" \
  --output-dir "${OUT_ROOT}/entity_chunk_reference_b2_candidate_pool_answer_oracle" \
  --limit "${MAX_QUERIES}" \
  --max-context-tokens 512
