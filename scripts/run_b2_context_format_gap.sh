#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT="outputs/b2_context_format_gap"
INPUT=""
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
    echo "Unsupported primary dataset for B2 context format gap: ${DATASET}" >&2
    exit 2
    ;;
esac

DATASET_ROOT="${OUT_ROOT}/${DATASET}"
mkdir -p "${DATASET_ROOT}"

RAW_QA="data/processed/${DATASET}.json"
RAW_CORPUS="data/processed/${DATASET}_corpus.json"
if [[ -z "${INPUT}" ]]; then
  if [[ -f "outputs/b2_oracle_gap_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" ]]; then
    INPUT="outputs/b2_oracle_gap_common_prompt/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
  elif [[ -f "outputs/b2_robustness/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl" ]]; then
    INPUT="outputs/b2_robustness/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
  else
    INPUT="${DATASET_ROOT}/inputs/examples_${MAX_QUERIES}.jsonl"
  fi
fi

if [[ ! -f "${INPUT}" ]]; then
  mkdir -p "$(dirname "${INPUT}")"
  "${PYTHON_BIN}" scripts/prepare_dataset.py \
    --dataset "${DATASET}" \
    --qa "${RAW_QA}" \
    --corpus "${RAW_CORPUS}" \
    --output "${INPUT}" \
    --limit "${MAX_QUERIES}"
fi

CACHE_ROOT="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
if [[ ! -f "${CACHE_ROOT}/metadata.json" ]]; then
  echo "Missing NV-Embed-v2 cache metadata: ${CACHE_ROOT}/metadata.json" >&2
  echo "This diagnostic does not generate large semantic caches. Reuse a validated cache or run the cache preparation separately." >&2
  exit 2
fi
export PAMAE_SEMANTIC_CACHE_DIR="${CACHE_ROOT}"

CURRENT_CONFIG="configs/content_graph/${DATASET}_content_graph_refine_cell.yaml"
METRIC_CONFIG="configs/content_graph/${DATASET}_content_graph_metric_path_carrier.yaml"
B2_CONFIG="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"

run_if_needed() {
  local out_dir="$1"
  shift
  if [[ -f "${out_dir}/runtime_metrics.json" && -f "${out_dir}/qa_metrics.json" && -z "${FORCE_RERUN:-}" ]]; then
    echo "Skipping completed run: ${out_dir}"
    return 0
  fi
  "$@"
}

run_if_needed "${DATASET_ROOT}/entity_chunk_reference_current_renderer" \
  "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${CURRENT_CONFIG}" \
    --input "${INPUT}" \
    --output-dir "${DATASET_ROOT}/entity_chunk_reference_current_renderer" \
    --renderer-mode current_renderer \
    --runtime-mode diagnostic \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512

run_if_needed "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order" \
  "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${B2_CONFIG}" \
    --input "${INPUT}" \
    --output-dir "${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order" \
    --renderer-mode tree_shell1_semantic_query_order \
    --runtime-mode diagnostic \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512

B2_DIR="${DATASET_ROOT}/entity_chunk_reference_tree_shell1_semantic_query_order"
for format_name in \
  b2_flat_original \
  b2_title_grouped \
  b2_path_grouped \
  b2_compact_evidence_blocks \
  b2_numbered_evidence_blocks
do
  run_if_needed "${DATASET_ROOT}/entity_chunk_reference_${format_name}" \
    "${PYTHON_BIN}" scripts/run_b2_context_format_variant.py \
      --input "${INPUT}" \
      --b2-retrieval "${B2_DIR}/retrieval_trace.jsonl" \
      --b2-metrics "${B2_DIR}/runtime_metrics.json" \
      --output-dir "${DATASET_ROOT}/entity_chunk_reference_${format_name}" \
      --format-name "${format_name}" \
      --limit "${MAX_QUERIES}"
done
