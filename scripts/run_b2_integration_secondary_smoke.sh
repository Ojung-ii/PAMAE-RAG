#!/usr/bin/env bash
set -euo pipefail

MAX_QUERIES=300
OUT_ROOT="outputs/b2_integration"
PYTHON_BIN="${PYTHON_BIN:-/home/ojungii/miniconda3/envs/QMRAG/bin/python}"
DATASETS=()

export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/home/dilab/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/dilab/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-queries)
      MAX_QUERIES="$2"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --datasets)
      shift
      DATASETS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        DATASETS+=("$1")
        shift
      done
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${#DATASETS[@]}" -eq 0 ]]; then
  DATASETS=("musique" "popqa")
fi

for dataset in "${DATASETS[@]}"; do
  dataset_root="${OUT_ROOT}/${dataset}"
  mkdir -p "${dataset_root}"
  current_config="configs/content_graph/${dataset}_content_graph_refine_cell.yaml"
  b2_config="configs/content_graph/${dataset}_content_graph_b2_semantic_carrier.yaml"
  input="outputs/b2_robustness/${dataset}/inputs/examples_${MAX_QUERIES}.jsonl"
  cache_root="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${dataset}"
  if [[ ! -f "${current_config}" || ! -f "${b2_config}" || ! -f "${input}" || ! -f "${cache_root}/metadata.json" ]]; then
    {
      echo "Secondary smoke unavailable for ${dataset}."
      echo "current_config=${current_config}"
      echo "b2_config=${b2_config}"
      echo "input=${input}"
      echo "cache_metadata=${cache_root}/metadata.json"
    } > "${dataset_root}/SECONDARY_UNAVAILABLE.txt"
    continue
  fi
  export PAMAE_SEMANTIC_CACHE_DIR="${cache_root}"
  "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${current_config}" \
    --input "${input}" \
    --output-dir "${dataset_root}/entity_chunk_reference_current_renderer_production" \
    --renderer-mode current_renderer \
    --runtime-mode production \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512
  "${PYTHON_BIN}" scripts/run_b2_runtime_profile_variant.py \
    --config "${b2_config}" \
    --input "${input}" \
    --output-dir "${dataset_root}/entity_chunk_reference_tree_shell1_semantic_query_order_production" \
    --renderer-mode tree_shell1_semantic_query_order \
    --runtime-mode production \
    --limit "${MAX_QUERIES}" \
    --max-context-tokens 512
done
