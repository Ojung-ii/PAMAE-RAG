#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=1000
OUT_ROOT="outputs/b2_oracle_gap_common_prompt"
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

dataset_root="${OUT_ROOT}/${DATASET}"
mkdir -p "${dataset_root}/inputs"

current_config="configs/content_graph/${DATASET}_content_graph_refine_cell.yaml"
b2_config="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
raw_qa="data/processed/${DATASET}.json"
raw_corpus="data/processed/${DATASET}_corpus.json"
cache_root="outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/${DATASET}"
export PAMAE_SEMANTIC_CACHE_DIR="${cache_root}"

if [[ ! -f "${current_config}" || ! -f "${b2_config}" || ! -f "${raw_qa}" || ! -f "${raw_corpus}" ]]; then
  cat > "${dataset_root}/UNAVAILABLE.txt" <<EOF
Dataset ${DATASET} is unavailable for B2 oracle-gap common-prompt diagnostics.
Reason: missing current config, B2 config, processed QA, or processed corpus.
current_config=${current_config}
b2_config=${b2_config}
raw_qa=${raw_qa}
raw_corpus=${raw_corpus}
EOF
  exit 0
fi

if [[ ! -f "${cache_root}/metadata.json" ]]; then
  cat > "${dataset_root}/UNAVAILABLE.txt" <<EOF
Dataset ${DATASET} is unavailable for B2 oracle-gap common-prompt diagnostics.
Reason: missing NV-Embed-v2 semantic cache metadata.
cache_metadata=${cache_root}/metadata.json
EOF
  exit 0
fi

effective_queries="${MAX_QUERIES}"
if (( MAX_QUERIES > 500 )); then
  effective_queries=500
  cat > "${dataset_root}/FALLBACK_REASON.txt" <<EOF
Requested ${MAX_QUERIES} queries, but this diagnostic runner uses 500-query fallback to avoid overnight cache regeneration and keep 2Wiki/Hotpot sample sizes comparable.
EOF
fi

input="${dataset_root}/inputs/examples_${effective_queries}.jsonl"
"${PYTHON_BIN}" scripts/prepare_dataset.py \
  --dataset "${DATASET}" \
  --qa "${raw_qa}" \
  --corpus "${raw_corpus}" \
  --output "${input}" \
  --limit "${effective_queries}"

"${PYTHON_BIN}" scripts/run_b2_oracle_gap_variant.py \
  --dataset "${DATASET}" \
  --input "${input}" \
  --current-config "${current_config}" \
  --b2-config "${b2_config}" \
  --out-root "${dataset_root}" \
  --limit "${effective_queries}"

