#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=500
OUT_ROOT="outputs/b2_context_use_failures"
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
TITLE_PRIOR_ROOT="outputs/b2_context_format_gap"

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
    --source-root)
      SOURCE_ROOT="$2"
      shift 2
      ;;
    --title-prior-root)
      TITLE_PRIOR_ROOT="$2"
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
  hotpotqa|2wikimultihopqa|musique|popqa)
    ;;
  *)
    echo "Unsupported dataset: ${DATASET}" >&2
    exit 2
    ;;
esac

DATASET_ROOT="${OUT_ROOT}/${DATASET}"
mkdir -p "${DATASET_ROOT}/examples"

INPUT="${SOURCE_ROOT}/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
if [[ ! -f "${INPUT}" ]]; then
  INPUT="outputs/b2_robustness/${DATASET}/inputs/examples_${MAX_QUERIES}.jsonl"
fi
if [[ ! -f "${INPUT}" ]]; then
  echo "Missing input examples for ${DATASET} (${MAX_QUERIES}); pass a source root with inputs." >&2
  exit 2
fi

cat > "${DATASET_ROOT}/source_paths.json" <<EOF
{
  "dataset": "${DATASET}",
  "max_queries": ${MAX_QUERIES},
  "input": "${INPUT}",
  "current_qa": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_current_renderer/qa.jsonl",
  "current_retrieval": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_current_renderer/retrieval_trace.jsonl",
  "b2_qa": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_tree_shell1_semantic_query_order/qa.jsonl",
  "b2_retrieval": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_tree_shell1_semantic_query_order/retrieval_trace.jsonl",
  "answer_containing_oracle_qa": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_answer_containing_oracle/qa.jsonl",
  "answer_copy_oracle_qa": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_answer_copy_oracle/qa.jsonl",
  "b2_rendered_answer_oracle_qa": "${SOURCE_ROOT}/${DATASET}/entity_chunk_reference_b2_rendered_answer_oracle/qa.jsonl",
  "title_grouped_prior_qa": "${TITLE_PRIOR_ROOT}/${DATASET}/entity_chunk_reference_b2_title_grouped/qa.jsonl"
}
EOF

echo "Wrote ${DATASET_ROOT}/source_paths.json"
