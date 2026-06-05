#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES="500"
OUT_ROOT="outputs/b2_unified_failure_axis"
SOURCE_ROOT="outputs/b2_oracle_gap_common_prompt"
TITLE_PRIOR_ROOT="outputs/b2_context_format_gap"
GROUNDING_PRIOR_ROOT="outputs/b2_graph_grounded_surface"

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
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$DATASET" ]]; then
  echo "--dataset is required" >&2
  exit 2
fi

SRC_DIR="${SOURCE_ROOT}/${DATASET}"
OUT_DIR="${OUT_ROOT}/${DATASET}"
mkdir -p "$OUT_DIR"

REQUIRED=(
  "${SRC_DIR}/inputs/examples_${MAX_QUERIES}.jsonl"
  "${SRC_DIR}/entity_chunk_reference_current_renderer/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order_diagnostic_trace/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order_diagnostic_trace/retrieval_trace.jsonl"
  "${SRC_DIR}/entity_chunk_reference_answer_containing_oracle/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_answer_copy_oracle/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_b2_candidate_pool_answer_oracle/qa.jsonl"
  "${SRC_DIR}/entity_chunk_reference_b2_rendered_answer_oracle/qa.jsonl"
)

for path in "${REQUIRED[@]}"; do
  if [[ ! -f "$path" ]]; then
    cat > "${OUT_DIR}/availability.json" <<JSON
{
  "dataset": "${DATASET}",
  "available": false,
  "reason": "missing required artifact: ${path}",
  "max_queries": ${MAX_QUERIES}
}
JSON
    echo "Missing required artifact: $path" >&2
    exit 2
  fi
done

TITLE_QA="${TITLE_PRIOR_ROOT}/${DATASET}/entity_chunk_reference_b2_title_grouped/qa.jsonl"
GROUNDING_ATTR="${GROUNDING_PRIOR_ROOT}/${DATASET}/grounding_entity_attribution.jsonl"

cat > "${OUT_DIR}/source_paths.json" <<JSON
{
  "dataset": "${DATASET}",
  "max_queries": ${MAX_QUERIES},
  "base_dir": "$(pwd)",
  "examples": "${SRC_DIR}/inputs/examples_${MAX_QUERIES}.jsonl",
  "current_qa": "${SRC_DIR}/entity_chunk_reference_current_renderer/qa.jsonl",
  "b2_qa": "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order/qa.jsonl",
  "b2_diagnostic_qa": "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order_diagnostic_trace/qa.jsonl",
  "b2_diagnostic_trace": "${SRC_DIR}/entity_chunk_reference_tree_shell1_semantic_query_order_diagnostic_trace/retrieval_trace.jsonl",
  "answer_containing_oracle_qa": "${SRC_DIR}/entity_chunk_reference_answer_containing_oracle/qa.jsonl",
  "answer_copy_oracle_qa": "${SRC_DIR}/entity_chunk_reference_answer_copy_oracle/qa.jsonl",
  "b2_candidate_pool_answer_oracle_qa": "${SRC_DIR}/entity_chunk_reference_b2_candidate_pool_answer_oracle/qa.jsonl",
  "b2_rendered_answer_oracle_qa": "${SRC_DIR}/entity_chunk_reference_b2_rendered_answer_oracle/qa.jsonl",
  "title_grouped_qa": "${TITLE_QA}",
  "graph_grounding_attribution": "${GROUNDING_ATTR}"
}
JSON

cat > "${OUT_DIR}/availability.json" <<JSON
{
  "dataset": "${DATASET}",
  "available": true,
  "max_queries": ${MAX_QUERIES},
  "title_prior_available": $(if [[ -f "$TITLE_QA" ]]; then echo true; else echo false; fi),
  "graph_grounding_prior_available": $(if [[ -f "$GROUNDING_ATTR" ]]; then echo true; else echo false; fi)
}
JSON

echo "Wrote ${OUT_DIR}/source_paths.json"
