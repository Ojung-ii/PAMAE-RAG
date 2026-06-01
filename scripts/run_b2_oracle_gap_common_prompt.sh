#!/usr/bin/env bash
set -euo pipefail

DATASET=""
MAX_QUERIES=1000
OUT_ROOT="outputs/b2_oracle_gap_common_prompt"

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

OUT_DIR="${OUT_ROOT}/${DATASET}"
mkdir -p "${OUT_DIR}"

B2_CONFIG="configs/content_graph/${DATASET}_content_graph_b2_semantic_carrier.yaml"
if [[ "${DATASET}" == "2wikimultihopqa" ]]; then
  B2_CONFIG="configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml"
fi
CURRENT_CONFIG="configs/content_graph/${DATASET}_content_graph_refine_cell.yaml"

if [[ ! -f "${B2_CONFIG}" ]]; then
  cat > "${OUT_DIR}/availability.json" <<JSON
{
  "dataset": "${DATASET}",
  "max_queries_requested": ${MAX_QUERIES},
  "status": "unavailable",
  "reason": "B2 feature-flag config is not present on the checked mainline branch",
  "b2_config": "${B2_CONFIG}",
  "current_config": "${CURRENT_CONFIG}"
}
JSON
  cat > "${OUT_DIR}/RUN_UNAVAILABLE.md" <<MD
# B2 Oracle Gap Common Prompt Run Unavailable

- Dataset: \`${DATASET}\`
- Requested max queries: \`${MAX_QUERIES}\`
- Status: \`unavailable\`
- Reason: B2 feature-flag config is not present on the checked mainline branch.
- Missing config: \`${B2_CONFIG}\`

No retrieval method was changed or reconstructed by this diagnostic runner.
MD
  echo "B2 oracle-gap run unavailable for ${DATASET}; wrote ${OUT_DIR}/RUN_UNAVAILABLE.md"
  exit 0
fi

cat > "${OUT_DIR}/availability.json" <<JSON
{
  "dataset": "${DATASET}",
  "max_queries_requested": ${MAX_QUERIES},
  "status": "requires_b2_runtime",
  "reason": "B2 config is present; run integration/oracle variants with the validated B2 runtime before comparison",
  "b2_config": "${B2_CONFIG}",
  "current_config": "${CURRENT_CONFIG}"
}
JSON
echo "B2 config is present for ${DATASET}; oracle variant execution is not implemented in this mainline scaffold."
