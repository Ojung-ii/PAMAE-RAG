# B2 Mainline Merge Readiness Report

## Summary

- Branch: `prepare-b2-mainline-merge`
- Base commit for this report: `8906f02`
- Previous integration decision: `READY_FOR_MAINLINE_FLAG`
- Final recommendation: `MERGE_AS_FEATURE_FLAG`

B2 is ready to merge as an opt-in renderer flag. The project default remains `current_renderer`; B2 is selectable only through explicit semantic carrier config fields.

## Default Behavior Check

- Default renderer remains `current_renderer`.
- Existing current-renderer configs still load.
- `current_renderer` does not require `PAMAE_SEMANTIC_CACHE_DIR`.
- B2-specific semantic cache validation is not triggered for `current_renderer`.
- Unit coverage: `tests/test_b2_feature_flag_integration.py`.

## B2 Feature Flag Config

```yaml
renderer_mode: tree_shell1_semantic_query_order
semantic_candidate_pool: support_tree_plus_shell1
semantic_ordering: query_angular_lexicographic
semantic_embedding_model: nvidia/NV-Embed-v2
semantic_embedding_dim: 4096
semantic_distance: angular
semantic_runtime_mode: production
qa_prompt: common_qa
```

B2 keeps the PAMAE-style graph-metric retrieval core unchanged. It renders from the graph-defined candidate pool `T_q union S1`, where `T_q` is the support-tree closure of query anchors and refined medoids, and `S1` is the graph shell at distance 1 from `T_q`. Semantic angular distance is used only as a lexicographic ordering key inside that graph-constrained pool.

## Prompt And Embedding Validation

- Fixed prompt: `common_qa`
- Prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Embedding model: `nvidia/NV-Embed-v2`
- Embedding dimension: `4096`
- Normalization: L2 normalized
- Legacy 128D embeddings: rejected by validation
- Missing semantic cache for B2: fails loudly
- Missing semantic cache for `current_renderer`: not required

## Repository Hygiene Audit

- Local `outputs/` size after cleanup: `1.5G`
- Tracked `outputs/` size after cleanup: `5.0M`
- Large generated input directories removed from the working tree:
  - `outputs/b2_robustness/2wikimultihopqa/inputs`
  - `outputs/b2_robustness/hotpotqa/inputs`
- Semantic embedding caches removed from git tracking and ignored:
  - `outputs/semantic_embedding_cache/`
- Large generated JSONL traces are ignored:
  - `outputs/**/*.jsonl`
  - `outputs/**/inputs/`
- Large-file audit now reports only the pre-existing processed dataset examples and the git packfile:
  - `data/processed/*/examples_100.jsonl`
  - `.git/objects/pack/...`

No semantic caches, model weights, Hugging Face cache artifacts, or multi-GB generated input JSONL files are staged for this merge-prep branch.

## Documentation And Examples

- Added usage guide: `docs/B2_SEMANTIC_CARRIER_FLAG.md`
- Added current renderer example: `configs/examples/current_renderer_common_qa.yaml`
- Added B2 example: `configs/examples/b2_semantic_carrier_common_qa.yaml`
- The docs explicitly state that B2 is opt-in and not the new default.

## Verification

Commands run:

```bash
python -m compileall src tests scripts
PYTHONPATH=src /home/ojungii/miniconda3/envs/pamae-rag/bin/python -m pytest -q
```

Result:

```text
164 passed
```

Focused merge-safety coverage includes:

- default renderer safety
- B2 config validation
- legacy 128D embedding rejection
- missing semantic cache error for B2
- current_renderer independence from semantic cache
- B2 graph constraint to `T_q union S1`
- B2 lexicographic ordering
- `common_qa` prompt hash
- no score mixing
- no oracle leakage in non-oracle renderers

## Smoke Verification

Commands run:

```bash
PYTHON_BIN=/home/ojungii/miniconda3/envs/pamae-rag/bin/python \
  bash scripts/run_b2_integration_2wiki_smoke.sh \
  --max-queries 50 \
  --input data/processed/2wikimultihopqa/examples_100.jsonl \
  --out-root outputs/b2_merge_readiness/2wikimultihopqa

PYTHON_BIN=/home/ojungii/miniconda3/envs/pamae-rag/bin/python \
  bash scripts/run_b2_integration_hotpot_smoke.sh \
  --max-queries 50 \
  --input data/processed/hotpotqa/examples_100.jsonl \
  --out-root outputs/b2_merge_readiness/hotpotqa

/home/ojungii/miniconda3/envs/pamae-rag/bin/python \
  scripts/compare_b2_integration_runs.py \
  --root outputs/b2_merge_readiness \
  --datasets 2wikimultihopqa hotpotqa \
  --out outputs/b2_merge_readiness/B2_MERGE_READINESS_SMOKE.md
```

The final smoke summary is `outputs/b2_merge_readiness/B2_MERGE_READINESS_SMOKE.md`.

### 2Wiki 50

| variant | QA F1 | answer_in_context | rendered_recall | context_f1 | avg_tokens | retrieval_ms |
| --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0610 | 0.4000 | 0.5700 | 0.2683 | 351.04 | 837.06 |
| tree_shell1_semantic_query_order | 0.0610 | 0.4600 | 0.6350 | 0.2979 | 371.94 | 866.86 |

B2/current time ratio: `1.0356`. Prompt hash matched, score mixing was false, oracle leakage count was 0, and embedding missing rate was 0.

### Hotpot 50

| variant | QA F1 | answer_in_context | rendered_recall | context_f1 | avg_tokens | retrieval_ms |
| --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0827 | 0.6000 | 0.7000 | 0.3005 | 483.96 | 678.90 |
| tree_shell1_semantic_query_order | 0.0893 | 0.7200 | 0.7900 | 0.3392 | 484.82 | 811.28 |

B2/current time ratio: `1.1950`. Prompt hash matched, score mixing was false, oracle leakage count was 0, and embedding missing rate was 0.

## Prior Exact Equivalence Evidence

The previous integration validation used the original generated validation inputs and confirmed exact prior-production equivalence:

- Report: `outputs/b2_integration/B2_MAINLINE_INTEGRATION_REPORT.md`
- 2Wiki B2 rendered/context match: `1.0000 / 1.0000`
- Hotpot B2 rendered/context match: `1.0000 / 1.0000`
- Final decision there: `READY_FOR_MAINLINE_FLAG`

This merge-prep branch intentionally removed the large generated input artifacts from git tracking. The new compact smoke verifies operability and gates; the exact prior-production equivalence evidence remains the previous integration report.

## Reproduction Commands

Current renderer smoke:

```bash
PYTHON_BIN=/home/ojungii/miniconda3/envs/pamae-rag/bin/python \
  bash scripts/run_b2_integration_2wiki_smoke.sh \
  --max-queries 50 \
  --variants current_renderer \
  --input data/processed/2wikimultihopqa/examples_100.jsonl
```

B2 smoke:

```bash
PYTHON_BIN=/home/ojungii/miniconda3/envs/pamae-rag/bin/python \
  bash scripts/run_b2_integration_2wiki_smoke.sh \
  --max-queries 50 \
  --variants tree_shell1_semantic_query_order \
  --input data/processed/2wikimultihopqa/examples_100.jsonl
```

Full integration comparison, when validation inputs and local NV-Embed-v2 caches are available:

```bash
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 500
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 500
/home/ojungii/miniconda3/envs/pamae-rag/bin/python scripts/compare_b2_integration_runs.py \
  --root outputs/b2_integration \
  --datasets 2wikimultihopqa hotpotqa \
  --out outputs/b2_integration/B2_INTEGRATION_PRIMARY_REPORT.md
```

## Rollback Plan

1. Set `renderer_mode: current_renderer`.
2. Remove or ignore B2 semantic config fields.
3. Leave semantic caches untouched; they are not required by `current_renderer`.
4. Re-run a current-renderer smoke.

Rollback does not require deleting embeddings, changing the graph index, or changing the retrieval core.

## Risks And Non-Goals

- B2 is not the default.
- B2 requires valid local NV-Embed-v2 cache metadata and query/chunk compatibility.
- Secondary dataset validation remains unavailable unless MuSiQue/PopQA configs, inputs, and caches are supplied.
- This branch does not add new renderers, thresholds, shell radii, rerankers, or retrieval objectives.

## Quality Gate Checklist

| check | status |
| --- | --- |
| default remains current_renderer | pass |
| all tests pass | pass |
| B2 remains opt-in | pass |
| no large cache/model/input artifacts committed | pass |
| docs and config examples present | pass |
| reproduction commands documented | pass |
| compact smoke runs current_renderer and B2 | pass |
| B2 prompt hash matches expected hash | pass |
| B2 score mixing detected | false |
| B2 oracle leakage count | 0 |

## Local-Minimum Guard

- Did we add any new method behavior? No.
- Did we change the PAMAE core retrieval objective? No.
- Did we change the global default renderer? No.
- Did B2 remain graph-constrained to `T_q union S1`? Yes.
- Did we avoid score mixing? Yes.
- Did we avoid committing caches/model artifacts? Yes.
- Did `current_renderer` remain independent of semantic cache? Yes.
- Is B2 safe as a feature flag but not yet as default? Yes.

Final recommendation: `MERGE_AS_FEATURE_FLAG`.
