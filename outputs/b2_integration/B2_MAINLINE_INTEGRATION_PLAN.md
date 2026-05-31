# B2 Mainline Integration Plan

## 1. Config Flag Names

Use B2 explicitly with:

```yaml
renderer_mode: tree_shell1_semantic_query_order
semantic_candidate_pool: support_tree_plus_shell1
semantic_ordering: query_angular_lexicographic
semantic_embedding_model: nvidia/NV-Embed-v2
semantic_embedding_dim: 4096
semantic_distance: angular
semantic_runtime_mode: production
```

Keep the current renderer with:

```yaml
renderer_mode: current_renderer
```

## 2. Files Changed

- `src/pamae_rag/config.py`
- `src/pamae_rag/pipeline.py`
- `src/pamae_rag/semantic/b2_feature_flag.py`
- `configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml`
- `configs/content_graph/hotpotqa_content_graph_b2_semantic_carrier.yaml`
- `scripts/run_b2_integration_2wiki_smoke.sh`
- `scripts/run_b2_integration_hotpot_smoke.sh`
- `scripts/run_b2_integration_secondary_smoke.sh`
- `scripts/compare_b2_integration_runs.py`
- `tests/test_b2_feature_flag_integration.py`

## 3. How To Run Current Renderer

```bash
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 50 --variants current_renderer
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 50 --variants current_renderer
```

## 4. How To Run B2 Renderer

```bash
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 50 --variants tree_shell1_semantic_query_order
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 50 --variants tree_shell1_semantic_query_order
```

## 5. Rollback Plan

Remove the B2-specific config selection and continue using `renderer_mode: current_renderer`.
The default mainline behavior remains unchanged, so rollback is config-only unless the B2 files themselves need to be removed.

## 6. Reproduction Commands

```bash
python -m compileall src tests scripts
PYTHONPATH=src /home/ojungii/miniconda3/envs/pamae-rag/bin/python -m pytest -q
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 500
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 500
python scripts/compare_b2_integration_runs.py \
  --root outputs/b2_integration \
  --datasets 2wikimultihopqa hotpotqa musique popqa \
  --out outputs/b2_integration/B2_MAINLINE_INTEGRATION_REPORT.md
```

## 7. Expected Metrics From Validation

2Wiki 500:

- Current F1 `0.0790`; B2 F1 `0.0811`
- Current answer-in-context `0.4700`; B2 `0.5060`
- Current rendered recall `0.5905`; B2 `0.6385`
- Retrieval ratio `0.9312x`

Hotpot 500:

- Current F1 `0.0719`; B2 F1 `0.0743`
- Current answer-in-context `0.6120`; B2 `0.7300`
- Current rendered recall `0.6280`; B2 `0.7770`
- Retrieval ratio `1.0369x`

## 8. Known Risks

- Secondary MuSiQue and PopQA smokes were unavailable because matching B2 configs, input samples, and NV-Embed-v2 cache metadata were absent.
- B2 depends on valid NV-Embed-v2 query/chunk embeddings and must reject legacy 128D caches.
- B2 should remain a feature flag until secondary datasets are available and pass.

## 9. Default Recommendation

Keep the global default as `current_renderer`.
Expose B2 as a mainline feature flag for controlled runs and downstream reproduction.
