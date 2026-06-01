# B2 Semantic Carrier Feature Flag

## 1. What B2 Does

B2 exposes the confirmed `tree_shell1_semantic_query_order` renderer as an opt-in renderer.
It keeps the PAMAE-style graph-metric retrieval core unchanged, then renders from the graph-defined support tree plus shell-1 candidate pool.

For each query:

```text
T_q = SPClosure(A_q union Theta_refined)
S1 = {u in U_q : d_G(u, T_q) = 1}
P_q = T_q union S1
```

B2 orders renderable chunks lexicographically:

```text
1. graph role: medoid > strict tree > shell1
2. graph distance to T_q
3. angular distance d_ang(q, u), smaller first
4. chunk id
```

## 2. What B2 Does Not Change

B2 does not change:

- the entity-chunk graph
- PAMAE-style graph-metric medoid selection
- local refinement
- support-tree construction
- the QA prompt
- the generator
- the evaluator
- the context budget
- dataset sample order

It does not perform global dense retrieval, BM25 reranking, LLM reranking, semantic kNN edge construction, answer-aware retrieval, gold-aware retrieval, or scalar score mixing.

Forbidden score pattern:

```text
score = a * graph + b * ppr + c * dense + d * bm25
```

## 3. Why B2 Is PAMAE-Compatible

B2 keeps the PAMAE-style graph-metric retrieval core unchanged.
It constructs the graph-defined support-tree plus shell-1 candidate pool `T_q union S1`.
Semantic angular distance is used only as a lexicographic ordering key inside this graph-constrained pool.
It does not perform global dense retrieval and does not mix graph/dense scores.

The semantic signal is therefore a rendering-order adequacy signal, not a replacement for graph distance or medoid selection.

## 4. Config Flags

Use B2 explicitly:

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

Keep current behavior:

```yaml
renderer_mode: current_renderer
qa_prompt: common_qa
```

The expected `common_qa` prompt hash is:

```text
31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d
```

## 5. Required Embedding Cache Metadata

B2 requires a compatible local semantic cache:

```text
model_id: nvidia/NV-Embed-v2
embedding_dim: 4096
normalized: true
query/chunk shared space: true
legacy_128d_used: false
```

Query and chunk embeddings must share model id, dimension, normalization, and text formatting metadata.
Legacy 128D embeddings are rejected for B2.

The current renderer must not require semantic embeddings.

## 6. How To Run Current Renderer

```bash
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 50 --variants current_renderer
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 50 --variants current_renderer
```

## 7. How To Run B2

```bash
bash scripts/run_b2_integration_2wiki_smoke.sh --max-queries 50 --variants tree_shell1_semantic_query_order
bash scripts/run_b2_integration_hotpot_smoke.sh --max-queries 50 --variants tree_shell1_semantic_query_order
```

Compare both variants:

```bash
python scripts/compare_b2_integration_runs.py \
  --root outputs/b2_integration \
  --datasets 2wikimultihopqa hotpotqa \
  --out outputs/b2_integration/B2_INTEGRATION_PRIMARY_REPORT.md
```

## 8. Expected Validation Metrics

Primary 500-query integration validation:

| dataset | current F1 | B2 F1 | current answer-in-context | B2 answer-in-context | current recall | B2 recall | time ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 0.0790 | 0.0811 | 0.4700 | 0.5060 | 0.5905 | 0.6385 | 0.9312x |
| Hotpot | 0.0719 | 0.0743 | 0.6120 | 0.7300 | 0.6280 | 0.7770 | 1.0369x |

These numbers justify B2 as a feature flag, not as the default.

## 9. Rollback Plan

1. Set `renderer_mode: current_renderer`.
2. Disable or remove the B2-specific semantic config fields.
3. B2 validation errors do not affect `current_renderer`.
4. Re-run a current-renderer smoke.

Rollback does not require deleting embeddings or changing the graph index.

## 10. Known Risks

- B2 requires valid local NV-Embed-v2 cache metadata.
- Secondary MuSiQue and PopQA smokes were unavailable in the integration branch because matching inputs/config/cache metadata were absent.
- B2 should remain opt-in until secondary datasets are available and pass.
- The global default should remain `current_renderer`.
