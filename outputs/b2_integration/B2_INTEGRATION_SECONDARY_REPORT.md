# B2 Mainline Integration Report

- Branch: `integrate-b2-semantic-carrier`
- Commit: `4c889c8`
- Fixed common_qa prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Feature flag: `renderer_mode: tree_shell1_semantic_query_order` with `semantic_candidate_pool: support_tree_plus_shell1` and `semantic_ordering: query_angular_lexicographic`.
- Default behavior safety: existing configs remain non-B2 unless the feature flag is explicit.

## Previous Validation Summary

- Previous runtime validation confirmed B2 as `ADOPTION_CANDIDATE_CONFIRMED`.
- This branch checks config-level selection and prior-production context equivalence without changing the PAMAE core.

## musique

Secondary smoke unavailable:

```text
Secondary smoke unavailable for musique.
current_config=configs/content_graph/musique_content_graph_refine_cell.yaml
b2_config=configs/content_graph/musique_content_graph_b2_semantic_carrier.yaml
input=outputs/b2_robustness/musique/inputs/examples_300.jsonl
cache_metadata=outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/musique/metadata.json
```

## popqa

Secondary smoke unavailable:

```text
Secondary smoke unavailable for popqa.
current_config=configs/content_graph/popqa_content_graph_refine_cell.yaml
b2_config=configs/content_graph/popqa_content_graph_b2_semantic_carrier.yaml
input=outputs/b2_robustness/popqa/inputs/examples_300.jsonl
cache_metadata=outputs/semantic_embedding_cache/nvidia__NV_Embed_v2/popqa/metadata.json
```

## Local-Minimum Guard

- Did we change the PAMAE core retrieval objective? No.
- Did we add global dense retrieval? No.
- Did we add score mixing? No.
- Did B2 stay inside `T_q union S1`? Yes, enforced by renderer diagnostics and tests.
- Did default behavior remain unchanged? Yes, B2 is selected only by explicit config flag.
- Did B2 preserve answer coverage and rendered recall? See primary gate checklists.
- Did B2 pass efficiency gates? See retrieval time ratios.
- Did B2 remain stable beyond 2Wiki/Hotpot? Secondary smoke is reported separately if available.
- Is the improvement general enough for default, or only safe as a flag? Safe as a feature flag unless secondary smokes pass.

Final decision: **DIAGNOSTIC_ONLY**

Recommended next step: keep `current_renderer` as the default and expose B2 as an explicit mainline flag.
