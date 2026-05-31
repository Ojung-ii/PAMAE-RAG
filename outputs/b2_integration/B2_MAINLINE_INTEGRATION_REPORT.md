# B2 Mainline Integration Report

- Branch: `integrate-b2-semantic-carrier`
- Commit: `4c889c8`
- Fixed common_qa prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Feature flag: `renderer_mode: tree_shell1_semantic_query_order` with `semantic_candidate_pool: support_tree_plus_shell1` and `semantic_ordering: query_angular_lexicographic`.
- Default behavior safety: existing configs remain non-B2 unless the feature flag is explicit.

## Previous Validation Summary

- Previous runtime validation confirmed B2 as `ADOPTION_CANDIDATE_CONFIRMED`.
- This branch checks config-level selection and prior-production context equivalence without changing the PAMAE core.

## 2wikimultihopqa

- Gate pass: `True` blockers `none`
- B2/current retrieval time ratio: `0.9312`
- Current renderer previous-production context match: `1.0000`
- B2 previous-production rendered/context match: `1.0000` / `1.0000`
- Embedding cache: `nvidia/NV-Embed-v2` dim `4096` normalized `True`

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | candidate_pool_size | time_semantic_ordering_ms | query_embedding_cache_hit_rate | time_embedding_lookup_ms | score_mixing_detected | oracle_leakage_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 1167.1334 | 0.1935 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 0 |
| tree_shell1_semantic_query_order | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 1086.8508 | 0.1981 | 4.5400 | 75.3220 | 3.4180 | 79.8620 | 0.7271 | 1.0000 | 9.5102 | False | 0 |

### Gate Checklist

| check | pass |
| --- | --- |
| qa_f1 | True |
| answer_in_context | True |
| rendered_recall | True |
| context_f1 | True |
| tokens | True |
| time | True |
| prompt | True |
| oracle_leakage | True |
| score_mixing | True |
| b2_previous_equivalence | True |

## hotpotqa

- Gate pass: `True` blockers `none`
- B2/current retrieval time ratio: `1.0369`
- Current renderer previous-production context match: `1.0000`
- B2 previous-production rendered/context match: `1.0000` / `1.0000`
- Embedding cache: `nvidia/NV-Embed-v2` dim `4096` normalized `True`

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | candidate_pool_size | time_semantic_ordering_ms | query_embedding_cache_hit_rate | time_embedding_lookup_ms | score_mixing_detected | oracle_leakage_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 917.6991 | 0.2441 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 0 |
| tree_shell1_semantic_query_order | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 951.5971 | 0.2510 | 4.5240 | 78.2340 | 2.7840 | 82.7580 | 0.7016 | 1.0000 | 10.2711 | False | 0 |

### Gate Checklist

| check | pass |
| --- | --- |
| qa_f1 | True |
| answer_in_context | True |
| rendered_recall | True |
| context_f1 | True |
| tokens | True |
| time | True |
| prompt | True |
| oracle_leakage | True |
| score_mixing | True |
| b2_previous_equivalence | True |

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

Final decision: **READY_FOR_MAINLINE_FLAG**

Recommended next step: keep `current_renderer` as the default and expose B2 as an explicit mainline flag.
