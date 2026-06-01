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
- B2/current retrieval time ratio: `1.0819`
- Current renderer previous-production context match: `1.0000`
- B2 previous-production rendered/context match: `1.0000` / `1.0000`
- Embedding cache: `nvidia/NV-Embed-v2` dim `4096` normalized `True`

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | candidate_pool_size | time_semantic_ordering_ms | query_embedding_cache_hit_rate | time_embedding_lookup_ms | score_mixing_detected | oracle_leakage_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0000 | 0.0610 | 0.3800 | 0.5650 | 0.2632 | 354.3400 | 1038.7656 | 0.1890 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 0 |
| tree_shell1_semantic_query_order | 0.0000 | 0.0610 | 0.4800 | 0.6450 | 0.2993 | 375.9400 | 1123.8168 | 0.2327 | 4.5400 | 76.9200 | 3.4600 | 81.4600 | 0.6837 | 1.0000 | 10.7703 | False | 0 |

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
- B2/current retrieval time ratio: `1.1194`
- Current renderer previous-production context match: `1.0000`
- B2 previous-production rendered/context match: `1.0000` / `1.0000`
- Embedding cache: `nvidia/NV-Embed-v2` dim `4096` normalized `True`

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | candidate_pool_size | time_semantic_ordering_ms | query_embedding_cache_hit_rate | time_embedding_lookup_ms | score_mixing_detected | oracle_leakage_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0000 | 0.0805 | 0.6000 | 0.6800 | 0.2917 | 484.7600 | 948.1503 | 0.2533 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | False | 0 |
| tree_shell1_semantic_query_order | 0.0000 | 0.0878 | 0.7800 | 0.8100 | 0.3509 | 482.6000 | 1061.3415 | 0.2506 | 4.3600 | 75.5800 | 2.9600 | 79.9400 | 0.8162 | 1.0000 | 10.0288 | False | 0 |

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
