# B2 Rendering Order Gap Report

- Branch: `diagnose-b2-rendering-order-gap`
- Commit: `64fbe87`
- Fixed prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `DIAGNOSTIC_ONLY`

## Previous Oracle-Gap Conclusion

The prior common-prompt oracle-gap run classified both Hotpot and 2Wiki as `RENDERING_ORDER_GAP`: the fixed B2 pool `T_q ∪ S1` often contains answer carriers, but B2 can place them after the context budget.

## Goal And Non-Goals

This diagnostic compares B2 with two order-only alternatives over the identical graph-defined pool. It does not change retrieval, support-tree construction, prompt, generator, evaluator, context budget, embeddings, or dataset order.

## Fixed Candidate Pool

- `T_q = SPClosure(A_q ∪ Theta_refined)`
- `S1 = {u in U_q : d_G(u,T_q)=1}`
- All non-oracle variants render only from `T_q ∪ S1`.

## Variants

- `current_renderer`: default mainline renderer.
- `tree_shell1_semantic_query_order` (B2): strict tree before shell-1, query-angular lexical order inside role.
- `tree_local_shell_interleave` (C1): each support-tree chunk followed by its assigned shell-1 chunks ordered by query angular distance.
- `tree_local_shell_round_robin` (C2): tree chunks first, then shell-1 chunks round-robin across support-tree buckets.
- `b2_candidate_pool_answer_oracle` (O1): oracle-only upper bound inside the fixed B2 pool.

## Test And Invariant Status

- Candidate-pool identity, no-expansion, no-score-mixing, oracle exclusion, prompt hash, and determinism tests were added.
- Verification command: `python -m compileall src tests scripts && pytest -q`.

## hotpotqa

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 561.9160 | 0.1495 | 1146.6043 | 0.2970 | 1146.9012 |
| tree_shell1_semantic_query_order | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 561.6700 | 0.1547 | 1288.1798 | 0.2941 | 1288.4739 |
| tree_local_shell_interleave | 0.2970 | 0.0020 | 0.0576 | 0.4000 | 0.2970 | 0.1344 | 499.2620 | 580.4860 | 0.1153 | 1268.7646 | 0.3032 | 1269.0679 |
| tree_local_shell_round_robin | 0.7080 | 0.0020 | 0.0733 | 0.6720 | 0.7080 | 0.3072 | 482.4500 | 563.6740 | 0.1519 | 1222.2935 | 0.2995 | 1222.5931 |

### Candidate Pool And Answer Rank

| variant | candidate_pool_size | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | answer_in_Tq_rate | answer_in_S1_rate | answer_in_Tq_union_S1_rate | answer_rendered_rate | answer_in_candidate_but_not_rendered_rate | answer_cut_by_budget_rate | mean_answer_render_rank | median_answer_render_rank | candidate_pool_ids_match_b2_rate | shell_budget_monopoly_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree_shell1_semantic_query_order | 82.7580 | 4.5240 | 78.2340 | 2.7860 | 0.5260 | 0.5240 | 0.8320 | 0.7300 | 0.1020 | 0.1020 | 3.1096 | 2.0000 | 1.0000 | 0.0000 |
| tree_local_shell_interleave | 82.7580 | 4.5240 | 78.2340 | 5.5920 | 0.5260 | 0.5240 | 0.8320 | 0.4000 | 0.4320 | 0.4320 | 2.2050 | 2.0000 | 1.0000 | 0.9736 |
| tree_local_shell_round_robin | 82.7580 | 4.5240 | 78.2340 | 2.7820 | 0.5260 | 0.5240 | 0.8320 | 0.6720 | 0.1600 | 0.1600 | 3.2917 | 3.0000 | 1.0000 | 0.5266 |

### Shell Bucket Analysis

| variant | shell_assignment_coverage | mean_shell_bucket_size | max_shell_bucket_size | round_robin_passes_used | shell_budget_monopoly_rate |
| --- | --- | --- | --- | --- | --- |
| tree_local_shell_interleave | 1.0000 | 17.4708 | 30.8980 | 0.0000 | 0.9736 |
| tree_local_shell_round_robin | 1.0000 | 17.4708 | 30.8980 | 30.8980 | 0.5266 |

### Oracle Gap Closure

- `b2_candidate_pool_answer_oracle_F1`: `0.1309`
- `oracle_available_rate`: `0.8320`
- `oracle_gap_to_B2`: `0.0566`

| variant | pass | strong | blockers | closure_B2 |
| --- | --- | --- | --- | --- |
| tree_local_shell_interleave | False | False | F1, answer_in_context, rendered_recall, context_f1 | -0.2963 |
| tree_local_shell_round_robin | False | False | F1, answer_in_context, rendered_recall, context_f1 | -0.0184 |

## 2wikimultihopqa

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 427.0060 | 0.2255 | 1419.7988 | 0.2178 | 1420.0166 |
| tree_shell1_semantic_query_order | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 448.9360 | 0.2180 | 1274.7851 | 0.2342 | 1275.0193 |
| tree_local_shell_interleave | 0.3210 | 0.0000 | 0.0650 | 0.2840 | 0.3210 | 0.1316 | 427.3460 | 504.2660 | 0.1521 | 1251.7814 | 0.2640 | 1252.0455 |
| tree_local_shell_round_robin | 0.6255 | 0.0020 | 0.0799 | 0.4920 | 0.6255 | 0.2845 | 381.6480 | 458.5680 | 0.2094 | 1411.7070 | 0.2410 | 1411.9480 |

### Candidate Pool And Answer Rank

| variant | candidate_pool_size | support_tree_chunk_count | shell1_chunk_count | rendered_shell1_chunk_count | answer_in_Tq_rate | answer_in_S1_rate | answer_in_Tq_union_S1_rate | answer_rendered_rate | answer_in_candidate_but_not_rendered_rate | answer_cut_by_budget_rate | mean_answer_render_rank | median_answer_render_rank | candidate_pool_ids_match_b2_rate | shell_budget_monopoly_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree_shell1_semantic_query_order | 79.8620 | 4.5400 | 75.3220 | 3.4200 | 0.4080 | 0.3260 | 0.6700 | 0.5060 | 0.1640 | 0.1640 | 3.3360 | 4.0000 | 1.0000 | 0.0000 |
| tree_local_shell_interleave | 79.8620 | 4.5400 | 75.3220 | 6.4700 | 0.4080 | 0.3260 | 0.6700 | 0.2840 | 0.3860 | 0.3860 | 4.1972 | 2.0000 | 1.0000 | 0.9826 |
| tree_local_shell_round_robin | 79.8620 | 4.5400 | 75.3220 | 3.4260 | 0.4080 | 0.3260 | 0.6700 | 0.4920 | 0.1780 | 0.1780 | 3.6016 | 4.0000 | 1.0000 | 0.4205 |

### Shell Bucket Analysis

| variant | shell_assignment_coverage | mean_shell_bucket_size | max_shell_bucket_size | round_robin_passes_used | shell_budget_monopoly_rate |
| --- | --- | --- | --- | --- | --- |
| tree_local_shell_interleave | 1.0000 | 16.7714 | 31.0540 | 0.0000 | 0.9826 |
| tree_local_shell_round_robin | 1.0000 | 16.7714 | 31.0540 | 31.0540 | 0.4205 |

### Oracle Gap Closure

- `b2_candidate_pool_answer_oracle_F1`: `0.1326`
- `oracle_available_rate`: `0.6700`
- `oracle_gap_to_B2`: `0.0515`

| variant | pass | strong | blockers | closure_B2 |
| --- | --- | --- | --- | --- |
| tree_local_shell_interleave | False | False | F1, answer_in_context, rendered_recall, context_f1, tokens | -0.3127 |
| tree_local_shell_round_robin | False | False | F1, answer_in_context, rendered_recall, context_f1 | -0.0227 |

## Decision Gate Checklist

- A replacement candidate must match B2 candidate IDs exactly, avoid score mixing and oracle leakage, preserve or improve F1, answer-in-context, rendered recall, and context F1 on both Hotpot and 2Wiki, and stay within token/time gates.
- Decision: `DIAGNOSTIC_ONLY`.

## Local-Minimum Guard

| question | answer |
| --- | --- |
| Did we change retrieval? | no |
| Did we change the B2 candidate pool? | no |
| Did we add S2 or any new candidate source? | no |
| Did we use score mixing? | no |
| Did we use answer/gold outside oracle diagnostics? | no |
| Did we improve both answer coverage and QA? | see dataset gates |
| Did we avoid overfitting to one dataset? | required by final decision gate |
| Did local shell interleaving actually reduce the oracle gap? | see closure table |

## Recommended Next Experiment

If C1/C2 do not pass both primary datasets, keep B2 unchanged and move to context formatting or a principled non-tuned tree-budget allocation diagnostic rather than expanding candidates.
