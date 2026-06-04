# B2 Context-Use Failure Report

- Branch: `diagnose-b2-context-use-failures`
- Commit: `44088dc`
- Fixed `common_qa` prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Decision label: `RETRIEVAL_STILL_PRIMARY`

## Previous Method State Summary

- Default remains `current_renderer`.
- Validated opt-in B2 remains `tree_shell1_semantic_query_order`.
- Title, metadata/entity, graph-grounded surface variants, and oracle renderers remain diagnostic-only.

## Goal And Non-Goals

This report diagnoses why QA fails when B2 already renders answer-bearing context. It does not change retrieval, B2 candidate pool, B2 rendered chunk IDs/order, prompt, generator, evaluator, context budget, or dataset order.

## Fixed B2/Prompt Invariants

- B2 candidate pool remains `T_q union S1`.
- B2 ordering remains query-angular lexicographic inside the graph-defined pool.
- Oracle rows are used only as diagnostics.
- Existing title-grouped rows are used only as prior metadata, not as a method variant.

## Secondary Dataset Availability

MuSiQue and PopQA are not treated as method failures when matching B2/oracle/common-prompt artifacts or NV-Embed-v2 cache metadata are unavailable. This report's primary diagnosed datasets are the explicitly requested `hotpotqa` and `2wikimultihopqa` roots.

## hotpotqa

### Current Vs B2 Metrics

| variant | num_queries | em | f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 500 | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 1263.6798 | 0.2959 | 1263.9757 |
| tree_shell1_semantic_query_order | 500 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 1286.9569 | 0.4117 | 1287.3687 |

### Oracle Staircase

| variant | num_queries | em | f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| answer_containing_oracle | 500 | 0.0180 | 0.2688 | 0.9380 | 0.3370 | 0.4493 | 19.0340 | 0.0000 | 0.0225 | 0.0225 |
| answer_copy_oracle | 500 | 0.0000 | 0.6551 | 1.0000 | 0.0000 | 0.0000 | 5.5140 | 0.0000 | 0.0158 | 0.0158 |
| b2_rendered_answer_oracle | 500 | 0.0040 | 0.1192 | 0.7300 | 0.4130 | 0.4726 | 78.0660 | 0.0000 | 0.0587 | 0.0587 |

### Answer-In-Context Failure Rates

| metric | value |
| --- | ---: |
| b2_f1 | 0.0743 |
| b2_answer_in_context_rate | 0.7300 |
| answer_in_context_but_f1_zero_rate | 0.3720 |
| answer_in_context_but_insufficient_rate | 0.0000 |
| answer_in_context_wrong_entity_rate | 0.3240 |
| multiple_plausible_answers_rate | 0.9980 |
| answer_late_in_context_rate | 0.0620 |
| mean_answer_chunk_rank_when_failed | 2.5323 |
| mean_answer_token_offset_when_failed | 173.7204 |
| title_needed_prior_success_rate | 0.0060 |
| answer_containing_oracle_success_rate | 0.7940 |
| answer_copy_oracle_success_rate | 0.9960 |

### Failure Taxonomy Distribution

| category | count |
| --- | ---: |
| A_ANSWER_NOT_IN_CONTEXT | 135 |
| B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT | 162 |
| C_ANSWER_IN_CONTEXT_INSUFFICIENT_OUTPUT | 0 |
| D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY | 0 |
| E_BRIDGE_PRESENT_BUT_ANSWER_LINK_WEAK | 0 |
| F_MULTIPLE_PLAUSIBLE_ANSWERS | 0 |
| G_CONTEXT_TOO_LONG_OR_ANSWER_LATE | 22 |
| H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY | 2 |
| I_EVALUATOR_NORMALIZATION_SUSPECT | 0 |
| J_ORACLE_CONTEXT_SUCCEEDS_BUT_B2_FORMAT_FAILS | 0 |
| K_NO_CLEAR_FAILURE_MODE | 179 |

### Qualitative Examples Summary

Compact examples were written under `outputs/b2_context_use_failures/hotpotqa/examples`. Top categories: K_NO_CLEAR_FAILURE_MODE=179, B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT=162, A_ANSWER_NOT_IN_CONTEXT=135.

### Common Prompt Native Aggregate Baselines

| comparison_type | status |
| --- | --- |
| aggregate_reference | baseline CSV unavailable |

## 2wikimultihopqa

### Current Vs B2 Metrics

| variant | num_queries | em | f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 500 | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 1382.9897 | 0.2210 | 1383.2107 |
| tree_shell1_semantic_query_order | 500 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 1408.2507 | 0.3184 | 1408.5691 |

### Oracle Staircase

| variant | num_queries | em | f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| answer_containing_oracle | 500 | 0.0080 | 0.2289 | 0.8280 | 0.2585 | 0.3563 | 15.6440 | 0.0000 | 0.0168 | 0.0168 |
| answer_copy_oracle | 500 | 0.0000 | 0.6548 | 1.0000 | 0.0000 | 0.0000 | 5.4280 | 0.0000 | 0.0129 | 0.0129 |
| b2_rendered_answer_oracle | 500 | 0.0060 | 0.1197 | 0.5060 | 0.1890 | 0.2574 | 41.3140 | 0.0000 | 0.0286 | 0.0286 |

### Answer-In-Context Failure Rates

| metric | value |
| --- | ---: |
| b2_f1 | 0.0811 |
| b2_answer_in_context_rate | 0.5060 |
| answer_in_context_but_f1_zero_rate | 0.2820 |
| answer_in_context_but_insufficient_rate | 0.0000 |
| answer_in_context_wrong_entity_rate | 0.2400 |
| multiple_plausible_answers_rate | 1.0000 |
| answer_late_in_context_rate | 0.0380 |
| mean_answer_chunk_rank_when_failed | 2.6879 |
| mean_answer_token_offset_when_failed | 121.6383 |
| title_needed_prior_success_rate | 0.0080 |
| answer_containing_oracle_success_rate | 0.6860 |
| answer_copy_oracle_success_rate | 0.9980 |

### Failure Taxonomy Distribution

| category | count |
| --- | ---: |
| A_ANSWER_NOT_IN_CONTEXT | 247 |
| B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT | 120 |
| C_ANSWER_IN_CONTEXT_INSUFFICIENT_OUTPUT | 0 |
| D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY | 0 |
| E_BRIDGE_PRESENT_BUT_ANSWER_LINK_WEAK | 0 |
| F_MULTIPLE_PLAUSIBLE_ANSWERS | 0 |
| G_CONTEXT_TOO_LONG_OR_ANSWER_LATE | 17 |
| H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY | 4 |
| I_EVALUATOR_NORMALIZATION_SUSPECT | 0 |
| J_ORACLE_CONTEXT_SUCCEEDS_BUT_B2_FORMAT_FAILS | 0 |
| K_NO_CLEAR_FAILURE_MODE | 112 |

### Qualitative Examples Summary

Compact examples were written under `outputs/b2_context_use_failures/2wikimultihopqa/examples`. Top categories: A_ANSWER_NOT_IN_CONTEXT=247, B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT=120, K_NO_CLEAR_FAILURE_MODE=112.

### Common Prompt Native Aggregate Baselines

| comparison_type | status |
| --- | --- |
| aggregate_reference | baseline CSV unavailable |

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2? No.
- Did we change prompt? No; prompt hash is checked in QA rows.
- Did we add a new renderer? No.
- Did we use answer/gold outside diagnostics? No; answer/gold are used only to classify failures and oracle gaps.
- Did we distinguish context-use failure from retrieval failure? Yes; `A_ANSWER_NOT_IN_CONTEXT` is separated from answer-present categories.
- Did we avoid adopting title_grouped or metadata variants? Yes; title prior is metadata only.
- Did we keep exported examples compact? Yes; examples contain excerpts/sentences, not full trace payloads.

## Recommended Next Experiment

Inspect the dominant failure categories with the compact examples. If wrong-entity or isolated-answer cases dominate, focus on generator/context-use behavior and subject disambiguation before changing retrieval.

Final decision: `RETRIEVAL_STILL_PRIMARY`
