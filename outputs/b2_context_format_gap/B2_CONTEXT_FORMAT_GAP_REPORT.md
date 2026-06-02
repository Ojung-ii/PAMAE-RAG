# B2 Context Format Gap Report

- Branch: `diagnose-b2-context-format-gap`
- Commit: `7c64f85`
- Fixed prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `CONTEXT_FORMAT_GAP_REDUCED`

## Previous Conclusions

B2 is merged as an opt-in feature flag. Oracle-gap diagnostics identified a remaining fixed-pool rendering/order gap, while local shell interleaving and round-robin ordering did not beat B2.

## Goal And Non-Goals

This run keeps B2 selected chunk IDs and order fixed and changes only deterministic context serialization under `common_qa`. It does not change retrieval, B2 candidate coverage, B2 ordering, prompt, generator, evaluator, or context budget.

## Fixed B2 Chunk-Set Invariant

For F1-F5, `same_chunk_ids_as_b2` and `same_chunk_order_as_b2` must be true for every query. Any violation is a stop condition.

## Formatting Variants

- F1 `b2_flat_original`: exact B2 context text, sanity check.
- F2 `b2_title_grouped`: consecutive chunks grouped by title header.
- F3 `b2_path_grouped`: generic graph-role labels only.
- F4 `b2_compact_evidence_blocks`: `Document:` and `Evidence:` blocks.
- F5 `b2_numbered_evidence_blocks`: numbered evidence blocks.

## Test And Invariant Status

- Same-chunk, no retrieval call, prompt hash, no leakage, token accounting, and determinism tests were added.
- Verification command: `python -m compileall src tests scripts && pytest -q`.

## hotpotqa

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 561.9160 | 0.1495 | 1118.1641 | 0.2938 | 1118.4579 |
| tree_shell1_semantic_query_order | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 561.6700 | 0.1547 | 1139.8561 | 0.2987 | 1140.1548 |
| b2_flat_original | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 561.6700 | 0.1547 | 1139.8561 | 0.3019 | 1140.1580 |
| b2_title_grouped | 0.7770 | 0.0020 | 0.0776 | 0.7400 | 0.7770 | 0.3366 | 508.9600 | 590.1840 | 0.1525 | 1139.8561 | 0.3183 | 1140.1744 |
| b2_path_grouped | 0.7770 | 0.0060 | 0.0796 | 0.7400 | 0.7770 | 0.3366 | 506.5040 | 587.7280 | 0.1572 | 1139.8561 | 0.4398 | 1140.2959 |
| b2_compact_evidence_blocks | 0.7770 | 0.0020 | 0.0755 | 0.7400 | 0.7770 | 0.3366 | 516.2000 | 597.4240 | 0.1462 | 1139.8561 | 0.3263 | 1140.1824 |
| b2_numbered_evidence_blocks | 0.7770 | 0.0020 | 0.0729 | 0.7400 | 0.7770 | 0.3366 | 516.2000 | 597.4240 | 0.1413 | 1139.8561 | 0.4540 | 1140.3101 |

### Same-Chunk Format Diagnostics

| variant | same_chunk_ids_rate | same_chunk_order_rate | context_hash_unique_count | avg_context_token_delta_vs_B2 | avg_prompt_token_delta_vs_B2 | qa_f1_delta_vs_B2 | answer_in_context_delta_vs_B2 | rendered_recall_delta_vs_B2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2_flat_original | 1.0000 | 1.0000 | 500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| b2_title_grouped | 1.0000 | 1.0000 | 500 | 28.5140 | 28.5140 | 0.0033 | 0.0100 | 0.0000 |
| b2_path_grouped | 1.0000 | 1.0000 | 500 | 26.0580 | 26.0580 | 0.0053 | 0.0100 | 0.0000 |
| b2_compact_evidence_blocks | 1.0000 | 1.0000 | 500 | 35.7540 | 35.7540 | 0.0011 | 0.0100 | 0.0000 |
| b2_numbered_evidence_blocks | 1.0000 | 1.0000 | 500 | 35.7540 | 35.7540 | -0.0014 | 0.0100 | 0.0000 |

### Format Gate Results

| variant | pass | strong | blockers |
| --- | --- | --- | --- |
| b2_title_grouped | true | false | none |
| b2_path_grouped | false | false | generation_ms |
| b2_compact_evidence_blocks | true | false | none |
| b2_numbered_evidence_blocks | false | false | F1, generation_ms |

### Oracle Gap Comparison

- comparison: `same-query-reference`
- answer_containing_oracle_F1: `0.2688`
- b2_candidate_pool_answer_oracle_F1: `0.1311`
- gap_to_answer_containing_oracle: `0.1944`
- gap_to_b2_candidate_pool_answer_oracle: `0.0568`

### Aggregate Baseline Comparison

| dataset | comparison_type | best_format_variant | best_format_f1 | b2_f1 | ace_rag_f1 | best_baseline_method | best_baseline_f1 | delta_best_format_minus_b2 | delta_best_format_minus_ace | delta_best_format_minus_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | aggregate_reference | b2_path_grouped | 0.0796 | 0.0743 | 0.3791 | ACE-RAG | 0.3791 | 0.0053 | -0.2995 | -0.2995 |

## 2wikimultihopqa

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 427.0060 | 0.2255 | 1330.4025 | 0.3040 | 1330.7065 |
| tree_shell1_semantic_query_order | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 448.9360 | 0.2180 | 1280.9397 | 0.2302 | 1281.1699 |
| b2_flat_original | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 448.9360 | 0.2180 | 1280.9397 | 0.2314 | 1281.1711 |
| b2_title_grouped | 0.6385 | 0.0020 | 0.1049 | 0.5080 | 0.6385 | 0.2906 | 404.3320 | 481.2520 | 0.2595 | 1280.9397 | 0.2622 | 1281.2019 |
| b2_path_grouped | 0.6385 | 0.0360 | 0.1139 | 0.5080 | 0.6385 | 0.2906 | 401.2680 | 478.1880 | 0.2838 | 1280.9397 | 0.2646 | 1281.2043 |
| b2_compact_evidence_blocks | 0.6385 | 0.0000 | 0.1040 | 0.5080 | 0.6385 | 0.2906 | 412.1760 | 489.0960 | 0.2523 | 1280.9397 | 0.2679 | 1281.2076 |
| b2_numbered_evidence_blocks | 0.6385 | 0.0000 | 0.0692 | 0.5080 | 0.6385 | 0.2906 | 412.1760 | 489.0960 | 0.1678 | 1280.9397 | 0.2646 | 1281.2043 |

### Same-Chunk Format Diagnostics

| variant | same_chunk_ids_rate | same_chunk_order_rate | context_hash_unique_count | avg_context_token_delta_vs_B2 | avg_prompt_token_delta_vs_B2 | qa_f1_delta_vs_B2 | answer_in_context_delta_vs_B2 | rendered_recall_delta_vs_B2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2_flat_original | 1.0000 | 1.0000 | 500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| b2_title_grouped | 1.0000 | 1.0000 | 500 | 32.3160 | 32.3160 | 0.0239 | 0.0020 | 0.0000 |
| b2_path_grouped | 1.0000 | 1.0000 | 500 | 29.2520 | 29.2520 | 0.0328 | 0.0020 | 0.0000 |
| b2_compact_evidence_blocks | 1.0000 | 1.0000 | 500 | 40.1600 | 40.1600 | 0.0229 | 0.0020 | 0.0000 |
| b2_numbered_evidence_blocks | 1.0000 | 1.0000 | 500 | 40.1600 | 40.1600 | -0.0119 | 0.0020 | 0.0000 |

### Format Gate Results

| variant | pass | strong | blockers |
| --- | --- | --- | --- |
| b2_title_grouped | true | false | none |
| b2_path_grouped | true | false | none |
| b2_compact_evidence_blocks | false | false | context_tokens |
| b2_numbered_evidence_blocks | false | false | F1, context_tokens |

### Oracle Gap Comparison

- comparison: `same-query-reference`
- answer_containing_oracle_F1: `0.2289`
- b2_candidate_pool_answer_oracle_F1: `0.1318`
- gap_to_answer_containing_oracle: `0.1478`
- gap_to_b2_candidate_pool_answer_oracle: `0.0508`

### Aggregate Baseline Comparison

| dataset | comparison_type | best_format_variant | best_format_f1 | b2_f1 | ace_rag_f1 | best_baseline_method | best_baseline_f1 | delta_best_format_minus_b2 | delta_best_format_minus_ace | delta_best_format_minus_best_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wikimultihopqa | aggregate_reference | b2_path_grouped | 0.1139 | 0.0811 | 0.1428 | ACE-RAG | 0.1428 | 0.0328 | -0.0289 | -0.0289 |

## Token And Generation-Time Analysis

Formatting variants are gate-checked against B2 for token increase and generation time. Any variant exceeding B2 by more than the configured gates is blocked.

## Failure And Regression Analysis

A format-only replacement must improve or preserve F1, answer-in-context, rendered recall, and context F1 on both Hotpot and 2Wiki while keeping the same chunk IDs/order.

Final decision: `CONTEXT_FORMAT_GAP_REDUCED`.

## Recommended Next Experiment

If no format variant passes both primary datasets, the remaining B2 gap is not explained by simple deterministic serialization. Return to candidate-pool oracle analysis or design a non-gold answer-carrier proxy.

## Local-Minimum Guard

| question | answer |
| --- | --- |
| Did we change retrieval? | no |
| Did we change B2 candidate pool? | no |
| Did we change B2 chunk IDs? | no |
| Did we change B2 chunk order? | no |
| Did we change prompt? | no |
| Did we use answer/gold labels? | no |
| Did formatting improve both coverage and QA? | see gates |
| Did we avoid claiming strict baseline superiority without paired protocol equivalence? | yes, baseline comparison is aggregate reference |
