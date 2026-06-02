# Full Pipeline Bottleneck Report

- Branch: `diagnose-full-pipeline-bottleneck-common-prompt`
- Commit: `9048ec5`
- Fixed prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `FULL_BOTTLENECK_DIAGNOSED`

## Goal And Non-Goals

This diagnostic keeps retrieval, B2, prompt, generator, evaluator, context budget, and dataset sample order fixed. It adds only trace consumers and oracle-only variants.

## B2 Feature Flag Verification

`tree_shell1_semantic_query_order` remains opt-in with graph-constrained `T_q union S1` candidate pool and query-angular lexicographic ordering.

## hotpotqa

### Protocol Equivalence Audit

| dataset | prompt_hash_match | generator_match | evaluator_match | dataset_split_match | query_count_match | query_id_order_match | aggregate_baseline_comparison_only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | true | true | true | true | true | true | true |

### Current vs B2 Metrics

| variant | Recall@5 | EM | F1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | SF-P | SF-R | SF-F1 | retrieval_ms | generation_ms | total_ms | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 480.6920 | 545.6920 | 0.1495 | 0.1713 | 0.6280 | 0.2685 | 1090.3479 | 0.2917 | 1090.6396 | 0.6120 | 0.6280 | 0.2685 |
| tree_shell1_semantic_query_order | 0.7770 | 0.0020 | 0.0743 | 480.4460 | 545.4460 | 0.1547 | 0.2157 | 0.7770 | 0.3366 | 1343.9083 | 0.3778 | 1344.2861 | 0.7300 | 0.7770 | 0.3366 |

### Oracle Staircase

| variant | oracle_type | oracle_available_rate | oracle_context_tokens | F1 | oracle_gap_to_B2 | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gold_support_oracle | gold_support_oracle | 1.0000 | 54.3300 | 0.1057 | 0.0314 | 0.8340 | 1.0000 | 1.0000 |
| answer_containing_oracle | answer_containing_oracle | 0.9380 | 19.0340 | 0.2688 | 0.1944 | 0.9380 | 0.0160 | 0.0227 |
| answer_copy_oracle | answer_copy_oracle | 1.0000 | 5.5140 | 0.6551 | 0.5808 | 1.0000 | 0.0000 | 0.0000 |
| b2_candidate_pool_answer_oracle | b2_candidate_pool_answer_oracle | 0.8320 | 17.6420 | 0.2259 | 0.1516 | 0.8320 | 0.0150 | 0.0240 |
| b2_candidate_pool_gold_oracle | b2_candidate_pool_gold_oracle | 0.9860 | 122.4600 | 0.0910 | 0.0167 | 0.7820 | 0.8590 | 0.9141 |
| b2_rendered_answer_oracle | b2_rendered_answer_oracle | 0.7300 | 78.0660 | 0.1190 | 0.0446 | 0.7300 | 0.4130 | 0.6474 |

### Stage-Wise Survival

| answer_initial_candidate_rate | answer_projected_or_active_rate | answer_phase1_medoid_rate | answer_phase2_refined_medoid_rate | answer_selected_basin_rate | answer_support_tree_rate | answer_shell1_rate | answer_B2_candidate_pool_rate | answer_B2_rendered_rate | answer_final_context_rate | answer_rendered_but_qa_failed_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.9360 | 0.9360 | 0.3840 | 0.3780 | 0.8540 | 0.5260 | 0.5240 | 0.8320 | 0.7300 | 0.7300 | 0.3720 |

### Conditional Loss

| loss_initial_to_projected | loss_projected_to_phase1 | loss_phase1_to_phase2 | loss_phase2_to_support_tree | loss_candidate_pool_to_rendered | loss_rendered_to_QA |
| --- | --- | --- | --- | --- | --- |
| 0.0000 | 0.5897 | 0.0156 | 0.0000 | 0.1226 | 0.5096 |

### B2 Candidate Pool Analysis

| answer_support_tree_rate | answer_shell1_rate | answer_B2_candidate_pool_rate | answer_B2_rendered_rate | answer_rendered_but_qa_failed_rate | mean_answer_render_rank |
| --- | --- | --- | --- | --- | --- |
| 0.5260 | 0.5240 | 0.8320 | 0.7300 | 0.3720 | 4.5264 |

### Bottleneck Interpretation

Initial/projected answer coverage is high, so this is not primarily an initial retrieval miss. Phase 1 medoid coverage is much lower (0.3840), but selected basins plus support-tree/shell completion recover many carriers into the B2 pool (0.8320). B2 renders 0.7300 of answer carriers, while 0.3720 of queries still have rendered-answer QA failure. The B2-rendered answer oracle improves over B2 (0.1190 vs 0.0743) but remains below the answer-containing oracle (0.2688), indicating that the immediate remaining gap is context serialization/context use rather than a new retrieval method.


### Oracle Gap Closure

| method | Gap_ans | Closure_ans | Gap_gold | Gap_copy | B2_minus_current |
| --- | --- | --- | --- | --- | --- |
| current_renderer | 0.1969 | 0.0000 | 0.0338 | 0.5832 | 0.0025 |
| tree_shell1_semantic_query_order | 0.1944 | 0.0125 | 0.0314 | 0.5808 | 0.0025 |

### Aggregate Baseline Comparison

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.6760 | 0.1790 | 0.2172 | 749.4660 | 0.2898 | 36.0486 | 72.3306 | 108.3791 |
| Dense RAG | 0.9440 | 0.2570 | 0.3136 | 657.5840 | 0.4769 | 34.3056 | 70.9209 | 105.2264 |
| RAPTOR | 0.4096 | 0.1230 | 0.1502 | 3268.3800 | 0.0460 | 72.3800 | 174.8600 | 247.2400 |
| HippoRAG2 | 0.9510 | 0.2590 | 0.3126 | 668.1370 | 0.4679 | 902.0300 | 71.5042 | 973.5343 |
| LightRAG | 0.9217 | 0.2610 | 0.3229 | 640.9500 | 0.5038 | 293.9200 | 78.7500 | 372.6700 |
| ACE-RAG | 0.9210 | 0.3090 | 0.3791 | 458.1940 | 0.8274 | 447.1669 | 92.0000 | 539.1000 |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 480.6920 | 0.1495 | 1090.3479 | 0.2917 | 1090.6396 |
| B2 | 0.7770 | 0.0020 | 0.0743 | 480.4460 | 0.1547 | 1343.9083 | 0.3778 | 1344.2861 |
| answer_containing_oracle | 0.0160 | 0.0180 | 0.2688 | 19.0340 | 14.1202 | 0.0000 | 0.0227 | 0.0227 |

### Dataset Bottleneck Classification

Primary bottleneck: `CONTEXT_FORMAT_GAP`.

## 2wikimultihopqa

### Protocol Equivalence Audit

| dataset | prompt_hash_match | generator_match | evaluator_match | dataset_split_match | query_count_match | query_id_order_match | aggregate_baseline_comparison_only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wikimultihopqa | true | true | true | true | true | true | true |

### Current vs B2 Metrics

| variant | Recall@5 | EM | F1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | SF-P | SF-R | SF-F1 | retrieval_ms | generation_ms | total_ms | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 350.0860 | 415.0860 | 0.2255 | 0.1761 | 0.5905 | 0.2668 | 1460.9565 | 0.2217 | 1461.1782 | 0.4700 | 0.5905 | 0.2668 |
| tree_shell1_semantic_query_order | 0.6385 | 0.0020 | 0.0811 | 372.0160 | 437.0160 | 0.2180 | 0.1923 | 0.6385 | 0.2906 | 1351.9855 | 0.3110 | 1352.2965 | 0.5060 | 0.6385 | 0.2906 |

### Oracle Staircase

| variant | oracle_type | oracle_available_rate | oracle_context_tokens | F1 | oracle_gap_to_B2 | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gold_support_oracle | gold_support_oracle | 1.0000 | 69.7700 | 0.0886 | 0.0075 | 0.6300 | 1.0000 | 1.0000 |
| answer_containing_oracle | answer_containing_oracle | 0.8280 | 15.6440 | 0.2289 | 0.1478 | 0.8280 | 0.0040 | 0.0068 |
| answer_copy_oracle | answer_copy_oracle | 1.0000 | 5.4280 | 0.6548 | 0.5737 | 1.0000 | 0.0000 | 0.0000 |
| b2_candidate_pool_answer_oracle | b2_candidate_pool_answer_oracle | 0.6700 | 13.5440 | 0.1810 | 0.0999 | 0.6700 | 0.0030 | 0.0064 |
| b2_candidate_pool_gold_oracle | b2_candidate_pool_gold_oracle | 0.9780 | 160.8340 | 0.0852 | 0.0041 | 0.5820 | 0.7255 | 0.8273 |
| b2_rendered_answer_oracle | b2_rendered_answer_oracle | 0.5060 | 41.3140 | 0.1197 | 0.0387 | 0.5060 | 0.1890 | 0.5087 |

### Stage-Wise Survival

| answer_initial_candidate_rate | answer_projected_or_active_rate | answer_phase1_medoid_rate | answer_phase2_refined_medoid_rate | answer_selected_basin_rate | answer_support_tree_rate | answer_shell1_rate | answer_B2_candidate_pool_rate | answer_B2_rendered_rate | answer_final_context_rate | answer_rendered_but_qa_failed_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8240 | 0.8240 | 0.2380 | 0.2300 | 0.7140 | 0.4080 | 0.3260 | 0.6700 | 0.5060 | 0.5060 | 0.2820 |

### Conditional Loss

| loss_initial_to_projected | loss_projected_to_phase1 | loss_phase1_to_phase2 | loss_phase2_to_support_tree | loss_candidate_pool_to_rendered | loss_rendered_to_QA |
| --- | --- | --- | --- | --- | --- |
| 0.0000 | 0.7112 | 0.0420 | 0.0000 | 0.2448 | 0.5573 |

### B2 Candidate Pool Analysis

| answer_support_tree_rate | answer_shell1_rate | answer_B2_candidate_pool_rate | answer_B2_rendered_rate | answer_rendered_but_qa_failed_rate | mean_answer_render_rank |
| --- | --- | --- | --- | --- | --- |
| 0.4080 | 0.3260 | 0.6700 | 0.5060 | 0.2820 | 7.1731 |

### Bottleneck Interpretation

Initial/projected answer coverage is high, so this is not primarily an initial retrieval miss. Phase 1 medoid coverage is much lower (0.2380), but selected basins plus support-tree/shell completion recover many carriers into the B2 pool (0.6700). B2 renders 0.5060 of answer carriers, while 0.2820 of queries still have rendered-answer QA failure. The B2-rendered answer oracle improves over B2 (0.1197 vs 0.0811) but remains below the answer-containing oracle (0.2289), indicating that the immediate remaining gap is context serialization/context use rather than a new retrieval method.


### Oracle Gap Closure

| method | Gap_ans | Closure_ans | Gap_gold | Gap_copy | B2_minus_current |
| --- | --- | --- | --- | --- | --- |
| current_renderer | 0.1499 | 0.0000 | 0.0096 | 0.5758 | 0.0021 |
| tree_shell1_semantic_query_order | 0.1478 | 0.0142 | 0.0075 | 0.5737 | 0.0021 |

### Aggregate Baseline Comparison

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.5308 | 0.0360 | 0.0421 | 1111.1500 | 0.0379 | 22.9128 | 86.6700 | 109.5828 |
| Dense RAG | 0.7652 | 0.0740 | 0.0806 | 793.8530 | 0.1016 | 31.4980 | 75.7440 | 107.2420 |
| RAPTOR | 0.5615 | 0.0650 | 0.0752 | 3097.5600 | 0.0243 | 70.8400 | 167.2000 | 238.0400 |
| HippoRAG2 | 0.8975 | 0.0800 | 0.0890 | 845.2790 | 0.1053 | 705.7783 | 76.1379 | 781.9162 |
| LightRAG | 0.8025 | 0.0830 | 0.0953 | 783.9900 | 0.1215 | 298.9900 | 74.3500 | 373.3300 |
| ACE-RAG | 0.8560 | 0.1160 | 0.1428 | 462.1300 | 0.3090 | 254.7859 | 87.1000 | 341.9000 |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 350.0860 | 0.2255 | 1460.9565 | 0.2217 | 1461.1782 |
| B2 | 0.6385 | 0.0020 | 0.0811 | 372.0160 | 0.2180 | 1351.9855 | 0.3110 | 1352.2965 |
| answer_containing_oracle | 0.0040 | 0.0080 | 0.2289 | 15.6440 | 14.6302 | 0.0000 | 0.0242 | 0.0242 |

### Dataset Bottleneck Classification

Primary bottleneck: `CONTEXT_FORMAT_GAP`.

## Realistic Next Experiment Recommendation

If the primary bottleneck is context formatting, run a title/document-boundary ablation as a feature-flagged serialization diagnostic before adopting any formatter. If rendering order remains primary, inspect non-oracle answer-carrier proxy signals before adding new ordering.

## Local-Minimum Guard

| question | answer |
| --- | --- |
| Did we change retrieval? | no |
| Did we change B2? | no |
| Did we change prompt? | no |
| Did we add a new renderer? | no, only oracle diagnostics |
| Did we use answer/gold outside oracle diagnostics? | no |
| Did we distinguish initial retrieval failure from Phase1/2 loss? | yes |
| Did we distinguish candidate-pool gap from rendering gap? | yes |
| Did we distinguish rendering/order gap from context-format/generator gap? | yes |
| Did we compare baselines only under appropriate aggregate-reference caveats? | yes |
