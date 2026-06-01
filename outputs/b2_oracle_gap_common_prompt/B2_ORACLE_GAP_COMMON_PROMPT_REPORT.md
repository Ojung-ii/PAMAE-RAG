# B2 Oracle Gap Common Prompt Report

- Branch: `diagnose-b2-oracle-gap-common-prompt-v2`
- Commit: `32cabe3`
- Goal: calibrate feature-flagged B2 against the aggregate Common Prompt Native reference table and decompose oracle gaps.
- Non-goals: no retrieval, renderer, prompt, generator, evaluator, graph, or B2 method changes.
- Fixed `common_qa` prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`

## Common Prompt Native Reference

- Source: user-provided aggregate reference table.
- Comparison type: aggregate reference, not strict paired comparison.
- Full table is stored at `outputs/baseline_references/common_prompt_native_reference.csv`.

## hotpotqa

Fallback note:

```text
Requested 1000 queries, but this diagnostic runner uses 500-query fallback to avoid overnight cache regeneration and keep 2Wiki/Hotpot sample sizes comparable.
```

### Protocol Equivalence Audit

```json
{
  "aggregate_baseline_comparison_only": true,
  "context_token_counting_match": true,
  "dataset": "hotpotqa",
  "dataset_split_match": false,
  "evaluator_match": true,
  "generation_time_definition_match": true,
  "generator_match": true,
  "prompt_hash_match": true,
  "query_count_match": false,
  "query_id_order_match": false,
  "reason": "baseline table is aggregate-only",
  "retrieval_time_definition_match": true,
  "strict_paired_baseline_comparison_possible": false,
  "supporting_fact_metric_match": true
}
```

### Current vs B2

| variant | Recall@5 | em | qa_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | SF-P | SF-R | SF-F1 | retrieval_ms | generation_ms | total_ms | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 480.6920 | 561.9160 | 0.1495 | 0.1713 | 0.6280 | 0.2685 | 1263.6798 | 0.2959 | 1263.9757 | 0.6120 | 0.6280 | 0.2685 |
| tree_shell1_semantic_query_order | 0.7770 | 0.0020 | 0.0743 | 480.4460 | 561.6700 | 0.1547 | 0.2157 | 0.7770 | 0.3366 | 1286.9569 | 0.4117 | 1287.3687 | 0.7300 | 0.7770 | 0.3366 |

### Oracle Staircase

| variant | oracle_available_rate | oracle_context_tokens | oracle_f1 | oracle_gap_to_B2 |
| --- | --- | --- | --- | --- |
| gold_support_oracle | 1.0000 | 52.2320 | 0.1052 | 0.0308 |
| answer_containing_oracle | 0.9380 | 19.0340 | 0.2688 | 0.1944 |
| answer_copy_oracle | 1.0000 | 5.5140 | 0.6551 | 0.5808 |
| b2_candidate_pool_answer_oracle | 0.8320 | 175.7120 | 0.1311 | 0.0568 |
| b2_candidate_pool_gold_oracle | 0.9860 | 122.4600 | 0.0899 | 0.0156 |
| b2_rendered_answer_oracle | 0.7300 | 78.0660 | 0.1192 | 0.0448 |

### B2 Candidate Pool Oracle Analysis

- answer_in_Tq_rate: `0.5260`
- answer_in_S1_rate: `0.5240`
- answer_in_Tq_union_S1_rate: `0.8320`
- answer_rendered_by_B2_rate: `0.7300`
- answer_in_candidate_but_not_rendered_rate: `0.1020`
- answer_rendered_but_qa_fail_rate: `0.0000`
- b2_diagnostic_context_id_match_rate: `1.0000`
- b2_diagnostic_context_hash_match_rate: `1.0000`

### Oracle Gap Metrics

```json
{
  "Closure_ans_B2_over_current": 0.012456216284498538,
  "Gap_ans_B2": 0.19444254835746325,
  "Gap_copy_B2": 0.5807931343329427,
  "Gap_gold_B2": 0.030830465141483396
}
```

### Aggregate Baseline Reference Comparison

This is aggregate-only because exact Common Prompt Native query IDs/order were not provided.

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense RAG | 0.9440 | 0.2570 | 0.3136 | 657.5840 | 0.4769 | 34.3056 | 105.2264 |
| HippoRAG2 | 0.9510 | 0.2590 | 0.3126 | 668.1370 | 0.4679 | 902.0300 | 973.5343 |
| LightRAG | 0.9217 | 0.2610 | 0.3229 | 640.9500 | 0.5038 | 293.9200 | 372.6700 |
| ACE-RAG | 0.9210 | 0.3090 | 0.3791 | 458.1940 | 0.8274 | 447.1669 | 539.1000 |

```json
{
  "ace_context_tokens": 458.194,
  "ace_f1_per_1k_ctx": 0.8274,
  "ace_rag_f1": 0.3791,
  "ace_retrieval_ms": 447.1669,
  "b2_context_tokens": 480.446,
  "b2_f1": 0.0743211366901527,
  "b2_f1_per_1k_ctx": 0.1546919668186491,
  "b2_retrieval_ms": 1286.9569219999994,
  "best_baseline_f1": 0.3791,
  "best_baseline_method": "ACE-RAG",
  "comparison_type": "aggregate_reference",
  "dataset": "hotpotqa",
  "delta_b2_minus_ace": -0.30477886330984727,
  "delta_b2_minus_best_baseline": -0.30477886330984727
}
```

### Bottleneck Classification: `RENDERING_ORDER_GAP`

## 2wikimultihopqa

Fallback note:

```text
Requested 1000 queries, but this diagnostic runner uses 500-query fallback to avoid overnight cache regeneration and keep 2Wiki/Hotpot sample sizes comparable.
```

### Protocol Equivalence Audit

```json
{
  "aggregate_baseline_comparison_only": true,
  "context_token_counting_match": true,
  "dataset": "2wikimultihopqa",
  "dataset_split_match": false,
  "evaluator_match": true,
  "generation_time_definition_match": true,
  "generator_match": true,
  "prompt_hash_match": true,
  "query_count_match": false,
  "query_id_order_match": false,
  "reason": "baseline table is aggregate-only",
  "retrieval_time_definition_match": true,
  "strict_paired_baseline_comparison_possible": false,
  "supporting_fact_metric_match": true
}
```

### Current vs B2

| variant | Recall@5 | em | qa_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | SF-P | SF-R | SF-F1 | retrieval_ms | generation_ms | total_ms | answer_in_context | rendered_recall | context_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 350.0860 | 427.0060 | 0.2255 | 0.1761 | 0.5905 | 0.2668 | 1382.9897 | 0.2210 | 1383.2107 | 0.4700 | 0.5905 | 0.2668 |
| tree_shell1_semantic_query_order | 0.6385 | 0.0020 | 0.0811 | 372.0160 | 448.9360 | 0.2180 | 0.1923 | 0.6385 | 0.2906 | 1408.2507 | 0.3184 | 1408.5691 | 0.5060 | 0.6385 | 0.2906 |

### Oracle Staircase

| variant | oracle_available_rate | oracle_context_tokens | oracle_f1 | oracle_gap_to_B2 |
| --- | --- | --- | --- | --- |
| gold_support_oracle | 1.0000 | 44.1740 | 0.0878 | 0.0067 |
| answer_containing_oracle | 0.8280 | 15.6440 | 0.2289 | 0.1478 |
| answer_copy_oracle | 1.0000 | 5.4280 | 0.6548 | 0.5737 |
| b2_candidate_pool_answer_oracle | 0.6700 | 176.2520 | 0.1318 | 0.0508 |
| b2_candidate_pool_gold_oracle | 0.9780 | 160.8340 | 0.0847 | 0.0036 |
| b2_rendered_answer_oracle | 0.5060 | 41.3140 | 0.1197 | 0.0387 |

### B2 Candidate Pool Oracle Analysis

- answer_in_Tq_rate: `0.4080`
- answer_in_S1_rate: `0.3260`
- answer_in_Tq_union_S1_rate: `0.6700`
- answer_rendered_by_B2_rate: `0.5060`
- answer_in_candidate_but_not_rendered_rate: `0.1640`
- answer_rendered_but_qa_fail_rate: `0.0000`
- b2_diagnostic_context_id_match_rate: `1.0000`
- b2_diagnostic_context_hash_match_rate: `1.0000`

### Oracle Gap Metrics

```json
{
  "Closure_ans_B2_over_current": 0.014225816798308403,
  "Gap_ans_B2": 0.1477893269776022,
  "Gap_copy_B2": 0.5737141404185139,
  "Gap_gold_B2": 0.006735324026232087
}
```

### Aggregate Baseline Reference Comparison

This is aggregate-only because exact Common Prompt Native query IDs/order were not provided.

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense RAG | 0.7652 | 0.0740 | 0.0806 | 793.8530 | 0.1016 | 31.4980 | 107.2420 |
| HippoRAG2 | 0.8975 | 0.0800 | 0.0890 | 845.2790 | 0.1053 | 705.7783 | 781.9162 |
| LightRAG | 0.8025 | 0.0830 | 0.0953 | 783.9900 | 0.1215 | 298.9900 | 373.3300 |
| ACE-RAG | 0.8560 | 0.1160 | 0.1428 | 462.1300 | 0.3090 | 254.7859 | 341.9000 |

```json
{
  "ace_context_tokens": 462.13,
  "ace_f1_per_1k_ctx": 0.309,
  "ace_rag_f1": 0.1428,
  "ace_retrieval_ms": 254.7859,
  "b2_context_tokens": 372.016,
  "b2_f1": 0.0810849937806212,
  "b2_f1_per_1k_ctx": 0.2179610387204346,
  "b2_retrieval_ms": 1408.2507139999998,
  "best_baseline_f1": 0.1428,
  "best_baseline_method": "ACE-RAG",
  "comparison_type": "aggregate_reference",
  "dataset": "2wikimultihopqa",
  "delta_b2_minus_ace": -0.06171500621937881,
  "delta_b2_minus_best_baseline": -0.06171500621937881
}
```

### Bottleneck Classification: `RENDERING_ORDER_GAP`

## musique

```text
Dataset musique is unavailable for B2 oracle-gap common-prompt diagnostics.
Reason: missing current config, B2 config, processed QA, or processed corpus.
current_config=configs/content_graph/musique_content_graph_refine_cell.yaml
b2_config=configs/content_graph/musique_content_graph_b2_semantic_carrier.yaml
raw_qa=data/processed/musique.json
raw_corpus=data/processed/musique_corpus.json
```

## popqa

```text
Dataset popqa is unavailable for B2 oracle-gap common-prompt diagnostics.
Reason: missing current config, B2 config, processed QA, or processed corpus.
current_config=configs/content_graph/popqa_content_graph_refine_cell.yaml
b2_config=configs/content_graph/popqa_content_graph_b2_semantic_carrier.yaml
raw_qa=data/processed/popqa.json
raw_corpus=data/processed/popqa_corpus.json
```

## Dataset-Wise Bottlenecks

```json
{
  "2wikimultihopqa": "RENDERING_ORDER_GAP",
  "hotpotqa": "RENDERING_ORDER_GAP"
}
```

## Recommended Next Experiment

Use the identified primary bottleneck per dataset to decide whether the next diagnostic should target B2 candidate coverage, B2 ordering/budget, or context formatting/generator behavior. Do not use oracle variants as adoption candidates.

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2? No.
- Did we change prompt? No.
- Did we use answer/gold outside oracle diagnostics? No.
- Did we compare only under verified protocol? Yes, with aggregate-only caveat for baseline references.
- Did we distinguish candidate gap from rendering gap? Yes, via B2 candidate pool oracle fields.
- Did we avoid claiming baseline superiority without paired protocol equivalence? Yes.

Final decision: `ORACLE_GAP_DECOMPOSED`
