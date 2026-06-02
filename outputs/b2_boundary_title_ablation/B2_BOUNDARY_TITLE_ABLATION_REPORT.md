# B2 Boundary Vs Title Format Ablation Report

- Branch: `diagnose-b2-boundary-vs-title-format`
- Commit: `564c4cb`
- Fixed prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `TITLE_SEMANTIC_DEPENDENCY`

## Previous Conclusion

The prior full-pipeline audit diagnosed `CONTEXT_FORMAT_GAP` on Hotpot and 2Wiki. This round keeps B2 retrieval, candidate pool, chunk IDs, chunk order, prompt, generator, evaluator, and context budget fixed, and changes only deterministic context serialization.

## Formatter Definitions

- `b2_flat`: existing B2 raw chunk serialization replay.
- `b2_doc_boundary_grouped`: consecutive source groups with generic `[Document n]` boundaries and no real title text.
- `b2_title_grouped`: consecutive source groups with actual `[Title] <title>` text.
- `b2_title_masked`: title-position structure with deterministic nonsemantic `[DOC_n]` masks.
- `b2_source_id_grouped`: deterministic source IDs without semantic title text.
- `b2_title_metadata_separated`: actual title in explicit metadata separated from evidence text.

## hotpotqa

### Result Table

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.6280 | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 545.6920 | 0.1495 | 931.9460 | 0.2849 | 932.2310 | 1.0000 | 1.0000 |
| tree_shell1_semantic_query_order | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 1005.7556 | 0.3931 | 1006.1487 | 1.0000 | 1.0000 |
| b2_flat | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 1005.7556 | 0.2919 | 1006.0475 | 1.0000 | 1.0000 |
| b2_doc_boundary_grouped | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 494.9260 | 559.9260 | 0.1502 | 1005.7556 | 0.3068 | 1006.0625 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.7770 | 0.0020 | 0.0776 | 0.7400 | 0.7770 | 0.3366 | 508.9600 | 573.9600 | 0.1525 | 1005.7556 | 0.3117 | 1006.0674 | 1.0000 | 1.0000 |
| b2_title_masked | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 494.9260 | 559.9260 | 0.1502 | 1005.7556 | 0.3026 | 1006.0583 | 1.0000 | 1.0000 |
| b2_source_id_grouped | 0.7770 | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 494.9260 | 559.9260 | 0.1502 | 1005.7556 | 0.3104 | 1006.0661 | 1.0000 | 1.0000 |
| b2_title_metadata_separated | 0.7770 | 0.0020 | 0.0728 | 0.7400 | 0.7770 | 0.3366 | 516.2000 | 581.2000 | 0.1409 | 1005.7556 | 0.3246 | 1006.0803 | 1.0000 | 1.0000 |

### Boundary Vs Title Effect Decomposition

| metric | value |
| --- | --- |
| delta_doc_boundary_minus_flat | 0.0000 |
| delta_title_minus_doc_boundary | 0.0033 |
| delta_title_masked_minus_flat | 0.0000 |
| delta_source_id_minus_flat | 0.0000 |
| delta_metadata_title_minus_flat | -0.0016 |

### Title Boundary Attribution

| title_contains_answer_rate | title_contains_query_entity_rate | mean_title_question_overlap | mean_title_answer_overlap | boundary_generalization_score | title_dependency_score |
| --- | --- | --- | --- | --- | --- |
| 0.2460 | 0.9520 | 0.1529 | 0.0475 | 0.0000 | 0.0033 |

### Attribution Groups

| group | count | mean_b2_flat_f1 | mean_doc_boundary_grouped_f1 | mean_title_grouped_f1 | mean_delta_doc_boundary_minus_flat | mean_delta_title_minus_doc_boundary |
| --- | --- | --- | --- | --- | --- | --- |
| high_title_question_overlap | 270 | 0.0824 | 0.0824 | 0.0886 | 0.0000 | 0.0062 |
| low_title_question_overlap | 230 | 0.0648 | 0.0648 | 0.0647 | 0.0000 | -0.0001 |
| title_contains_answer=False | 377 | 0.0587 | 0.0587 | 0.0591 | 0.0000 | 0.0004 |
| title_contains_answer=True | 123 | 0.1221 | 0.1221 | 0.1342 | 0.0000 | 0.0122 |
| title_contains_query_entity=False | 24 | 0.0385 | 0.0385 | 0.0385 | 0.0000 | 0.0000 |
| title_contains_query_entity=True | 476 | 0.0761 | 0.0761 | 0.0796 | 0.0000 | 0.0034 |

### Safe Formatter Gate

| variant | safe_replacement_gate |
| --- | --- |
| b2_doc_boundary_grouped | true |
| b2_title_grouped | true |
| b2_title_masked | true |
| b2_source_id_grouped | true |
| b2_title_metadata_separated | false |

### Aggregate Baseline Comparison

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.6760 | 0.1790 | 0.2172 | 749.4660 | 0.2898 | 36.0486 | 72.3306 | 108.3791 |
| Dense RAG | 0.9440 | 0.2570 | 0.3136 | 657.5840 | 0.4769 | 34.3056 | 70.9209 | 105.2264 |
| RAPTOR | 0.4096 | 0.1230 | 0.1502 | 3268.3800 | 0.0460 | 72.3800 | 174.8600 | 247.2400 |
| HippoRAG2 | 0.9510 | 0.2590 | 0.3126 | 668.1370 | 0.4679 | 902.0300 | 71.5042 | 973.5343 |
| LightRAG | 0.9217 | 0.2610 | 0.3229 | 640.9500 | 0.5038 | 293.9200 | 78.7500 | 372.6700 |
| ACE-RAG | 0.9210 | 0.3090 | 0.3791 | 458.1940 | 0.8274 | 447.1669 | 92.0000 | 539.1000 |
| b2_title_grouped | n/a | n/a | 0.0776 | n/a | n/a | n/a | n/a | n/a |

### Baseline Comparison Caveat

Comparison against BM25/Dense/RAPTOR/HippoRAG2/LightRAG/ACE-RAG is aggregate-reference only; exact paired query IDs/order are not verified.

## 2wikimultihopqa

### Result Table

| variant | Recall@5 | EM | F1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.5905 | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 415.0860 | 0.2255 | 1202.4475 | 0.2168 | 1202.6643 | 1.0000 | 1.0000 |
| tree_shell1_semantic_query_order | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 437.0160 | 0.2180 | 1086.9121 | 0.2292 | 1087.1413 | 1.0000 | 1.0000 |
| b2_flat | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 437.0160 | 0.2180 | 1086.9121 | 0.2268 | 1087.1390 | 1.0000 | 1.0000 |
| b2_doc_boundary_grouped | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 387.7040 | 452.7040 | 0.2091 | 1086.9121 | 0.2432 | 1087.1553 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.6385 | 0.0020 | 0.1049 | 0.5080 | 0.6385 | 0.2906 | 404.3320 | 469.3320 | 0.2595 | 1086.9121 | 0.2569 | 1087.1691 | 1.0000 | 1.0000 |
| b2_title_masked | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 387.7040 | 452.7040 | 0.2091 | 1086.9121 | 0.2423 | 1087.1545 | 1.0000 | 1.0000 |
| b2_source_id_grouped | 0.6385 | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 387.7040 | 452.7040 | 0.2091 | 1086.9121 | 0.2510 | 1087.1632 | 1.0000 | 1.0000 |
| b2_title_metadata_separated | 0.6385 | 0.0000 | 0.0929 | 0.5080 | 0.6385 | 0.2906 | 412.1760 | 477.1760 | 0.2254 | 1086.9121 | 0.2633 | 1087.1754 | 1.0000 | 1.0000 |

### Boundary Vs Title Effect Decomposition

| metric | value |
| --- | --- |
| delta_doc_boundary_minus_flat | 0.0000 |
| delta_title_minus_doc_boundary | 0.0239 |
| delta_title_masked_minus_flat | 0.0000 |
| delta_source_id_minus_flat | 0.0000 |
| delta_metadata_title_minus_flat | 0.0118 |

### Title Boundary Attribution

| title_contains_answer_rate | title_contains_query_entity_rate | mean_title_question_overlap | mean_title_answer_overlap | boundary_generalization_score | title_dependency_score |
| --- | --- | --- | --- | --- | --- |
| 0.3520 | 0.9920 | 0.2128 | 0.0629 | 0.0000 | 0.0239 |

### Attribution Groups

| group | count | mean_b2_flat_f1 | mean_doc_boundary_grouped_f1 | mean_title_grouped_f1 | mean_delta_doc_boundary_minus_flat | mean_delta_title_minus_doc_boundary |
| --- | --- | --- | --- | --- | --- | --- |
| high_title_question_overlap | 250 | 0.1283 | 0.1283 | 0.1650 | 0.0000 | 0.0368 |
| low_title_question_overlap | 250 | 0.0339 | 0.0339 | 0.0448 | 0.0000 | 0.0109 |
| title_contains_answer=False | 324 | 0.0304 | 0.0304 | 0.0425 | 0.0000 | 0.0121 |
| title_contains_answer=True | 176 | 0.1744 | 0.1744 | 0.2199 | 0.0000 | 0.0455 |
| title_contains_query_entity=False | 4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| title_contains_query_entity=True | 496 | 0.0817 | 0.0817 | 0.1058 | 0.0000 | 0.0240 |

### Safe Formatter Gate

| variant | safe_replacement_gate |
| --- | --- |
| b2_doc_boundary_grouped | true |
| b2_title_grouped | true |
| b2_title_masked | true |
| b2_source_id_grouped | true |
| b2_title_metadata_separated | false |

### Aggregate Baseline Comparison

| method | Recall@5 | EM | F1 | avg_context_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.5308 | 0.0360 | 0.0421 | 1111.1500 | 0.0379 | 22.9128 | 86.6700 | 109.5828 |
| Dense RAG | 0.7652 | 0.0740 | 0.0806 | 793.8530 | 0.1016 | 31.4980 | 75.7440 | 107.2420 |
| RAPTOR | 0.5615 | 0.0650 | 0.0752 | 3097.5600 | 0.0243 | 70.8400 | 167.2000 | 238.0400 |
| HippoRAG2 | 0.8975 | 0.0800 | 0.0890 | 845.2790 | 0.1053 | 705.7783 | 76.1379 | 781.9162 |
| LightRAG | 0.8025 | 0.0830 | 0.0953 | 783.9900 | 0.1215 | 298.9900 | 74.3500 | 373.3300 |
| ACE-RAG | 0.8560 | 0.1160 | 0.1428 | 462.1300 | 0.3090 | 254.7859 | 87.1000 | 341.9000 |
| b2_title_grouped | n/a | n/a | 0.1049 | n/a | n/a | n/a | n/a | n/a |

### Baseline Comparison Caveat

Comparison against BM25/Dense/RAPTOR/HippoRAG2/LightRAG/ACE-RAG is aggregate-reference only; exact paired query IDs/order are not verified.

## Generalization Risk Assessment

The decision separates generic document/source boundary gains from gains that require actual title text. Title-only gains are treated as Wikipedia-title semantic dependency, not general GraphRAG evidence.

## Recommended Next Experiment

If generic document boundaries are confirmed, test a feature-flagged boundary serializer on non-Wikipedia datasets before considering adoption. If title semantics dominate, keep title grouping diagnostic or dataset-specific and move to generator/context-use error analysis.

## Local-Minimum Guard

| question | answer |
| --- | --- |
| Did we change retrieval? | no |
| Did we change B2 candidate pool? | no |
| Did we change B2 chunk IDs? | no |
| Did we change B2 chunk order? | no |
| Did we change prompt? | no |
| Did we use answer/gold labels? | no |
| Did we separate boundary effect from title semantic effect? | yes |
| Did we avoid treating Wikipedia title gains as general GraphRAG gains? | yes |
| Did we avoid claiming strict baseline superiority without paired protocol equivalence? | yes |
