# B2 Graph-Grounded Surface Report

- Branch: `diagnose-b2-graph-grounded-surface-format`
- Commit: `0bfa819`
- Fixed `common_qa` prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `TITLE_ONLY_SEMANTIC_DEPENDENCY_CONFIRMED`

## Previous Conclusion

The previous metadata surface diagnostic ended with `TITLE_ONLY_SEMANTIC_DEPENDENCY`: actual title text, not generic source IDs or chunk-local entity headers, explained the strongest formatting gain.

## Goal And Non-Goals

This run keeps B2 retrieval, `T_q ∪ S1`, selected chunk IDs, selected chunk order, prompt, generator, evaluator, and context budget fixed. Only deterministic serialization changes.

No retrieval method, candidate source, shell expansion, score mixing, answer-aware retrieval, gold-aware retrieval, prompt change, or LLM-generated summary was added.

## Fixed B2 Chunk-Set Invariant

Every graph-grounded/title variant is required to preserve `selected_chunk_ids == B2 selected_chunk_ids` and `selected_chunk_order == B2 selected_chunk_order` for every query.

## Graph-Derived Grounding Definition

Grounding entities are selected from deterministic content-graph entity mentions and the B2 support-tree/shell structure reconstructed from the B2 medoids and query anchors. Shell chunks prefer entities shared with their nearest support-tree chunk. Non-title graph-grounded variants emit no actual title metadata.

## Formatter Definitions

- `b2_flat`: existing B2 serialization.
- `b2_title_grouped`: actual title reference.
- `b2_title_masked`: title position retained with title text masked.
- `b2_grounding_entity_header`: graph-derived grounding entities only.
- `b2_grounding_entity_plus_source_id`: deterministic source id plus graph grounding.
- `b2_path_role_grounding_header`: generic graph role plus graph grounding.
- `b2_title_plus_grounding_entity`: actual title plus graph grounding, diagnostic only.

## Test And Invariant Status

Verification command: `python -m compileall src tests scripts && pytest -q`.
Result: `compileall` passed and `pytest -q` reported `176 passed`.
All format variants reported same-chunk ID and same-order rates of `1.0` on both primary datasets.

## hotpotqa

### Result Table

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 545.6920 | 0.1495 | 775.8379 | 0.2864 | 776.1243 |  |  |
| tree_shell1_semantic_query_order | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 780.7118 | 0.2870 | 780.9988 |  |  |
| b2_flat | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 780.7118 | 0.2558 | 780.9675 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.0020 | 0.0776 | 0.7400 | 0.7770 | 0.3366 | 508.9600 | 573.9600 | 0.1525 | 780.7118 | 0.4345 | 781.1463 | 1.0000 | 1.0000 |
| b2_title_masked | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 494.9260 | 559.9260 | 0.1502 | 780.7118 | 0.4211 | 781.1329 | 1.0000 | 1.0000 |
| b2_grounding_entity_header | 0.0020 | 0.0726 | 0.7300 | 0.7770 | 0.3366 | 512.8380 | 577.8380 | 0.1416 | 780.7118 | 0.2863 | 780.9981 | 1.0000 | 1.0000 |
| b2_grounding_entity_plus_source_id | 0.0020 | 0.0726 | 0.7300 | 0.7770 | 0.3366 | 527.3180 | 592.3180 | 0.1378 | 780.7118 | 0.2957 | 781.0075 | 1.0000 | 1.0000 |
| b2_path_role_grounding_header | 0.0020 | 0.0726 | 0.7300 | 0.7770 | 0.3366 | 527.3180 | 592.3180 | 0.1378 | 780.7118 | 0.3304 | 781.0422 | 1.0000 | 1.0000 |
| b2_title_plus_grounding_entity | 0.0020 | 0.0731 | 0.7400 | 0.7770 | 0.3366 | 541.3520 | 606.3520 | 0.1350 | 780.7118 | 0.3359 | 781.0477 | 1.0000 | 1.0000 |

### Title Vs Graph-Grounding Effect Decomposition

| effect | F1 delta |
| --- | ---: |
| title - flat | 0.0033 |
| grounding - flat | -0.0017 |
| grounding+source - flat | -0.0017 |
| path-role grounding - flat | -0.0017 |
| title - grounding+source | 0.0050 |
| title+grounding - title | -0.0045 |

### Grounding And Title Attribution

| metric | value |
| --- | ---: |
| title_contains_answer_rate | 0.2440 |
| title_contains_query_entity_rate | 0.9640 |
| grounding_contains_answer_rate | 0.1100 |
| grounding_contains_query_entity_rate | 0.9120 |
| grounding_title_match_rate | 0.3060 |
| mean_title_question_overlap | 0.2271 |
| mean_grounding_question_overlap | 0.2714 |
| grounding_entity_truncation_rate | 0.9060 |
| mean_grounding_entity_count | 1.5083 |
| title_dependency_score | 0.0050 |
| grounding_replacement_score | -0.0017 |
| grounding_generalization_score | -0.0017 |

### Format Gates

| variant | pass | blockers |
| --- | --- | --- |
| b2_title_grouped | False | generation_ms |
| b2_title_masked | False | generation_ms |
| b2_grounding_entity_header | False | qa_f1 |
| b2_grounding_entity_plus_source_id | False | qa_f1 |
| b2_path_role_grounding_header | False | qa_f1, generation_ms |
| b2_title_plus_grounding_entity | False | qa_f1, tokens, generation_ms |

### Aggregate Baseline Comparison

| field | value |
| --- | --- |
| comparison_type | aggregate_reference |
| best_safe_graph_grounded_formatter | none |
| best_safe_graph_grounded_f1 | 0.0000 |
| b2_flat_f1 | 0.0743 |
| title_grouped_f1 | 0.0776 |
| ace_rag_f1 | 0.3791 |
| best_baseline_method | ACE-RAG |
| best_baseline_f1 | 0.3791 |
| delta_best_safe_minus_b2 | -0.0743 |
| delta_best_safe_minus_ace | -0.3791 |
| delta_best_safe_minus_best_baseline | -0.3791 |

## 2wikimultihopqa

### Result Table

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0960 | 415.0960 | 0.2255 | 990.7844 | 0.2957 | 991.0801 |  |  |
| tree_shell1_semantic_query_order | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 371.4780 | 436.4780 | 0.2183 | 1015.7222 | 0.3105 | 1016.0327 |  |  |
| b2_flat | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 371.4780 | 436.4780 | 0.2183 | 1015.7222 | 0.1938 | 1015.9160 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.0020 | 0.1049 | 0.5080 | 0.6385 | 0.2905 | 403.7680 | 468.7680 | 0.2599 | 1015.7222 | 0.3070 | 1016.0291 | 1.0000 | 1.0000 |
| b2_title_masked | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 387.1660 | 452.1660 | 0.2094 | 1015.7222 | 0.3445 | 1016.0666 | 1.0000 | 1.0000 |
| b2_grounding_entity_header | 0.0000 | 0.0779 | 0.5060 | 0.6385 | 0.2905 | 405.6600 | 470.6600 | 0.1921 | 1015.7222 | 0.2953 | 1016.0175 | 1.0000 | 1.0000 |
| b2_grounding_entity_plus_source_id | 0.0000 | 0.0779 | 0.5060 | 0.6385 | 0.2905 | 421.3480 | 486.3480 | 0.1849 | 1015.7222 | 0.2805 | 1016.0026 | 1.0000 | 1.0000 |
| b2_path_role_grounding_header | 0.0000 | 0.0779 | 0.5060 | 0.6385 | 0.2905 | 421.3480 | 486.3480 | 0.1849 | 1015.7222 | 0.2524 | 1015.9746 | 1.0000 | 1.0000 |
| b2_title_plus_grounding_entity | 0.0000 | 0.1042 | 0.5080 | 0.6385 | 0.2905 | 437.9500 | 502.9500 | 0.2380 | 1015.7222 | 0.2546 | 1015.9768 | 1.0000 | 1.0000 |

### Title Vs Graph-Grounding Effect Decomposition

| effect | F1 delta |
| --- | ---: |
| title - flat | 0.0239 |
| grounding - flat | -0.0032 |
| grounding+source - flat | -0.0032 |
| path-role grounding - flat | -0.0032 |
| title - grounding+source | 0.0270 |
| title+grounding - title | -0.0007 |

### Grounding And Title Attribution

| metric | value |
| --- | ---: |
| title_contains_answer_rate | 0.3520 |
| title_contains_query_entity_rate | 0.9940 |
| grounding_contains_answer_rate | 0.0240 |
| grounding_contains_query_entity_rate | 0.8500 |
| grounding_title_match_rate | 0.0980 |
| mean_title_question_overlap | 0.2751 |
| mean_grounding_question_overlap | 0.1875 |
| grounding_entity_truncation_rate | 0.9820 |
| mean_grounding_entity_count | 1.5559 |
| title_dependency_score | 0.0270 |
| grounding_replacement_score | -0.0032 |
| grounding_generalization_score | -0.0032 |

### Format Gates

| variant | pass | blockers |
| --- | --- | --- |
| b2_title_grouped | False | generation_ms |
| b2_title_masked | False | generation_ms |
| b2_grounding_entity_header | False | qa_f1, generation_ms |
| b2_grounding_entity_plus_source_id | False | qa_f1, tokens, generation_ms |
| b2_path_role_grounding_header | False | qa_f1, tokens, generation_ms |
| b2_title_plus_grounding_entity | False | tokens, generation_ms |

### Aggregate Baseline Comparison

| field | value |
| --- | --- |
| comparison_type | aggregate_reference |
| best_safe_graph_grounded_formatter | none |
| best_safe_graph_grounded_f1 | 0.0000 |
| b2_flat_f1 | 0.0811 |
| title_grouped_f1 | 0.1049 |
| ace_rag_f1 | 0.1428 |
| best_baseline_method | ACE-RAG |
| best_baseline_f1 | 0.1428 |
| delta_best_safe_minus_b2 | -0.0811 |
| delta_best_safe_minus_ace | -0.1428 |
| delta_best_safe_minus_best_baseline | -0.1428 |

## Best Safe Formatter Vs B2

Only non-title graph-grounded variants are considered safe graph-grounded replacement candidates. `b2_title_grouped` and `b2_title_plus_grounding_entity` are title-semantic references, not general adoption candidates.

## Generalization Risk Assessment

If actual-title variants improve while graph-grounded variants do not approach them, the gain remains tied to Wikipedia-style title semantics rather than a general GraphRAG grounding principle.

## Recommended Next Experiment

If graph grounding cannot recover the title-grouped gain, keep title formatting diagnostic or dataset-specific and move to generator/context-use error analysis or a non-oracle answer-carrier proxy.

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2 candidate pool? No.
- Did we change B2 chunk IDs? No, same-chunk invariants are reported.
- Did we change B2 chunk order? No, same-order invariants are reported.
- Did we change prompt? No, the fixed `common_qa` hash is required.
- Did we use answer/gold labels? Only in diagnostics, not format construction.
- Did grounding entity selection use only graph/index metadata? Yes.
- Did we separate title semantics from graph-derived grounding context? Yes.
- Did we avoid treating Wikipedia title gains as general GraphRAG gains? Yes.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes; baseline comparison is aggregate reference only.

Final decision: `TITLE_ONLY_SEMANTIC_DEPENDENCY_CONFIRMED`
