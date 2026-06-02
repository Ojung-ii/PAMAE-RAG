# B2 Metadata Surface Format Report

- Branch: `diagnose-b2-metadata-surface-format`
- Commit: `cfce8fe`
- Fixed `common_qa` prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Final decision: `TITLE_ONLY_SEMANTIC_DEPENDENCY`

## Previous Conclusion

The previous boundary/title diagnostic ended with `TITLE_SEMANTIC_DEPENDENCY`: actual title text, not generic document boundaries, explained the title-grouped gain.

## Goal And Non-Goals

This diagnostic keeps B2 retrieval, the `T_q ∪ S1` candidate pool, selected chunk IDs, selected chunk order, prompt, generator, evaluator, and context budget fixed. Only deterministic context serialization changes.

No retrieval method, candidate source, threshold, score mixing, global dense retrieval, answer-aware retrieval, or gold-aware retrieval was added.

## Fixed B2 Chunk-Set Invariant

All metadata/title/source/entity variants are required to preserve `selected_chunk_ids == B2 selected_chunk_ids` and `selected_chunk_order == B2 selected_chunk_order` for every query.

## Formatter Definitions

- `b2_flat`: existing B2 serialization.
- `b2_title_grouped`: actual source title grouped reference.
- `b2_title_masked`: title position retained with title text masked.
- `b2_chunk_entity_header`: chunk-local graph/index text entities only, capped at five.
- `b2_source_path_header`: non-title source path/id where available, otherwise deterministic source id.
- `b2_entity_plus_source_header`: non-title source id plus chunk-local entities.
- `b2_title_plus_entity_header`: actual title plus chunk-local entities, diagnostic only.

## Test And Invariant Status

Verification command: `python -m compileall src tests scripts && pytest -q`.
Result: `compileall` passed and `pytest -q` reported `175 passed`.
All format variants report `same_chunk_ids_rate = 1.0000` and `same_chunk_order_rate = 1.0000` on both primary datasets.

## hotpotqa

### Result Table

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 545.6920 | 0.1495 | 743.1374 | 0.2819 | 743.4194 |  |  |
| tree_shell1_semantic_query_order | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 751.2396 | 0.2688 | 751.5084 |  |  |
| b2_flat | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 545.4460 | 0.1547 | 751.2396 | 0.2853 | 751.5249 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.0020 | 0.0776 | 0.7400 | 0.7770 | 0.3366 | 508.9600 | 573.9600 | 0.1525 | 751.2396 | 0.3124 | 751.5521 | 1.0000 | 1.0000 |
| b2_title_masked | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 494.9260 | 559.9260 | 0.1502 | 751.2396 | 0.3018 | 751.5414 | 1.0000 | 1.0000 |
| b2_chunk_entity_header | 0.0020 | 0.0736 | 0.7300 | 0.7770 | 0.3366 | 562.0580 | 627.0580 | 0.1309 | 751.2396 | 0.3285 | 751.5681 | 1.0000 | 1.0000 |
| b2_source_path_header | 0.0020 | 0.0717 | 0.7300 | 0.7770 | 0.3366 | 502.1660 | 567.1660 | 0.1428 | 751.2396 | 0.2987 | 751.5383 | 1.0000 | 1.0000 |
| b2_entity_plus_source_header | 0.0020 | 0.0736 | 0.7300 | 0.7770 | 0.3366 | 576.5380 | 641.5380 | 0.1276 | 751.2396 | 0.3520 | 751.5916 | 1.0000 | 1.0000 |
| b2_title_plus_entity_header | 0.0020 | 0.0739 | 0.7400 | 0.7770 | 0.3366 | 590.5720 | 655.5720 | 0.1251 | 751.2396 | 0.3594 | 751.5991 | 1.0000 | 1.0000 |

### Title Vs Entity/Source Metadata Effect

| effect | F1 delta |
| --- | ---: |
| title - flat | 0.0033 |
| entity - flat | -0.0007 |
| source - flat | -0.0026 |
| entity+source - flat | -0.0007 |
| title - entity+source | 0.0040 |
| title+entity - title | -0.0037 |

### Metadata Surface Attribution

| metric | value |
| --- | ---: |
| title_contains_answer_rate | 0.2500 |
| title_contains_query_entity_rate | 0.9520 |
| entity_header_contains_answer_rate | 0.3100 |
| entity_header_contains_query_entity_rate | 0.9900 |
| mean_title_question_overlap | 0.3645 |
| mean_entity_question_overlap | 0.4196 |
| entity_header_truncation_rate | 0.9980 |
| source_path_equals_title_rate | 0.0000 |
| title_dependency_score | 0.0040 |
| entity_replacement_score | -0.0007 |
| metadata_generalization_score | -0.0007 |

### Format Gates

| variant | pass | blockers |
| --- | --- | --- |
| b2_title_grouped | True | none |
| b2_title_masked | True | none |
| b2_chunk_entity_header | False | qa_f1, tokens |
| b2_source_path_header | False | qa_f1 |
| b2_entity_plus_source_header | False | qa_f1, tokens |
| b2_title_plus_entity_header | False | qa_f1, tokens, generation_ms |

### Aggregate Baseline Reference

| field | value |
| --- | --- |
| comparison_type | aggregate_reference |
| best_safe_formatter | b2_title_grouped |
| best_safe_formatter_f1 | 0.0776 |
| b2_flat_f1 | 0.0743 |
| ace_rag_f1 | 0.3791 |
| best_baseline_method | ACE-RAG |
| best_baseline_f1 | 0.3791 |
| delta_best_safe_minus_b2 | 0.0033 |
| delta_best_safe_minus_ace | -0.3015 |
| delta_best_safe_minus_best_baseline | -0.3015 |

## 2wikimultihopqa

### Result Table

| variant | em | qa_f1 | answer_in_context | rendered_recall | context_f1 | avg_context_tokens | avg_prompt_tokens | F1_per_1k_ctx | retrieval_ms | generation_ms | total_ms | same_chunk_ids_rate | same_chunk_order_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0960 | 415.0960 | 0.2255 | 933.4230 | 0.2153 | 933.6383 |  |  |
| tree_shell1_semantic_query_order | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 371.4780 | 436.4780 | 0.2183 | 914.1694 | 0.2234 | 914.3928 |  |  |
| b2_flat | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 371.4780 | 436.4780 | 0.2183 | 914.1694 | 0.2174 | 914.3868 | 1.0000 | 1.0000 |
| b2_title_grouped | 0.0020 | 0.1049 | 0.5080 | 0.6385 | 0.2905 | 403.7680 | 468.7680 | 0.2599 | 914.1694 | 0.2472 | 914.4166 | 1.0000 | 1.0000 |
| b2_title_masked | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2905 | 387.1660 | 452.1660 | 0.2094 | 914.1694 | 0.2440 | 914.4134 | 1.0000 | 1.0000 |
| b2_chunk_entity_header | 0.0000 | 0.0840 | 0.5060 | 0.6385 | 0.2905 | 449.4680 | 514.4680 | 0.1869 | 914.1694 | 0.2786 | 914.4479 | 1.0000 | 1.0000 |
| b2_source_path_header | 0.0000 | 0.0771 | 0.5060 | 0.6385 | 0.2905 | 395.0100 | 460.0100 | 0.1953 | 914.1694 | 0.2420 | 914.4114 | 1.0000 | 1.0000 |
| b2_entity_plus_source_header | 0.0000 | 0.0840 | 0.5060 | 0.6385 | 0.2905 | 465.1560 | 530.1560 | 0.1805 | 914.1694 | 0.3002 | 914.4696 | 1.0000 | 1.0000 |
| b2_title_plus_entity_header | 0.0000 | 0.1041 | 0.5080 | 0.6385 | 0.2905 | 481.7580 | 546.7580 | 0.2161 | 914.1694 | 0.3842 | 914.5536 | 1.0000 | 1.0000 |

### Title Vs Entity/Source Metadata Effect

| effect | F1 delta |
| --- | ---: |
| title - flat | 0.0239 |
| entity - flat | 0.0029 |
| source - flat | -0.0039 |
| entity+source - flat | 0.0029 |
| title - entity+source | 0.0210 |
| title+entity - title | -0.0008 |

### Metadata Surface Attribution

| metric | value |
| --- | ---: |
| title_contains_answer_rate | 0.3620 |
| title_contains_query_entity_rate | 0.9920 |
| entity_header_contains_answer_rate | 0.2620 |
| entity_header_contains_query_entity_rate | 0.9920 |
| mean_title_question_overlap | 0.5839 |
| mean_entity_question_overlap | 0.4985 |
| entity_header_truncation_rate | 0.9980 |
| source_path_equals_title_rate | 0.0000 |
| title_dependency_score | 0.0210 |
| entity_replacement_score | 0.0029 |
| metadata_generalization_score | 0.0029 |

### Format Gates

| variant | pass | blockers |
| --- | --- | --- |
| b2_title_grouped | True | none |
| b2_title_masked | True | none |
| b2_chunk_entity_header | False | tokens, generation_ms |
| b2_source_path_header | False | qa_f1 |
| b2_entity_plus_source_header | False | tokens, generation_ms |
| b2_title_plus_entity_header | False | tokens, generation_ms |

### Aggregate Baseline Reference

| field | value |
| --- | --- |
| comparison_type | aggregate_reference |
| best_safe_formatter | b2_title_grouped |
| best_safe_formatter_f1 | 0.1049 |
| b2_flat_f1 | 0.0811 |
| ace_rag_f1 | 0.1428 |
| best_baseline_method | ACE-RAG |
| best_baseline_f1 | 0.1428 |
| delta_best_safe_minus_b2 | 0.0239 |
| delta_best_safe_minus_ace | -0.0379 |
| delta_best_safe_minus_best_baseline | -0.0379 |

## Best Safe Formatter Vs B2

A formatter is only considered safe if it preserves B2 chunk IDs/order, does not reduce answer coverage, rendered recall, or context F1, stays within the token and generation-time gates, and has no oracle leakage.

## Generalization Risk Assessment

If actual-title formats improve while entity/source metadata does not, the gain remains tied to Wikipedia-style title semantics rather than a general metadata reconstruction principle.

## Recommended Next Experiment

If metadata/entity surface variants do not recover the title-grouped gain, keep title formatting diagnostic or dataset-specific and move next to generator/context-use error analysis or non-oracle answer-carrier proxy design.

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2 candidate pool? No.
- Did we change B2 chunk IDs? No, same-chunk invariants are required and reported.
- Did we change B2 chunk order? No, same-order invariants are required and reported.
- Did we change prompt? No, the fixed `common_qa` hash is required.
- Did we use answer/gold labels? Only in diagnostics, not format construction.
- Did we use query-specific metadata selection? No.
- Did we separate title semantics from general metadata/entity context? Yes, through title, masked-title, source-id, entity, and entity+source ablations.
- Did we avoid treating Wikipedia title gains as general GraphRAG gains? Yes; aggregate comparisons are caveated and final labels distinguish title-only dependence from general metadata confirmation.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes; baseline comparison is aggregate reference only.

Final decision: `TITLE_ONLY_SEMANTIC_DEPENDENCY`
