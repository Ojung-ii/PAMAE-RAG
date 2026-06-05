# B2 Unified Failure Axis Report

## 1. Branch And Commit

- Branch: `diagnose-b2-unified-failure-axis`
- Commit: `cbee07f`

## 2. Current Method State Summary

- Default renderer remains `current_renderer`.
- Opt-in B2 remains `tree_shell1_semantic_query_order`.
- Diagnostic-only title, metadata, graph-grounded, and oracle variants are not adopted here.

## 3. Goal And Non-Goals

This diagnostic maps B2 failures onto one shared taxonomy across datasets. It does not introduce a retrieval method, renderer, formatter, prompt change, or dataset-specific improvement rule.

## 4. Fixed B2/Prompt Invariants

| dataset | available | common_qa valid | expected hash |
| --- | --- | --- | --- |
| hotpotqa | True | True | 31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d |
| 2wikimultihopqa | True | True | 31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d |

## 5. Unified Failure-Axis Taxonomy

- Axis A: candidate coverage from corpus mapping through B2 rendering.
- Axis B: Phase 1/Phase 2/support-tree preservation.
- Axis C: rendering, rank, and budget behavior.
- Axis D: context-use and answer selection failure.
- Axis E: title/subject dependency.
- Axis F: answer-containing and answer-copy oracle ceiling.

## hotpotqa Failure-Axis Table

| metric | value |
| --- | --- |
| num_queries | 500 |
| B2 F1 | 0.0743 |
| B2 answer_in_context | 0.7300 |
| B2 rendered answer rate | 0.7300 |
| primary_candidate_coverage | 0.0540 |
| primary_phase_preservation | 0.0900 |
| primary_rendering_order | 0.0840 |
| primary_context_use | 0.3680 |
| primary_title_subject_dependency | 0.0040 |
| primary_generator_or_evaluator | 0.0000 |
| answer_not_in_context | 0.2700 |
| answer_in_pool_not_rendered | 0.1020 |
| wrong_entity_in_context | 0.3720 |
| insufficient_in_context | 0.0000 |

## 2wikimultihopqa Failure-Axis Table

| metric | value |
| --- | --- |
| num_queries | 500 |
| B2 F1 | 0.0811 |
| B2 answer_in_context | 0.5060 |
| B2 rendered answer rate | 0.5060 |
| primary_candidate_coverage | 0.1520 |
| primary_phase_preservation | 0.1300 |
| primary_rendering_order | 0.1300 |
| primary_context_use | 0.2740 |
| primary_title_subject_dependency | 0.0080 |
| primary_generator_or_evaluator | 0.0000 |
| answer_not_in_context | 0.4940 |
| answer_in_pool_not_rendered | 0.1640 |
| wrong_entity_in_context | 0.2820 |
| insufficient_in_context | 0.0000 |

## 8. Cross-Dataset Shared Vs Dataset-Specific Axes

- Shared axes: `context_use`
- Dataset-specific axes: `candidate_coverage, phase_preservation, rendering_order`
- Unified next-direction recommendation: `UNIFIED_CANDIDATE_COVERAGE_DIAGNOSTIC`

Dataset-specific diagnosis is allowed, but the recommended next experiment must use a single dataset-agnostic trigger or mechanism.

## 9. Oracle Staircase Summary

| dataset | B2 F1 | answer oracle F1 | pool oracle F1 | rendered oracle F1 | copy oracle F1 |
| --- | --- | --- | --- | --- | --- |
| hotpotqa | 0.0743 | 0.2688 | 0.1311 | 0.1192 | 0.6551 |
| 2wikimultihopqa | 0.0811 | 0.2289 | 0.1318 | 0.1197 | 0.6548 |

## 10. Aggregate Baseline Comparison

| dataset | type | B2 F1 | ACE F1 | best baseline | best F1 | B2-ACE | B2-best |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | aggregate_reference | 0.0743 | 0.3791 | ACE-RAG | 0.3791 | -0.3048 | -0.3048 |
| 2wikimultihopqa | aggregate_reference | 0.0811 | 0.1428 | ACE-RAG | 0.1428 | -0.0617 | -0.0617 |

Comparison type is aggregate reference only unless exact query IDs and order are separately verified.

## 11. Unified Next-Direction Recommendation

The next diagnostic should target candidate coverage with one dataset-agnostic graph condition for missed answer carriers.

## 12. Why Dataset-Specific Improvements Are Disallowed

The datasets expose different failure mixtures, but adding dataset-specific rules would turn a diagnostic distinction into benchmark-specific method logic. Future changes must use one shared mechanism and can only vary through query-local evidence already produced by the same pipeline.

## 13. Local-Minimum Guard

| question | answer |
| --- | --- |
| Did we change retrieval? | No |
| Did we change B2? | No |
| Did we change prompt? | No |
| Did we add a new renderer? | No |
| Did we use answer/gold outside diagnostics? | No |
| Did we allow dataset-specific diagnosis but reject dataset-specific improvements? | Yes |
| Did we identify a unified improvement target? | Yes |
| Did we avoid claiming strict baseline superiority without paired protocol equivalence? | Yes |

Final decision: `UNIFIED_FAILURE_AXIS_DIAGNOSED`
