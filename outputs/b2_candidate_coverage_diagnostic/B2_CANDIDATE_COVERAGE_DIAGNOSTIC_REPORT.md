# B2 Candidate Coverage Diagnostic Report

## Branch And Commit

- Branch: `diagnose-b2-candidate-coverage`
- Commit: `89684a8`

## Current Method State

- Default renderer remains `current_renderer`.
- B2 remains opt-in as `tree_shell1_semantic_query_order`.
- This diagnostic did not change retrieval, B2 ordering, context budget, prompt, generator, or evaluator.

## Goal And Non-Goals

Goal: locate B2-missed answer carriers relative to `T_q`, `S1`, diagnostic graph shells, same-source neighborhoods, and semantic proximity.

Non-goals: no candidate expansion, no S2 rendering, no same-source method, no semantic-near method, no score mixing, and no dataset-specific rule.

## Fixed B2/Prompt Invariants

- common_qa prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Prompt protocol valid: `true`
- B2 candidate pool remains `T_q union S1`.
- Diagnostic `S2`/`S3`, same-source, and semantic-near signals are report-only.

## Missed Carrier Location Taxonomy

The primary missed-carrier categories are `C0` through `C11`: corpus mapping miss, active universe miss, projection miss, support-structure miss, selected-basin miss, shell2 carrier, shell3/far carrier, same-source carrier, semantic-near graph-far carrier, in-pool-not-rendered, rendered-not-used, and no clear pattern.

## Current vs B2 Metrics

| dataset | renderer | EM | F1 | answer_in_context | rendered_recall | context_f1 | tokens | retrieval_ms | generation_ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hotpotqa | `current_renderer` | 0.0020 | 0.0719 | 0.6120 | 0.6280 | 0.2685 | 480.6920 | 1263.6798 | 0.2959 |
| hotpotqa | `tree_shell1_semantic_query_order` | 0.0020 | 0.0743 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 1286.9569 | 0.4117 |
| 2wikimultihopqa | `current_renderer` | 0.0020 | 0.0790 | 0.4700 | 0.5905 | 0.2668 | 350.0860 | 1382.9897 | 0.2210 |
| 2wikimultihopqa | `tree_shell1_semantic_query_order` | 0.0020 | 0.0811 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 1408.2507 | 0.3184 |

## Hotpot Missed Carrier Distribution

| category | queries |
| --- | ---: |
| `C0_NOT_FOUND_IN_CORPUS_MAPPING` | 10 |
| `C1_OUTSIDE_ACTIVE_UNIVERSE` | 21 |
| `C2_ACTIVE_BUT_OUTSIDE_PROJECTED` | 4 |
| `C3_PROJECTED_BUT_OUTSIDE_SUPPORT_STRUCTURE` | 3 |
| `C4_IN_SELECTED_BASIN_BUT_NOT_ON_TQ_OR_S1` | 154 |
| `C5_GRAPH_SHELL2_CARRIER` | 5 |
| `C6_GRAPH_SHELL3_OR_FAR_CARRIER` | 0 |
| `C7_SAME_SOURCE_MISSED_CARRIER` | 0 |
| `C8_SEMANTIC_NEAR_GRAPH_FAR_CARRIER` | 0 |
| `C9_IN_POOL_BUT_NOT_RENDERED` | 88 |
| `C10_RENDERED_BUT_NOT_USED` | 106 |
| `C11_NO_CLEAR_LOCATION_PATTERN` | 109 |

## 2Wiki Missed Carrier Distribution

| category | queries |
| --- | ---: |
| `C0_NOT_FOUND_IN_CORPUS_MAPPING` | 49 |
| `C1_OUTSIDE_ACTIVE_UNIVERSE` | 26 |
| `C2_ACTIVE_BUT_OUTSIDE_PROJECTED` | 2 |
| `C3_PROJECTED_BUT_OUTSIDE_SUPPORT_STRUCTURE` | 3 |
| `C4_IN_SELECTED_BASIN_BUT_NOT_ON_TQ_OR_S1` | 148 |
| `C5_GRAPH_SHELL2_CARRIER` | 2 |
| `C6_GRAPH_SHELL3_OR_FAR_CARRIER` | 0 |
| `C7_SAME_SOURCE_MISSED_CARRIER` | 0 |
| `C8_SEMANTIC_NEAR_GRAPH_FAR_CARRIER` | 0 |
| `C9_IN_POOL_BUT_NOT_RENDERED` | 68 |
| `C10_RENDERED_BUT_NOT_USED` | 114 |
| `C11_NO_CLEAR_LOCATION_PATTERN` | 88 |

## Graph Shell Diagnostics

| dataset | B2 F1 | answer_in_context | rendered_recall | Tq | S1 | Tq union S1 | rendered | shell2 | shell3+ | same-source Tq | semantic-near query | semantic-near Tq |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hotpotqa | 0.0743 | 0.7300 | 0.7460 | 0.5460 | 0.5560 | 0.8620 | 0.7460 | 0.1120 | 0.0000 | 0.5460 | 0.3060 | 0.2840 |
| 2wikimultihopqa | 0.0811 | 0.5060 | 0.5420 | 0.4380 | 0.3660 | 0.7100 | 0.5420 | 0.1680 | 0.0000 | 0.4380 | 0.2300 | 0.1980 |

## Same-Source Diagnostics

- `answer_same_source_as_Tq_rate` and `answer_same_source_as_B2_rate` measure whether missed carriers share source/document identity with the strict support tree or rendered B2 context.
- If source metadata is title-like, the trace marks it as diagnostic provenance only; no title text is used as a method here.

## Semantic-Near Graph-Far Diagnostics

- Semantic proximity uses the existing validated `nvidia/NV-Embed-v2` 4096D compatible cache when available.
- Percentiles are diagnostic only and never select or render candidates.

## Terminal-Set Diagnostic

- D1/D2/D3 terminal-set variants were not run in this round because recomputing alternative terminals would be invasive and could blur the diagnostics-only boundary.
- D0 current terminals are represented by the existing `T_q` and `S1` traces.

## Cross-Dataset Shared vs Dataset-Specific Signals

- Shared coverage signal: `ACTIVE_UNIVERSE`
- Signal means: `{"ACTIVE_UNIVERSE": 0.9179999999999999, "GRAPH_SHELL2": 0.14, "SAME_SOURCE": 0.492, "SEMANTIC_NEAR": 0.268}`
- Dataset-specific top signals: `[{"dataset": "hotpotqa", "top_signal": "ACTIVE_UNIVERSE", "value": 0.962}, {"dataset": "2wikimultihopqa", "top_signal": "ACTIVE_UNIVERSE", "value": 0.874}]`
- Safe unified candidate-extension hypothesis: Missed carriers often survive into active/projected space but do not enter T_q union S1, suggesting terminal-set preservation diagnostics are the safest next target.

## Aggregate Baseline Comparison

This is an aggregate reference comparison only. Exact paired query IDs for BM25/Dense/RAPTOR/HippoRAG2/LightRAG/ACE-RAG are not verified here.

| dataset | comparison | B2 F1 | ACE-RAG F1 | best baseline | best F1 | B2 minus ACE | B2 minus best |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| hotpotqa | aggregate_reference | 0.0743 | 0.3791 | ACE-RAG | 0.3791 | -0.3048 | -0.3048 |
| 2wikimultihopqa | aggregate_reference | 0.0811 | 0.1428 | ACE-RAG | 0.1428 | -0.0617 | -0.0617 |

## Unified Next-Direction Recommendation

- Recommendation label: `DIAGNOSE_TERMINAL_SET_REDESIGN`
- This is a future diagnostic target, not method adoption.

## Why No Candidate Expansion Was Adopted

The round intentionally measures where missed carriers sit. It does not render `S2`, add same-source chunks, use semantic-near chunks, or tune a threshold/top-k cap. Any future change must first be tested as a separate dataset-agnostic hypothesis.

## Final Decision

`CANDIDATE_COVERAGE_DIAGNOSED`

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2? No.
- Did we change prompt? No.
- Did we add candidates to the method? No.
- Did we render S2? No.
- Did we use answer/gold outside diagnostics? No.
- Did we allow dataset-specific diagnosis but reject dataset-specific improvements? Yes.
- Did we identify a unified coverage signal? Yes.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.
