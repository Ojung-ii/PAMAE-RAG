# D2 Rendering Transfer Diagnostic Report

- Branch: `diagnose-d2-rendering-transfer`
- Commit: `5e65347`
- Prompt: `common_qa` / `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Decision: `POOL_GAIN_NOT_RENDERED`
- Recommended unified next diagnostic: `DIAGNOSE_D2_BUDGETED_RENDERING`

## Current Method State

Default remains `current_renderer`; B2 remains opt-in as `tree_shell1_semantic_query_order`.
D2 is rendered only as `D2_RENDER_PROBE` in this diagnostic. No production retrieval, terminal rule, B2 renderer, prompt, generator, evaluator, default config, or context budget was changed.

## Goal And Non-Goals

This diagnostic asks whether the D2 residual support-tree terminal signal transfers from answer-pool inclusion to rendered answer context and final QA. It does not adopt D2 and does not create a production feature flag.

## Fixed B2/Prompt/Generator/Evaluator Invariants

- Fixed prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`.
- Renderer: existing B2 query-angular lexicographic renderer.
- Budget: same `max_context_tokens` and `max_context_nodes` as production B2 configs.
- Generator/evaluator: existing deterministic `common_qa` QA runner.
- Baseline comparisons are `aggregate_reference_only`.

## D0 Production Replay Check

| dataset | support-tree match | shell1 match | rendered IDs match | rendered order match |
| --- | ---: | ---: | ---: | ---: |
| hotpotqa | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2wikimultihopqa | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## D2 Diagnostic Terminal Selection

D2 uses the previously verified residual support-tree coverage representative: select one active non-medoid terminal minimizing diagnostic `Psi_q(Theta_refined union {v})`, tie-broken by higher `rho_q`, smaller distance to current `T_q`, then deterministic chunk id. D2 does not access answer, gold, supporting facts, oracle labels, or dataset name.

## D2 Pool-Level Gain Recap
- hotpotqa: D0 answer pool 0.8320; D2 0.8700; D5 oracle 0.9360; D2 pool ratio 1.3570.
- 2wikimultihopqa: D0 answer pool 0.6700; D2 0.7120; D5 oracle 0.8240; D2 pool ratio 1.3805.

## hotpotqa D0 Vs D2 Rendered QA
| variant | n | F1 | EM | ans pool | ans ctx | rendered recall | context F1 | ctx tok | retrieval ms | generation ms | pool size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_B2_PRODUCTION_REPLAY | 100 | 0.0781 | 0.0000 | 0.8400 | 0.7700 | 0.7900 | 0.3422 | 482.7700 | 1372.8512 | 0.2465 | 81.6200 |
| D2_RENDER_PROBE | 100 | 0.0756 | 0.0000 | 0.8800 | 0.6900 | 0.7250 | 0.3141 | 482.8300 | 11.3287 | 0.2547 | 108.8900 |
| D5_ORACLE_ANSWER_TERMINAL_RENDER_PROBE | 100 | 0.0777 | 0.0000 | 0.9400 | 0.9400 | 0.8150 | 0.3547 | 481.7100 | 9.6132 | 0.2333 | 90.1100 |

## 2wikimultihopqa D0 Vs D2 Rendered QA
| variant | n | F1 | EM | ans pool | ans ctx | rendered recall | context F1 | ctx tok | retrieval ms | generation ms | pool size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_B2_PRODUCTION_REPLAY | 100 | 0.0843 | 0.0100 | 0.6000 | 0.4900 | 0.6400 | 0.2926 | 360.6500 | 1477.8518 | 0.1872 | 79.9700 |
| D2_RENDER_PROBE | 100 | 0.0842 | 0.0100 | 0.6700 | 0.4600 | 0.6150 | 0.2863 | 378.9300 | 11.1827 | 0.1899 | 108.3800 |
| D5_ORACLE_ANSWER_TERMINAL_RENDER_PROBE | 100 | 0.0845 | 0.0100 | 0.7600 | 0.7400 | 0.6775 | 0.3104 | 389.0100 | 9.2210 | 0.2000 | 87.2700 |

## Pool-To-Render And Render-To-QA Transfer
| dataset | n | delta F1 | delta ans pool | delta ans ctx | delta recall | token ratio | retrieval ratio | pool->render | render->QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2wikimultihopqa | 100 | -0.0001 | 0.0700 | -0.0300 | -0.0250 | 1.0507 | 0.0076 | 0.4286 | 0.0000 |
| hotpotqa | 100 | -0.0025 | 0.0400 | -0.0800 | -0.0650 | 1.0001 | 0.0083 | 0.7500 | 0.0000 |

## Transfer Category Distribution
| dataset | T0_NO_POOL_GAIN | T1_POOL_GAIN_NOT_RENDERED | T2_POOL_GAIN_RENDERED_NOT_QA | T3_POOL_GAIN_RENDERED_QA_IMPROVED | T4_POOL_GAIN_RENDERED_QA_REGRESSED | T5_NO_POOL_GAIN_BUT_QA_CHANGED | T6_CONTEXT_TOKEN_BLOWUP | T7_ANSWER_RENDERED_LATE | T8_WRONG_ENTITY_AFTER_D2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2wikimultihopqa | 44 | 3 | 0 | 0 | 0 | 2 | 34 | 2 | 15 |
| hotpotqa | 53 | 1 | 0 | 0 | 1 | 3 | 7 | 17 | 18 |

## Answer Position And Token Growth
- 2wikimultihopqa: context token ratio `1.0507`, context blowup rate `0.3400`, pool-gain-not-rendered rate `0.0300`.
- hotpotqa: context token ratio `1.0001`, context blowup rate `0.0700`, pool-gain-not-rendered rate `0.0100`.

## Wrong-Entity/Context-Use After D2
- 2wikimultihopqa: rendered-but-wrong-entity rate `0.1500`.
- hotpotqa: rendered-but-wrong-entity rate `0.1800`.

## Oracle Answer-Terminal Upper Bound
- 2wikimultihopqa: D5 oracle F1 `0.0845`, D2 fraction of oracle F1 gain `-0.2458`, D2 fraction of oracle answer-context gain `-0.1200`.
- hotpotqa: D5 oracle F1 `0.0777`, D2 fraction of oracle F1 gain `n/a`, D2 fraction of oracle answer-context gain `-0.4706`.

## Aggregate Baseline Context
Aggregate reference only; no paired superiority/inferiority is claimed.

### hotpotqa
| method | F1 | avg ctx tokens | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | n/a | n/a | n/a | n/a |
| Dense RAG | n/a | n/a | n/a | n/a |
| RAPTOR | n/a | n/a | n/a | n/a |
| HippoRAG2 | n/a | n/a | n/a | n/a |
| LightRAG | n/a | n/a | n/a | n/a |
| ACE-RAG | n/a | n/a | n/a | n/a |

### 2wikimultihopqa
| method | F1 | avg ctx tokens | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | n/a | n/a | n/a | n/a |
| Dense RAG | n/a | n/a | n/a | n/a |
| RAPTOR | n/a | n/a | n/a | n/a |
| HippoRAG2 | n/a | n/a | n/a | n/a |
| LightRAG | n/a | n/a | n/a | n/a |
| ACE-RAG | n/a | n/a | n/a | n/a |

## Shared Vs Dataset-Specific D2 Transfer Signal
- QA improves or ties on primary datasets: `False`.
- Answer context improves or ties on primary datasets: `False`.
- Rendered recall improves or ties on primary datasets: `False`.
- Token growth controlled on primary datasets: `True`.
- Retrieval time controlled on primary datasets: `True`.
Dataset-specific improvement rules remain disallowed.

## Recommended Unified Next Diagnostic

`DIAGNOSE_D2_BUDGETED_RENDERING`

## Why D2 Was Not Adopted

This branch is diagnostic-only. Even a positive D2 transfer signal would only justify a future multi-objective diagnostic; it would not justify production D2 adoption here.

## Local-Minimum Guard

- Did we change production retrieval? No.
- Did we change production B2? No.
- Did we change prompt? No.
- Did we change generator/evaluator? No.
- Did we add D2 as a production terminal rule? No.
- Did we render D2 only as a diagnostic probe? Yes.
- Did D2 avoid answer/gold leakage? Yes for D2; D5 is explicitly oracle-only.
- Did D0 exactly reproduce production B2? Yes.
- Did D2 improve both Hotpot and 2Wiki? No.
- Did D2 avoid uncontrolled token/context growth? Yes.
- Did we reject dataset-specific improvement rules? Yes.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.

## Final Decision

`POOL_GAIN_NOT_RENDERED`
