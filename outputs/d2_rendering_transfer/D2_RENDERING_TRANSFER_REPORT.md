# D2 Rendering Transfer Diagnostic Report

- Branch: `diagnose-d2-rendering-transfer`
- Commit: `575c0f2`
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
| D0_B2_PRODUCTION_REPLAY | 500 | 0.0743 | 0.0020 | 0.8320 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 1311.5177 | 0.2459 | 82.7580 |
| D2_RENDER_PROBE | 500 | 0.0750 | 0.0020 | 0.8700 | 0.6900 | 0.7200 | 0.3106 | 484.5860 | 1302.4897 | 0.2565 | 110.0500 |
| D5_ORACLE_ANSWER_TERMINAL_RENDER_PROBE | 500 | 0.0782 | 0.0020 | 0.9360 | 0.9360 | 0.8330 | 0.3613 | 480.7580 | 1300.1885 | 0.2490 | 90.1620 |

## 2wikimultihopqa D0 Vs D2 Rendered QA
| variant | n | F1 | EM | ans pool | ans ctx | rendered recall | context F1 | ctx tok | retrieval ms | generation ms | pool size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_B2_PRODUCTION_REPLAY | 500 | 0.0811 | 0.0020 | 0.6700 | 0.5060 | 0.6385 | 0.2906 | 372.0160 | 1343.2133 | 0.2046 | 79.8620 |
| D2_RENDER_PROBE | 500 | 0.0818 | 0.0020 | 0.7120 | 0.4920 | 0.6155 | 0.2830 | 398.8280 | 1336.9696 | 0.2093 | 108.5140 |
| D5_ORACLE_ANSWER_TERMINAL_RENDER_PROBE | 500 | 0.0817 | 0.0020 | 0.8240 | 0.7980 | 0.7140 | 0.3267 | 389.6220 | 1334.4272 | 0.2011 | 87.4440 |

## Pool-To-Render And Render-To-QA Transfer
| dataset | n | delta F1 | delta ans pool | delta ans ctx | delta recall | token ratio | retrieval ratio | pool->render | render->QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2wikimultihopqa | 500 | 0.0007 | 0.0420 | -0.0140 | -0.0230 | 1.0721 | 0.9954 | 0.3333 | 0.0000 |
| hotpotqa | 500 | 0.0007 | 0.0380 | -0.0400 | -0.0570 | 1.0086 | 0.9931 | 0.6842 | 0.0000 |

## Transfer Category Distribution
| dataset | T0_NO_POOL_GAIN | T1_POOL_GAIN_NOT_RENDERED | T2_POOL_GAIN_RENDERED_NOT_QA | T3_POOL_GAIN_RENDERED_QA_IMPROVED | T4_POOL_GAIN_RENDERED_QA_REGRESSED | T5_NO_POOL_GAIN_BUT_QA_CHANGED | T6_CONTEXT_TOKEN_BLOWUP | T7_ANSWER_RENDERED_LATE | T8_WRONG_ENTITY_AFTER_D2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2wikimultihopqa | 207 | 9 | 0 | 0 | 0 | 5 | 176 | 35 | 68 |
| hotpotqa | 233 | 5 | 0 | 0 | 1 | 25 | 46 | 93 | 97 |

## Answer Position And Token Growth
- 2wikimultihopqa: context token ratio `1.0721`, context blowup rate `0.3520`, pool-gain-not-rendered rate `0.0180`.
- hotpotqa: context token ratio `1.0086`, context blowup rate `0.0920`, pool-gain-not-rendered rate `0.0100`.

## Wrong-Entity/Context-Use After D2
- 2wikimultihopqa: rendered-but-wrong-entity rate `0.1360`.
- hotpotqa: rendered-but-wrong-entity rate `0.1940`.

## Oracle Answer-Terminal Upper Bound
- 2wikimultihopqa: D5 oracle F1 `0.0817`, D2 fraction of oracle F1 gain `1.0529`, D2 fraction of oracle answer-context gain `-0.0479`.
- hotpotqa: D5 oracle F1 `0.0782`, D2 fraction of oracle F1 gain `0.1874`, D2 fraction of oracle answer-context gain `-0.1942`.

## Aggregate Baseline Context
Aggregate reference only; no paired superiority/inferiority is claimed.

### hotpotqa
| method | F1 | avg ctx tokens | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2172 | 749.4660 | 36.0486 | 108.3791 |
| Dense RAG | 0.3136 | 657.5840 | 34.3056 | 105.2264 |
| RAPTOR | 0.1502 | 3268.3800 | 72.3800 | 247.2400 |
| HippoRAG2 | 0.3126 | 668.1370 | 902.0300 | 973.5343 |
| LightRAG | 0.3229 | 640.9500 | 293.9200 | 372.6700 |
| ACE-RAG | 0.3791 | 458.1940 | 447.1669 | 539.1000 |

### 2wikimultihopqa
| method | F1 | avg ctx tokens | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.0421 | 1111.1500 | 22.9128 | 109.5828 |
| Dense RAG | 0.0806 | 793.8530 | 31.4980 | 107.2420 |
| RAPTOR | 0.0752 | 3097.5600 | 70.8400 | 238.0400 |
| HippoRAG2 | 0.0890 | 845.2790 | 705.7783 | 781.9162 |
| LightRAG | 0.0953 | 783.9900 | 298.9900 | 373.3300 |
| ACE-RAG | 0.1428 | 462.1300 | 254.7859 | 341.9000 |

## Shared Vs Dataset-Specific D2 Transfer Signal
- QA improves or ties on primary datasets: `True`.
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
