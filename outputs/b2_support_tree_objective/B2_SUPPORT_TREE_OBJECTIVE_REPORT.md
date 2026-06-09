# B2 Support-Tree Objective Diagnostic Report

- Branch: `diagnose-b2-support-tree-objective`
- Commit: `fd72cca`
- Prompt: `common_qa` / `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Decision: `SUPPORT_TREE_OBJECTIVE_SIGNAL_DIAGNOSED`
- Recommended unified next diagnostic: `DIAGNOSE_D2_RENDERING_AS_FEATURE`

## Current Method State

Default remains `current_renderer`. B2 remains opt-in as `tree_shell1_semantic_query_order`.
Production B2 retrieval, terminals, candidate pool, rendering order, prompt, generator, evaluator, and context budget were not changed.

## Goal And Non-Goals

This diagnostic tests whether support-tree distance objective `Psi_q` is better aligned with answer-carrier inclusion than the PAMAE medoid objective `Phi_q`. It does not adopt D2, does not render D2 as a method, and does not introduce a terminal rule.

## Fixed B2/Prompt Invariants

- B2 candidate pool remains `T_q union S1` for production B2.
- D2 and D5 are diagnostic terminal sets only.
- `common_qa` prompt hash matched the expected value in generated traces.
- Baseline context is `aggregate_reference_only`.

## Objective Definitions

`Phi_q(Theta)=sum_u rho_q(u) min_theta D_q(u, theta)` is the PAMAE medoid coverage objective over the hybrid graph/semantic distance.
`Psi_q(Theta)=sum_u rho_q(u) d_G(u, T_q(Theta))`, where `T_q(Theta)=SPClosure(A_q union Theta)`, is a report-only support-tree distance diagnostic.

## Terminal Definitions

- D0: current terminals `Theta_refined`.
- D2: one residual support-tree coverage representative chosen by minimum diagnostic `Psi_q`, tie-broken by higher `rho_q`, smaller distance to current `T_q`, then chunk id.
- D5_ORACLE: answer-containing active/projected chunk as oracle terminal upper bound.

## hotpotqa Objective Alignment
| variant | n | ans Tq | ans S1 | ans pool | gold pool | mean Phi | mean Psi | Phi delta | Psi delta | pool ratio | gain/candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 500 | 0.5260 | 0.5240 | 0.8320 | 0.9860 | 0.7344 | 1.5634 | 0.0000 | 0.0000 | 1.0000 | n/a |
| D2 | 500 | 0.5320 | 0.5920 | 0.8700 | 0.9940 | 0.7105 | 1.4828 | -0.0240 | -0.0806 | 1.3570 | 0.0014 |
| D5_ORACLE | 500 | 0.9360 | 0.2960 | 0.9360 | 0.9940 | 0.7226 | 1.5433 | -0.0119 | -0.0201 | 1.0897 | 0.0140 |

## 2wikimultihopqa Objective Alignment
| variant | n | ans Tq | ans S1 | ans pool | gold pool | mean Phi | mean Psi | Phi delta | Psi delta | pool ratio | gain/candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 500 | 0.4080 | 0.3260 | 0.6700 | 0.9780 | 0.7380 | 1.5591 | 0.0000 | 0.0000 | 1.0000 | n/a |
| D2 | 500 | 0.4160 | 0.3680 | 0.7120 | 0.9880 | 0.7133 | 1.4793 | -0.0247 | -0.0799 | 1.3805 | 0.0015 |
| D5_ORACLE | 500 | 0.8240 | 0.1860 | 0.8240 | 0.9880 | 0.7276 | 1.5410 | -0.0104 | -0.0181 | 1.0978 | 0.0203 |

## Phi/Psi Alignment Summary
| dataset | corr -Phi/pool | corr -Psi/pool | corr Psi gain/pool gain | corr Psi gain/pool growth | Psi better aligned |
| --- | ---: | ---: | ---: | ---: | --- |
| 2wikimultihopqa | 0.0297 | 0.0312 | 0.1172 | -0.2320 | `True` |
| hotpotqa | -0.0451 | -0.0327 | 0.2123 | -0.3015 | `True` |

## Psi Bin Analysis
| dataset | Psi bin | n | mean Psi | answer pool rate | mean B2 F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2wikimultihopqa | low | 167 | 1.3731 | 0.6766 | 0.0611 |
| 2wikimultihopqa | medium | 166 | 1.6065 | 0.6566 | 0.0894 |
| 2wikimultihopqa | high | 167 | 1.6981 | 0.6766 | 0.0928 |
| hotpotqa | low | 167 | 1.4126 | 0.8503 | 0.0813 |
| hotpotqa | medium | 166 | 1.6036 | 0.8072 | 0.0676 |
| hotpotqa | high | 167 | 1.6744 | 0.8383 | 0.0740 |

## D2 Terminal Role Analysis
| dataset | D2 role | count |
| --- | --- | ---: |
| hotpotqa | `D2_ROLE_NO_CLEAR_ROLE` | 151 |
| hotpotqa | `D2_ROLE_SEMANTICALLY_NEAR_MISSED_CARRIER` | 1 |
| hotpotqa | `D2_ROLE_UNCOVERED_ACTIVE_MASS` | 348 |
| 2wikimultihopqa | `D2_ROLE_NO_CLEAR_ROLE` | 127 |
| 2wikimultihopqa | `D2_ROLE_SAME_SOURCE_AS_MISSED_CARRIER` | 1 |
| 2wikimultihopqa | `D2_ROLE_SEMANTICALLY_NEAR_MISSED_CARRIER` | 3 |
| 2wikimultihopqa | `D2_ROLE_UNCOVERED_ACTIVE_MASS` | 369 |

## Answer/Gold Tq/S1/Pool Recovery
- hotpotqa: D0 answer pool 0.8320; D2 0.8700; D5 oracle 0.9360.
- 2wikimultihopqa: D0 answer pool 0.6700; D2 0.7120; D5 oracle 0.8240.

## Candidate Pool Growth
- hotpotqa: D2 pool growth ratio 1.3570; mean pool delta 27.29.
- 2wikimultihopqa: D2 pool growth ratio 1.3805; mean pool delta 28.65.

## Oracle Terminal Upper Bound
- D2 answer-pool gain: 0.0400; oracle gain: 0.1290; D2 fraction of oracle gain recovered: 0.3191.

## Shared Vs Dataset-Local Signals
- D2 reduces `Psi_q` on primary datasets: `True`.
- D2 improves answer-pool inclusion on primary datasets: `True`.
- D2 candidate-pool growth controlled on primary datasets: `True`.
- Diagnosis may note different magnitudes by dataset, but any follow-up must use one dataset-agnostic trigger or mechanism.

## Aggregate Baseline Context
These values are aggregate references only, not paired comparisons with this diagnostic sample.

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

## Recommended Unified Next Diagnostic

`DIAGNOSE_D2_RENDERING_AS_FEATURE`

No terminal rule was adopted. D2 must be validated in a separate normal rendering/QA diagnostic before it can be considered as any feature flag.

## Why No Terminal Rule Was Adopted

D2 is a diagnostic terminal proposal that changes the terminal set used to build `T_q`. This round measured objective alignment and carrier inclusion only; it did not evaluate production rendering, QA gates, or default safety for a terminal-set change.

## Local-Minimum Guard

- Did we change retrieval? `No`.
- Did we change B2? `No`.
- Did we change prompt? `No`.
- Did we add a production terminal rule? `No`.
- Did we render D2 as a method? `No`.
- Did D2 avoid answer/gold leakage? `Yes`.
- Did D2 reduce Psi_q on both datasets? `True`.
- Did D2 improve answer-pool inclusion on both datasets? `True`.
- Did D2 avoid uncontrolled candidate pool growth? `True`.
- Did we avoid dataset-specific improvement recommendations? `Yes`.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? `Yes`.

Final decision: `SUPPORT_TREE_OBJECTIVE_SIGNAL_DIAGNOSED`
