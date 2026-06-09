# B2 Terminal Set Redesign Diagnostic Report

- Branch: `diagnose-b2-terminal-set-redesign`
- Commit: `8967bb6`
- Prompt: `common_qa` / `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Decision: `TERMINAL_SET_SIGNAL_DIAGNOSED`
- Recommended unified next diagnostic: `DIAGNOSE_SUPPORT_TREE_OBJECTIVE`

## Current Method State

Default remains `current_renderer`. B2 remains opt-in as `tree_shell1_semantic_query_order` with the fixed graph-defined pool `T_q union S1`.

## Goal And Non-Goals

This report audits whether alternative diagnostic terminal sets improve answer/gold inclusion in the support tree or shell-1. It does not render D1-D5 as methods, does not change B2, and does not adopt a terminal rule.

## Fixed B2/Prompt Invariants

- Retrieval, B2 candidate pool, B2 order, prompt, generator, evaluator, and context budget were not changed.
- D1-D4 are non-gold terminal proposals. D5 uses answer strings only as an oracle upper bound.
- Baseline comparison is `aggregate_reference_only`.

## Diagnostic Objective

`Psi_q(T) = sum_u rho_q(u) d_G(u, T_q(T))`, where `T_q(T)=SPClosure(A_q union T)`. This is report-only and not a replacement retrieval objective.

## Terminal Variants

- D0: current terminals `Theta_refined`.
- D1: one basin high-mass non-medoid representative per selected basin.
- D2: one residual support-tree coverage representative minimizing diagnostic `Psi_q`.
- D3: one basin boundary representative per selected basin.
- D4: one active high-mass uncovered representative.
- D5_ORACLE: answer-containing active/projected chunk as oracle terminal.

## D0 Production Reproduction Check
| dataset | support-tree match | shell1 match |
| --- | ---: | ---: |
| hotpotqa | 1.0000 | 1.0000 |
| 2wikimultihopqa | 1.0000 | 1.0000 |

## hotpotqa Terminal Coverage
| variant | n | ans Tq | ans S1 | ans pool | gold pool | term delta | tree delta | shell delta | pool delta | pool ratio | psi delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 500 | 0.5260 | 0.5240 | 0.8320 | 0.9860 | 0.00 | 0.00 | 0.00 | 0.00 | 1.0000 | 0.0000 |
| D1 | 500 | 0.5780 | 0.5100 | 0.8540 | 0.9880 | 2.06 | 1.39 | 8.06 | 9.45 | 1.1306 | -0.0463 |
| D2 | 500 | 0.5320 | 0.5920 | 0.8700 | 0.9940 | 1.00 | 1.00 | 26.29 | 27.29 | 1.3570 | -0.0806 |
| D3 | 500 | 0.5880 | 0.5120 | 0.8620 | 0.9920 | 2.06 | 2.06 | 12.96 | 15.02 | 1.1973 | -0.0667 |
| D4 | 500 | 0.5460 | 0.5360 | 0.8500 | 0.9920 | 1.00 | 1.00 | 7.04 | 8.04 | 1.1042 | -0.0373 |
| D5_ORACLE | 500 | 0.9360 | 0.2960 | 0.9360 | 0.9940 | 0.72 | 0.58 | 6.82 | 7.40 | 1.0897 | -0.0201 |

Dataset-local runner summary (not the cross-dataset decision):
```json
{
  "best_non_oracle_terminal_variant_by_answer_pool_rate": "D2",
  "best_non_oracle_terminal_variant_by_psi_delta": "D2",
  "oracle_terminal_upper_bound_gain": 0.10400000000000009
}
```

## 2wikimultihopqa Terminal Coverage
| variant | n | ans Tq | ans S1 | ans pool | gold pool | term delta | tree delta | shell delta | pool delta | pool ratio | psi delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 500 | 0.4080 | 0.3260 | 0.6700 | 0.9780 | 0.00 | 0.00 | 0.00 | 0.00 | 1.0000 | 0.0000 |
| D1 | 500 | 0.4380 | 0.3220 | 0.6880 | 0.9820 | 1.99 | 1.33 | 5.77 | 7.10 | 1.0983 | -0.0408 |
| D2 | 500 | 0.4160 | 0.3680 | 0.7120 | 0.9880 | 1.00 | 1.00 | 27.65 | 28.65 | 1.3805 | -0.0799 |
| D3 | 500 | 0.4420 | 0.3320 | 0.7000 | 0.9840 | 1.99 | 1.98 | 8.88 | 10.86 | 1.1469 | -0.0565 |
| D4 | 500 | 0.4280 | 0.3340 | 0.6920 | 0.9820 | 1.00 | 1.00 | 5.19 | 6.18 | 1.0845 | -0.0331 |
| D5_ORACLE | 500 | 0.8240 | 0.1860 | 0.8240 | 0.9880 | 0.62 | 0.46 | 7.12 | 7.58 | 1.0978 | -0.0181 |

Dataset-local runner summary (not the cross-dataset decision):
```json
{
  "best_non_oracle_terminal_variant_by_answer_pool_rate": "D2",
  "best_non_oracle_terminal_variant_by_psi_delta": "D2",
  "oracle_terminal_upper_bound_gain": 0.15399999999999991
}
```

## Answer/Gold Recovery Analysis
- 2wikimultihopqa: D0 answer pool rate 0.6700; best non-oracle by answer pool `D2`.
- hotpotqa: D0 answer pool rate 0.8320; best non-oracle by answer pool `D2`.

## Candidate Pool Growth
- 2wikimultihopqa: maximum diagnostic pool growth ratio 1.3805.
- hotpotqa: maximum diagnostic pool growth ratio 1.3570.

## Psi Reduction
- 2wikimultihopqa: best non-oracle by `Psi_q` delta `D2`.
- hotpotqa: best non-oracle by `Psi_q` delta `D2`.

## Oracle Upper Bound
- 2wikimultihopqa: oracle terminal mean answer-pool gain 0.1540.
- hotpotqa: oracle terminal mean answer-pool gain 0.1040.

## Shared Vs Dataset-Specific Terminal Signals
- Shared non-oracle answer-pool improvement variants: `['D1', 'D2', 'D3', 'D4']`.
- `D2` is the strongest shared signal when it improves both answer-pool coverage and diagnostic `Psi_q` with controlled pool growth.
- Diagnosis can be dataset-specific, but any future improvement must use one dataset-agnostic terminal condition.

## Aggregate Baseline Context
These values are aggregate references only, not paired terminal-diagnostic comparisons.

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

`DIAGNOSE_SUPPORT_TREE_OBJECTIVE`

No production terminal rule was adopted. A follow-up must validate any candidate terminal idea with normal B2 rendering and QA before it can be considered as a feature flag.

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2? No.
- Did we change prompt? No.
- Did we add a production terminal rule? No.
- Did we render terminal variants as a method? No.
- Did we use answer/gold outside oracle diagnostics? No; D5 is oracle-only.
- Did non-oracle variants avoid answer/gold leakage? Yes.
- Did we avoid dataset-specific improvement rules? Yes.
- Did we control candidate pool growth? Reported explicitly; no growth was adopted as a method.
- Did we avoid claiming strict baseline superiority without paired protocol equivalence? Yes.

Final decision: `TERMINAL_SET_SIGNAL_DIAGNOSED`
