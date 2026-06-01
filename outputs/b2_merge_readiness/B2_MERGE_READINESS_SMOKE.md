# B2 Merge Readiness Smoke

- Branch: `prepare-b2-mainline-merge`
- Base commit for this smoke: `8906f02`
- Purpose: merge-safety smoke only, not a new research claim.
- Input source: compact processed `examples_100.jsonl` files for 50-query checks.
- Prompt hash: `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Note: exact prior-production context equivalence was already verified on the original generated validation inputs in `outputs/b2_integration/B2_MAINLINE_INTEGRATION_REPORT.md`. The generated large input artifacts are intentionally excluded from this merge-prep branch, so this compact-input smoke checks operability, prompt/cache validation, and current-vs-B2 gates rather than prior-trace identity.

## 2Wiki 50

| variant | QA F1 | answer_in_context | rendered_recall | context_f1 | avg_tokens | retrieval_ms | prompt_ok | score_mixing | oracle_leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0610 | 0.4000 | 0.5700 | 0.2683 | 351.04 | 837.06 | true | false | 0 |
| tree_shell1_semantic_query_order | 0.0610 | 0.4600 | 0.6350 | 0.2979 | 371.94 | 866.86 | true | false | 0 |

- B2/current retrieval time ratio: `1.0356`
- B2 embedding missing rate: `0.0`
- B2 query embedding cache hit rate: `1.0`
- B2 semantic ordering mean time: `0.4522 ms`
- Gate result: pass for prompt, cache, score-mixing, oracle-leakage, answer coverage, rendered recall, context F1, token, and time checks.

## Hotpot 50

| variant | QA F1 | answer_in_context | rendered_recall | context_f1 | avg_tokens | retrieval_ms | prompt_ok | score_mixing | oracle_leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_renderer | 0.0827 | 0.6000 | 0.7000 | 0.3005 | 483.96 | 678.90 | true | false | 0 |
| tree_shell1_semantic_query_order | 0.0893 | 0.7200 | 0.7900 | 0.3392 | 484.82 | 811.28 | true | false | 0 |

- B2/current retrieval time ratio: `1.1950`
- B2 embedding missing rate: `0.0`
- B2 query embedding cache hit rate: `1.0`
- B2 semantic ordering mean time: `0.4930 ms`
- Gate result: pass for prompt, cache, score-mixing, oracle-leakage, answer coverage, rendered recall, context F1, token, and time checks.

## Smoke Conclusion

The compact 50-query smoke confirms that both `current_renderer` and opt-in B2 run with the fixed `common_qa` prompt, valid local NV-Embed-v2 cache metadata, zero score mixing, and zero oracle leakage. B2 remains within the efficiency gate on both datasets and improves answer-bearing coverage metrics in this smoke.

Final smoke status: `PASS_FOR_MERGE_READINESS`.
