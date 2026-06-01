# B2 Oracle Gap Common Prompt Report

- Branch: `diagnose-b2-oracle-gap-common-prompt`
- Commit: `fd57368`
- Final label: `PROTOCOL_MISMATCH_STOP`
- Mainline recheck: `origin/main` remains at `1622cf2` and does not contain B2 feature-flag files.
- B2 merge prerequisite: no GitHub PR was found for `prepare-b2-mainline-merge`; an attempt to create it with the GitHub app failed with `403 Resource not accessible by integration`.
- Manual PR URL: `https://github.com/Ojung-ii/PAMAE-RAG/pull/new/prepare-b2-mainline-merge`

## Goal And Non-Goals

Goal: calibrate merged B2 against the Common Prompt Native baseline table and decompose the remaining answer-containing oracle gap.

Non-goals: no retrieval changes, no B2 changes, no prompt changes, no score mixing, no answer/gold use outside oracle diagnostics.

## Common Prompt Native Baseline Reference

- Protocol: `common_prompt_native`
- Prompt: `common_qa`
- Source: `user_provided_table`
- Numeric values available: `False`
- Missing-value note: The Common Prompt Native numeric baseline table was referenced by the task, but the actual values were not present in the repository or in the available prompt text for this turn. Rows below preserve the required dataset/method coverage and schema with null metric values; they must be filled from the user-provided table before aggregate baseline deltas can be claimed.

| dataset | BM25 | Dense RAG | RAPTOR | HippoRAG2 | LightRAG | ACE-RAG |
| --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | n/a | n/a | n/a | n/a | n/a | n/a |
| 2wikimultihopqa | n/a | n/a | n/a | n/a | n/a | n/a |
| musique | n/a | n/a | n/a | n/a | n/a | n/a |
| popqa | n/a | n/a | n/a | n/a | n/a | n/a |

## Protocol Equivalence Audit

| dataset | prompt | generator | evaluator | split | count | order | token count | ret time | gen time | SF metric | B2 on main | aggregate-only | values | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | False | False | False | False | True | False | False | False | False | False | False | True | False | B2 feature-flag implementation is not present on the checked mainline branch; Common Prompt Native numeric baseline values are unavailable; no run metrics with common_qa prompt hash were provided |
| 2wikimultihopqa | False | False | False | False | True | False | False | False | False | False | False | True | False | B2 feature-flag implementation is not present on the checked mainline branch; Common Prompt Native numeric baseline values are unavailable; no run metrics with common_qa prompt hash were provided |
| musique | False | False | False | False | True | False | False | False | False | False | False | True | False | B2 feature-flag implementation is not present on the checked mainline branch; Common Prompt Native numeric baseline values are unavailable; no run metrics with common_qa prompt hash were provided |
| popqa | False | False | False | False | True | False | False | False | False | False | False | True | False | B2 feature-flag implementation is not present on the checked mainline branch; Common Prompt Native numeric baseline values are unavailable; no run metrics with common_qa prompt hash were provided |

## Run Availability

| dataset | status | reason |
| --- | --- | --- |
| hotpotqa | unavailable | B2 feature-flag config is not present on the checked mainline branch |
| 2wikimultihopqa | unavailable | B2 feature-flag config is not present on the checked mainline branch |
| musique | missing | no availability file |
| popqa | missing | no availability file |

## Current Renderer, B2, And Oracle Results

No current/B2/oracle result table can be produced from this branch state because the checked `main` branch does not contain the B2 feature-flag runtime. No retrieval method was reconstructed in this diagnostic branch.

## Oracle Gap And Candidate Pool Decomposition

Candidate coverage, rendering/order, and context-use/generator-failure decomposition are unavailable until B2 run artifacts and oracle variants are generated under the fixed `common_qa` protocol.

## Baseline Comparison

The Common Prompt Native reference is aggregate-only and its numeric values are unavailable in this workspace. Therefore B2 superiority or inferiority versus BM25, Dense RAG, RAPTOR, HippoRAG2, LightRAG, or ACE-RAG is not claimed.

## Dataset-Wise Bottleneck Classification

| dataset | primary_class |
| --- | --- |
| hotpotqa | PROTOCOL_MISMATCH |
| 2wikimultihopqa | PROTOCOL_MISMATCH |
| musique | PROTOCOL_MISMATCH |
| popqa | PROTOCOL_MISMATCH |

## Recommended Next Experiment

First merge or check out the B2 feature-flag implementation on `main`, then re-run this diagnostic with the actual Common Prompt Native numeric baseline table. The already-pushed B2 branch is `prepare-b2-mainline-merge`, and the manual PR URL is `https://github.com/Ojung-ii/PAMAE-RAG/pull/new/prepare-b2-mainline-merge`. Only after B2 is present on mainline should candidate-pool, rendering/order, and generator/context-use gaps be interpreted.

## Local-Minimum Guard

- Did we change retrieval? No.
- Did we change B2? No; B2 was unavailable on checked mainline and was not reconstructed here.
- Did we change prompt? No.
- Did we use answer/gold outside oracle diagnostics? No oracle retrieval was run.
- Did we compare only under verified protocol? Yes; protocol was not verified, so no baseline superiority/inferiority is claimed.
- Did we distinguish candidate gap from rendering gap? Not yet; required B2/oracle artifacts are unavailable.
- Did we avoid claiming baseline superiority without paired protocol equivalence? Yes.

Final decision: `PROTOCOL_MISMATCH_STOP`.
