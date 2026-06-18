# Chunk-Grounded Rho Alignment Diagnostic Report

- Branch: `diagnose-chunk-grounded-rho-alignment`
- Commit: `0816012`
- Prompt: `common_qa` / `31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d`
- Decision: `NO_SAFE_RHO_ALIGNMENT_SIGNAL`
- Recommendation: Next diagnostic: inspect why chunk-grounded components do not transfer consistently before changing D_q or graph edges.

## Goal And Non-Goals

This diagnostic tests whether the main bottleneck is `rho_q / D_q` alignment by replacing only the relevance mass input to the existing PAMAE objective. It does not add candidates, change B2 rendering, change the prompt, change the generator/evaluator, or adopt new graph edges.

## Objective Design

`rho_q(u)` is changed only through gold-free relevance modes. For the full chunk-grounded mode:

`S_q(u) = (eps + s_node(q,u))^(1/3) (eps + s_chunk(q,C(u)))^(1/3) (eps + s_local(u,C(u)))^(1/3)`

`rho_q(u)=S_q(u)/sum_v S_q(v)`. The geometric form prevents one component from dominating when the other evidence for a useful carrier is absent.

## Variants

- `current`: existing B2 relevance mass.
- `chunk_text_query`: parent/source chunk text-query relevance only.
- `chunk_entity_salience`: chunk-local query-overlapping entity salience only.
- `chunk_grounded_node`: geometric composition of current node relevance, chunk-query relevance, and local entity salience.

## Graph Indexing Suitability Finding

The current 500-query B2 inputs are chunk-only evidence nodes. The content graph is still used, but it is projected back into chunk-to-chunk edges through text-extracted shared entities and entity-fact bridges. Therefore this diagnostic evaluates chunk-grounded rho alignment first; adding explicit entity/sentence evidence nodes would be a separate graph-indexing redesign, not a small rho change.

## hotpotqa Result Table
| variant | n | F1 | EM | answer ctx | rendered recall | context F1 | ctx tok | retrieval ms | pool size | shell1 | prompt ok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| current | 500 | 0.0743 | 0.0020 | 0.7300 | 0.7770 | 0.3366 | 480.4460 | 865.3624 | 82.7580 | 78.2340 | True |
| chunk_text_query | 500 | 0.0687 | 0.0020 | 0.6160 | 0.6090 | 0.2655 | 492.4340 | 805.2801 | 131.3200 | 125.5980 | True |
| chunk_entity_salience | 500 | 0.0482 | 0.0000 | 0.3300 | 0.3000 | 0.1433 | 501.9240 | 939.7979 | 139.8560 | 134.3900 | True |
| chunk_grounded_node | 500 | 0.0684 | 0.0020 | 0.6040 | 0.6400 | 0.2810 | 490.4600 | 839.6617 | 109.3280 | 103.9280 | True |

## hotpotqa ACE-RAG Common Prompt Replay Context
| ACE-RAG replay | n | F1 | answer in rendered context | support recall | ctx tok | retrieval ms | generation ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACE-RAG top3 common_qa | 1000 | 0.3776 | 0.8230 | 0.9700 | 458.1940 | 447.1669 | 125.6469 |
| ACE-RAG full common_qa | 1000 | 0.4495 | 0.9280 | 0.9700 | 1700.4130 | 447.1669 | 140.4758 |

## hotpotqa Aggregate Reference Baselines
| method | F1 | ctx tok | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2172 | 749.4660 | 36.0486 | 108.3791 |
| Dense RAG | 0.3136 | 657.5840 | 34.3056 | 105.2264 |
| RAPTOR | 0.1502 | 3268.3800 | 72.3800 | 247.2400 |
| HippoRAG2 | 0.3126 | 668.1370 | 902.0300 | 973.5343 |
| LightRAG | 0.3229 | 640.9500 | 293.9200 | 372.6700 |
| ACE-RAG | 0.3791 | 458.1940 | 447.1669 | 539.1000 |

## hotpotqa Graph And Component Audit
- `current`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0605`, parent_self_fallback `0.0000`, chunk_query_nonzero `0.0000`, local_entity_nonzero `0.0000`.
- `chunk_text_query`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0605`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9999`, local_entity_nonzero `0.7846`.
- `chunk_entity_salience`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0605`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9999`, local_entity_nonzero `0.7846`.
- `chunk_grounded_node`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0605`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9999`, local_entity_nonzero `0.7846`.

## 2wikimultihopqa Result Table
| variant | n | F1 | EM | answer ctx | rendered recall | context F1 | ctx tok | retrieval ms | pool size | shell1 | prompt ok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| current | 500 | 0.0811 | 0.0020 | 0.5060 | 0.6385 | 0.2905 | 371.4780 | 1007.7476 | 79.8220 | 75.2720 | True |
| chunk_text_query | 500 | 0.0616 | 0.0040 | 0.2940 | 0.3635 | 0.1674 | 467.6840 | 1099.5335 | 147.7420 | 141.8520 | True |
| chunk_entity_salience | 500 | 0.0558 | 0.0000 | 0.2460 | 0.2610 | 0.1251 | 490.9860 | 1048.4487 | 144.1440 | 138.6340 | True |
| chunk_grounded_node | 500 | 0.0813 | 0.0020 | 0.4700 | 0.6000 | 0.2821 | 442.7620 | 1052.5817 | 112.7680 | 107.3900 | True |

## 2wikimultihopqa ACE-RAG Common Prompt Replay Context
| ACE-RAG replay | n | F1 | answer in rendered context | support recall | ctx tok | retrieval ms | generation ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACE-RAG top3 common_qa | 1000 | 0.1402 | 0.7020 | 0.8812 | 462.1300 | 254.7859 | 117.3596 |
| ACE-RAG full common_qa | 1000 | 0.1771 | 0.8560 | 0.8812 | 1727.2660 | 254.7859 | 139.1661 |

## 2wikimultihopqa Aggregate Reference Baselines
| method | F1 | ctx tok | retrieval ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.0421 | 1111.1500 | 22.9128 | 109.5828 |
| Dense RAG | 0.0806 | 793.8530 | 31.4980 | 107.2420 |
| RAPTOR | 0.0752 | 3097.5600 | 70.8400 | 238.0400 |
| HippoRAG2 | 0.0890 | 845.2790 | 705.7783 | 781.9162 |
| LightRAG | 0.0953 | 783.9900 | 298.9900 | 373.3300 |
| ACE-RAG | 0.1428 | 462.1300 | 254.7859 | 341.9000 |

## 2wikimultihopqa Graph And Component Audit
- `current`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0706`, parent_self_fallback `0.0000`, chunk_query_nonzero `0.0000`, local_entity_nonzero `0.0000`.
- `chunk_text_query`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0706`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9998`, local_entity_nonzero `0.6419`.
- `chunk_entity_salience`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0706`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9998`, local_entity_nonzero `0.6419`.
- `chunk_grounded_node`: graph_source_content_rate `1.0000`, title_metadata_used_rate `0.0000`, projected_nodes `0.0000`, connected_pair_rate `0.0706`, parent_self_fallback `1.0000`, chunk_query_nonzero `0.9998`, local_entity_nonzero `0.6419`.

## Delta Against Current B2
| dataset | variant | ΔF1 | Δanswer ctx | Δrecall | token ratio | retrieval ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hotpotqa | chunk_text_query | -0.0056 | -0.1140 | -0.1680 | 1.0250 | 0.9306 |
| hotpotqa | chunk_entity_salience | -0.0261 | -0.4000 | -0.4770 | 1.0447 | 1.0860 |
| hotpotqa | chunk_grounded_node | -0.0059 | -0.1260 | -0.1370 | 1.0208 | 0.9703 |
| 2wikimultihopqa | chunk_text_query | -0.0194 | -0.2120 | -0.2750 | 1.2590 | 1.0911 |
| 2wikimultihopqa | chunk_entity_salience | -0.0253 | -0.2600 | -0.3775 | 1.3217 | 1.0404 |
| 2wikimultihopqa | chunk_grounded_node | 0.0002 | -0.0360 | -0.0385 | 1.1919 | 1.0445 |

## Interpretation

- If a rho variant improves both datasets on F1, answer-in-context, and rendered recall without token growth, the bottleneck is likely relevance-mass alignment rather than B2 ordering.
- If answer coverage does not improve, parent chunk text/entity salience is not sufficient under the current chunk-only graph projection.
- If only one dataset improves, the signal is dataset-local and should not become a method rule.
- If graph audit shows parent fallback is 1.0, then a true node-to-parent-chunk design requires a future graph indexing branch with explicit entity/sentence nodes.

## Local-Minimum Guard

- Did we add candidates? No.
- Did we change B2 candidate pool or ordering? No.
- Did we change prompt/generator/evaluator? No.
- Did we use answer/gold labels in non-oracle rho? No.
- Did we add graph edges as a method? No.
- Did we compare ACE-RAG only under common prompt context and avoid paired superiority claims? Yes.

Final decision: `NO_SAFE_RHO_ALIGNMENT_SIGNAL`
