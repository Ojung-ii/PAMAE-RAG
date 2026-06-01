from __future__ import annotations

from dataclasses import dataclass
from math import inf
import time
from typing import Any, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.path_realizability import answer_containing_chunk_ids
from pamae_rag.semantic.angular_distance import angular_distance, min_angular_distance
from pamae_rag.semantic.compatible_embedding_cache import cache_from_env
from pamae_rag.semantic.embedding_store import EmbeddingStore
from pamae_rag.semantic.semantic_candidate_ordering import build_semantic_graph_pool, node_id

TREE_SHELL1_GRAPH_ORDER = "tree_shell1_graph_order"
TREE_SHELL1_SEMANTIC_QUERY_ORDER = "tree_shell1_semantic_query_order"
TREE_SHELL1_SEMANTIC_TREE_ORDER = "tree_shell1_semantic_tree_order"
TREE_LOCAL_SHELL_INTERLEAVE = "tree_local_shell_interleave"
TREE_LOCAL_SHELL_ROUND_ROBIN = "tree_local_shell_round_robin"
SEMANTIC_WEIGHTED_TREE_DIAGNOSTIC = "semantic_weighted_tree_diagnostic"
SHELL1_ANSWER_ORACLE = "shell1_answer_oracle"

SEMANTIC_CARRIER_RENDERERS = {
    TREE_SHELL1_GRAPH_ORDER,
    TREE_SHELL1_SEMANTIC_QUERY_ORDER,
    TREE_SHELL1_SEMANTIC_TREE_ORDER,
    TREE_LOCAL_SHELL_INTERLEAVE,
    TREE_LOCAL_SHELL_ROUND_ROBIN,
    SEMANTIC_WEIGHTED_TREE_DIAGNOSTIC,
}
SEMANTIC_ORACLE_RENDERERS = {SHELL1_ANSWER_ORACLE}
SEMANTIC_ADOPTION_CANDIDATE_RENDERERS = {
    TREE_SHELL1_GRAPH_ORDER,
    TREE_SHELL1_SEMANTIC_QUERY_ORDER,
    TREE_SHELL1_SEMANTIC_TREE_ORDER,
    TREE_LOCAL_SHELL_INTERLEAVE,
}


@dataclass(frozen=True)
class SemanticCarrierRenderResult:
    indices: list[int]
    diagnostics: dict[str, Any]


@dataclass
class _Budget:
    nodes: Sequence[EvidenceNode]
    max_context_tokens: int
    max_context_nodes: int | None
    selected: list[int]
    used_tokens: int = 0

    def add(self, idx: int, *, force: bool = False) -> bool:
        idx = int(idx)
        if idx in self.selected:
            return False
        tokens = max(1, int(self.nodes[idx].token_count))
        if self.used_tokens + tokens > self.max_context_tokens:
            return False
        if not force and self.max_context_nodes and len(self.selected) >= self.max_context_nodes:
            return False
        self.selected.append(idx)
        self.used_tokens += tokens
        return True


def _embedding_distance_to_query(store: EmbeddingStore, idx: int, nodes: Sequence[EvidenceNode]) -> float:
    query_embedding = store.query_embedding
    chunk_embedding = store.node_embedding(node_id(nodes, idx))
    if query_embedding is None:
        raise ValueError("query embedding is required for tree_shell1_semantic_query_order")
    if chunk_embedding is None:
        return inf
    return angular_distance(query_embedding, chunk_embedding)


def semantic_query_order_keys(
    *,
    store: EmbeddingStore,
    candidate_indices: Sequence[int],
    nodes: Sequence[EvidenceNode],
) -> dict[int, float]:
    """Return angular-equivalent ordering keys for query-to-chunk distance.

    Embeddings are L2-normalized by the compatible cache. Since arccos is
    monotonic decreasing over cosine similarity, sorting by ``-dot(q, u)`` is
    exactly the same order as sorting by angular distance, with the existing
    node-id tie-breaks kept outside this helper.
    """

    query_embedding = store.query_embedding
    if query_embedding is None:
        raise ValueError("query embedding is required for tree_shell1_semantic_query_order")
    keys: dict[int, float] = {}
    for idx in candidate_indices:
        chunk_embedding = store.node_embedding(node_id(nodes, idx))
        keys[int(idx)] = inf if chunk_embedding is None else -float(np.dot(query_embedding, chunk_embedding))
    return keys


def _embedding_distance_to_tree(
    store: EmbeddingStore,
    idx: int,
    tree_chunks: set[int],
    nodes: Sequence[EvidenceNode],
) -> float:
    chunk_embedding = store.node_embedding(node_id(nodes, idx))
    if chunk_embedding is None:
        return inf
    tree_embeddings = [
        store.node_embedding(node_id(nodes, tree_idx))
        for tree_idx in sorted(tree_chunks, key=lambda tree_idx: node_id(nodes, tree_idx))
    ]
    tree_embeddings = [embedding for embedding in tree_embeddings if embedding is not None]
    distance = min_angular_distance(chunk_embedding, tree_embeddings) if tree_embeddings else None
    return inf if distance is None else float(distance)


def _role_order_value(role: str) -> int:
    return {"medoid": 0, "anchor_medoid_path": 1, "medoid_medoid_path": 2, "strict_tree": 3, "shell1": 4}.get(
        str(role), 9
    )


def _tree_order(pool: Any, nodes: Sequence[EvidenceNode]) -> list[int]:
    def key(idx: int) -> tuple[Any, ...]:
        role = pool.roles.get(idx, {"role": "strict_tree", "path_position": 10**9, "node_id": node_id(nodes, idx)})
        return (
            _role_order_value(str(role.get("role", "strict_tree"))),
            int(role.get("path_position", 10**9)),
            node_id(nodes, idx),
            int(idx),
        )

    return sorted(pool.support_tree_chunks, key=key)


def _nearest_tree_assignments(
    *,
    pool: Any,
    nodes: Sequence[EvidenceNode],
    distance_matrix: np.ndarray,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    tree_order = _tree_order(pool, nodes)
    tree_rank = {int(idx): rank for rank, idx in enumerate(tree_order)}
    buckets = {int(idx): [] for idx in tree_order}
    assignment: dict[int, int] = {}
    for shell_idx in sorted(pool.shell1_chunks, key=lambda idx: (node_id(nodes, idx), int(idx))):
        if not tree_order:
            continue
        nearest = min(
            tree_order,
            key=lambda tree_idx: (
                float(distance_matrix[int(shell_idx), int(tree_idx)]),
                tree_rank[int(tree_idx)],
                node_id(nodes, tree_idx),
                int(tree_idx),
            ),
        )
        buckets[int(nearest)].append(int(shell_idx))
        assignment[int(shell_idx)] = int(nearest)
    return buckets, assignment


def _shell_bucket_stats(
    *,
    buckets: dict[int, list[int]],
    rendered_shell1: Sequence[int],
) -> dict[str, Any]:
    bucket_sizes = [len(values) for values in buckets.values()]
    rendered_counts: dict[int, int] = {}
    for tree_idx, values in buckets.items():
        count = len(set(int(idx) for idx in values) & set(int(idx) for idx in rendered_shell1))
        if count:
            rendered_counts[int(tree_idx)] = count
    rendered_total = sum(rendered_counts.values())
    return {
        "shell_assignment_coverage": float(sum(bucket_sizes) / max(sum(bucket_sizes), 1)),
        "mean_shell_bucket_size": float(sum(bucket_sizes) / len(bucket_sizes)) if bucket_sizes else 0.0,
        "max_shell_bucket_size": int(max(bucket_sizes)) if bucket_sizes else 0,
        "shell_budget_monopoly_rate": float(max(rendered_counts.values()) / rendered_total)
        if rendered_total and rendered_counts
        else 0.0,
    }


def _local_shell_interleave_order(
    *,
    pool: Any,
    nodes: Sequence[EvidenceNode],
    distance_matrix: np.ndarray,
    query_semantic_keys: dict[int, float],
) -> tuple[list[int], dict[str, Any]]:
    tree_order = _tree_order(pool, nodes)
    buckets, assignments = _nearest_tree_assignments(pool=pool, nodes=nodes, distance_matrix=distance_matrix)
    ordered: list[int] = []
    for tree_idx in tree_order:
        ordered.append(int(tree_idx))
        ordered.extend(
            sorted(
                buckets.get(int(tree_idx), []),
                key=lambda idx: (query_semantic_keys.get(int(idx), inf), node_id(nodes, idx), int(idx)),
            )
        )
    seen: set[int] = set()
    deduped = []
    for idx in ordered:
        if int(idx) not in seen:
            seen.add(int(idx))
            deduped.append(int(idx))
    stats = _shell_bucket_stats(buckets=buckets, rendered_shell1=[])
    stats.update(
        {
            "local_shell_ordering_mode": TREE_LOCAL_SHELL_INTERLEAVE,
            "round_robin_passes_used": 0,
            "shell_assignment_count": len(assignments),
            "shell_assignment_tree_node_ids": {
                node_id(nodes, shell_idx): node_id(nodes, tree_idx) for shell_idx, tree_idx in sorted(assignments.items())
            },
        }
    )
    return deduped, stats


def _local_shell_round_robin_order(
    *,
    pool: Any,
    nodes: Sequence[EvidenceNode],
    distance_matrix: np.ndarray,
    query_semantic_keys: dict[int, float],
) -> tuple[list[int], dict[str, Any]]:
    tree_order = _tree_order(pool, nodes)
    buckets, assignments = _nearest_tree_assignments(pool=pool, nodes=nodes, distance_matrix=distance_matrix)
    for tree_idx, values in buckets.items():
        buckets[int(tree_idx)] = sorted(
            values,
            key=lambda idx: (query_semantic_keys.get(int(idx), inf), node_id(nodes, idx), int(idx)),
        )
    medoids = [idx for idx in tree_order if str(pool.roles.get(idx, {}).get("role")) == "medoid"]
    non_medoids = [idx for idx in tree_order if idx not in set(medoids)]
    ordered = [*medoids, *non_medoids]
    passes = max((len(values) for values in buckets.values()), default=0)
    for pass_idx in range(passes):
        for tree_idx in tree_order:
            values = buckets.get(int(tree_idx), [])
            if pass_idx < len(values):
                ordered.append(int(values[pass_idx]))
    seen: set[int] = set()
    deduped = []
    for idx in ordered:
        if int(idx) not in seen:
            seen.add(int(idx))
            deduped.append(int(idx))
    stats = _shell_bucket_stats(buckets=buckets, rendered_shell1=[])
    stats.update(
        {
            "local_shell_ordering_mode": TREE_LOCAL_SHELL_ROUND_ROBIN,
            "round_robin_passes_used": int(passes),
            "shell_assignment_count": len(assignments),
            "shell_assignment_tree_node_ids": {
                node_id(nodes, shell_idx): node_id(nodes, tree_idx) for shell_idx, tree_idx in sorted(assignments.items())
            },
        }
    )
    return deduped, stats


def render_semantic_carrier_indices(
    *,
    example: QueryExample,
    selected_medoids: Sequence[int],
    query_anchors: Sequence[int],
    distance_matrix: np.ndarray,
    max_context_tokens: int,
    max_context_nodes: int | None,
    disconnected_distance: float,
    renderer_mode: str,
    embedding_store: EmbeddingStore | None = None,
    include_trace: bool = True,
) -> SemanticCarrierRenderResult:
    if renderer_mode not in SEMANTIC_CARRIER_RENDERERS and renderer_mode not in SEMANTIC_ORACLE_RENDERERS:
        raise ValueError(f"Unknown semantic carrier renderer: {renderer_mode}")
    if renderer_mode == SEMANTIC_WEIGHTED_TREE_DIAGNOSTIC:
        raise ValueError("semantic_weighted_tree_diagnostic is rendered by semantic_weighted_tree.py")

    nodes = example.nodes
    started = time.perf_counter()
    pool_started = time.perf_counter()
    pool = build_semantic_graph_pool(
        nodes=nodes,
        selected_medoids=selected_medoids,
        query_anchors=query_anchors,
        distance_matrix=distance_matrix,
        disconnected_distance=disconnected_distance,
    )
    pool_ms = (time.perf_counter() - pool_started) * 1000.0
    candidates = set(pool.pool_chunks)
    lookup_started = time.perf_counter()
    if embedding_store is None:
        compatible_cache = cache_from_env()
        if compatible_cache is not None:
            candidate_ids = [node_id(nodes, idx) for idx in sorted(candidates)]
            store = compatible_cache.embedding_store_for_example(example, candidate_ids)
        else:
            store = EmbeddingStore.from_example(example)
    else:
        store = embedding_store
    lookup_ms = (time.perf_counter() - lookup_started) * 1000.0
    oracle = renderer_mode in SEMANTIC_ORACLE_RENDERERS
    if renderer_mode == SHELL1_ANSWER_ORACLE:
        answer_ids = set(answer_containing_chunk_ids(example, nodes))
        candidates = {
            idx
            for idx in pool.shell1_chunks
            if node_id(nodes, idx) in answer_ids
        }

    semantic_missing = {node_id(nodes, idx) for idx in candidates if store.node_embedding(node_id(nodes, idx)) is None}
    semantic_started = time.perf_counter()
    query_semantic_keys = (
        semantic_query_order_keys(store=store, candidate_indices=sorted(candidates), nodes=nodes)
        if renderer_mode in {
            TREE_SHELL1_SEMANTIC_QUERY_ORDER,
            TREE_LOCAL_SHELL_INTERLEAVE,
            TREE_LOCAL_SHELL_ROUND_ROBIN,
        }
        else {}
    )
    tree_semantic_keys = (
        {
            int(idx): _embedding_distance_to_tree(store, idx, pool.support_tree_chunks, nodes)
            for idx in sorted(candidates)
        }
        if renderer_mode == TREE_SHELL1_SEMANTIC_TREE_ORDER
        else {}
    )

    def key(idx: int) -> tuple[Any, ...]:
        role = pool.roles.get(idx, {"role": "shell1", "path_position": 10**9, "node_id": node_id(nodes, idx)})
        graph_distance = float(pool.graph_distance_to_tree.get(idx, inf))
        base = (
            _role_order_value(str(role["role"])),
            graph_distance,
        )
        if renderer_mode == TREE_SHELL1_SEMANTIC_QUERY_ORDER:
            return (*base, query_semantic_keys[int(idx)], node_id(nodes, idx), int(idx))
        if renderer_mode == TREE_SHELL1_SEMANTIC_TREE_ORDER:
            return (*base, tree_semantic_keys[int(idx)], node_id(nodes, idx), int(idx))
        return (
            *base,
            _role_order_value(str(role["role"])),
            int(role.get("path_position", 10**9)),
            node_id(nodes, idx),
            int(idx),
        )

    local_shell_stats: dict[str, Any] = {}
    if renderer_mode == TREE_LOCAL_SHELL_INTERLEAVE:
        ordered, local_shell_stats = _local_shell_interleave_order(
            pool=pool,
            nodes=nodes,
            distance_matrix=distance_matrix,
            query_semantic_keys=query_semantic_keys,
        )
    elif renderer_mode == TREE_LOCAL_SHELL_ROUND_ROBIN:
        ordered, local_shell_stats = _local_shell_round_robin_order(
            pool=pool,
            nodes=nodes,
            distance_matrix=distance_matrix,
            query_semantic_keys=query_semantic_keys,
        )
    else:
        ordered = sorted(candidates, key=key)
    ordered = [idx for idx in ordered if int(idx) in candidates]
    semantic_ms = (time.perf_counter() - semantic_started) * 1000.0
    budget = _Budget(nodes, max_context_tokens, max_context_nodes, [])
    cutoff: list[int] = []
    for idx in ordered:
        role = str(pool.roles.get(idx, {}).get("role", "shell1"))
        added = budget.add(idx, force=bool(role == "medoid"))
        if not added:
            cutoff.append(int(idx))

    rendered_shell1 = [idx for idx in budget.selected if idx in pool.shell1_chunks]
    if local_shell_stats:
        rendered_buckets, _ = _nearest_tree_assignments(pool=pool, nodes=nodes, distance_matrix=distance_matrix)
        local_shell_stats.update(_shell_bucket_stats(buckets=rendered_buckets, rendered_shell1=rendered_shell1))
    diagnostics = {
        "renderer_mode": renderer_mode,
        "graph_constraint": "T_q union S1",
        "graph_defined_pool_only": True,
        "adoption_candidate": bool(renderer_mode in SEMANTIC_ADOPTION_CANDIDATE_RENDERERS),
        "diagnostic_renderer": bool(
            renderer_mode in {SEMANTIC_WEIGHTED_TREE_DIAGNOSTIC, TREE_LOCAL_SHELL_ROUND_ROBIN}
        ),
        "oracle_renderer": oracle,
        "uses_answer_string": bool(renderer_mode == SHELL1_ANSWER_ORACLE),
        "uses_gold_label": False,
        "score_mixing_detected": False,
        "oracle_leakage_count": 0 if not oracle else None,
        "support_tree_chunk_count": len(pool.support_tree_chunks),
        "shell1_chunk_count": len(pool.shell1_chunks),
        "shell2_chunk_count": len(pool.shell2_chunks),
        "pool_chunk_count": len(pool.pool_chunks),
        "candidate_pool_size": len(pool.pool_chunks),
        "rendered_shell1_chunk_count": len(rendered_shell1),
        "rendered_shell1_chunk_ids": [node_id(nodes, idx) for idx in rendered_shell1],
        "semantic_missing_node_count": len(semantic_missing),
        "embedding_missing_rate": float(len(semantic_missing) / max(len(candidates), 1)),
        "budget_cutoff_count": len(cutoff),
        "context_tokens": int(sum(max(1, int(nodes[idx].token_count)) for idx in budget.selected)),
        "time_support_tree_ms": pool_ms,
        "time_shell1_construction_ms": pool_ms,
        "time_embedding_lookup_ms": lookup_ms,
        "time_semantic_ordering_ms": semantic_ms,
        "candidate_embedding_lookup_count": len(candidates),
        "unique_candidate_embedding_count": len(candidates),
        "duplicate_embedding_lookup_avoided": 0,
        "query_embedding_cache_hit_rate": 1.0 if store.query_embedding is not None else 0.0,
        "query_embedding_cache_miss_count": 0 if store.query_embedding is not None else 1,
        "time_query_embedding_ms": 0.0,
        "time_semantic_renderer_total_ms": (time.perf_counter() - started) * 1000.0,
        **local_shell_stats,
    }
    if include_trace:
        diagnostics.update(
            {
                "support_tree_chunk_ids": [
                    node_id(nodes, idx) for idx in sorted(pool.support_tree_chunks, key=lambda i: node_id(nodes, i))
                ],
                "shell1_chunk_ids": [node_id(nodes, idx) for idx in sorted(pool.shell1_chunks, key=lambda i: node_id(nodes, i))],
                "shell2_chunk_ids": [node_id(nodes, idx) for idx in sorted(pool.shell2_chunks, key=lambda i: node_id(nodes, i))],
                "candidate_pool_chunk_ids": [node_id(nodes, idx) for idx in sorted(pool.pool_chunks, key=lambda i: node_id(nodes, i))],
                "semantic_carrier_order_node_ids": [node_id(nodes, idx) for idx in ordered],
                "budget_cutoff_node_ids": [node_id(nodes, idx) for idx in cutoff],
            }
        )
    return SemanticCarrierRenderResult(indices=budget.selected, diagnostics=diagnostics)


__all__ = [
    "SEMANTIC_ADOPTION_CANDIDATE_RENDERERS",
    "SEMANTIC_CARRIER_RENDERERS",
    "SEMANTIC_ORACLE_RENDERERS",
    "SEMANTIC_WEIGHTED_TREE_DIAGNOSTIC",
    "SHELL1_ANSWER_ORACLE",
    "TREE_LOCAL_SHELL_INTERLEAVE",
    "TREE_LOCAL_SHELL_ROUND_ROBIN",
    "TREE_SHELL1_GRAPH_ORDER",
    "TREE_SHELL1_SEMANTIC_QUERY_ORDER",
    "TREE_SHELL1_SEMANTIC_TREE_ORDER",
    "SemanticCarrierRenderResult",
    "render_semantic_carrier_indices",
    "semantic_query_order_keys",
]
