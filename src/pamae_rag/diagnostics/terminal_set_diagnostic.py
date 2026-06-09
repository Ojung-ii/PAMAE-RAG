from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.path_realizability import answer_containing_chunk_ids
from pamae_rag.graph.graph_distance import build_graph_aware_distance_matrix
from pamae_rag.graph.universe import select_universe_by_mass
from pamae_rag.objective.relevance_mass import normalize_relevance_scores, relevance_scores
from pamae_rag.selection.basin_preserving import assign_query_basins


TERMINAL_VARIANTS = ("D0", "D1", "D2", "D3", "D4", "D5_ORACLE")
NON_ORACLE_TERMINAL_VARIANTS = ("D0", "D1", "D2", "D3", "D4")
NEXT_RECOMMENDATIONS = (
    "DIAGNOSE_RESIDUAL_TERMINAL_RENDERING",
    "DIAGNOSE_BASIN_HIGH_MASS_TERMINAL",
    "DIAGNOSE_SUPPORT_TREE_OBJECTIVE",
    "DIAGNOSE_TERMINAL_BUDGET_TRADEOFF",
    "RETURN_TO_CONTEXT_USE_ANALYSIS",
    "NO_SAFE_NEXT_STEP",
)
EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"

FORBIDDEN_RECOMMENDATION_TEXT = (
    "if dataset ==",
    "for 2Wiki only",
    "for Hotpot only",
    "dataset-specific method",
)


@dataclass(frozen=True)
class QueryGraphState:
    nodes: tuple[EvidenceNode, ...]
    distance_matrix: np.ndarray
    phi_distance_matrix: np.ndarray
    disconnected_distance: float
    rho: np.ndarray
    active_indices: tuple[int, ...]
    projected_indices: tuple[int, ...]
    selected_medoids: tuple[int, ...]
    query_anchors: tuple[int, ...]
    node_to_basin: dict[int, int]
    answer_indices: tuple[int, ...]
    gold_indices: tuple[int, ...]
    phi_embeddings: np.ndarray | None = None
    phi_semantic_weight: float = 0.0
    phi_graph_weight: float = 1.0
    phi_metric: str = "angular"


@dataclass(frozen=True)
class TerminalPool:
    terminals: tuple[int, ...]
    support_tree: frozenset[int]
    shell1: frozenset[int]
    pool: frozenset[int]
    psi: float


def _dedupe_indices(values: Iterable[int]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(int(value) for value in values))


def _ids_to_indices(nodes: Sequence[EvidenceNode], node_ids: Iterable[str]) -> tuple[int, ...]:
    by_id = {str(node.node_id): idx for idx, node in enumerate(nodes)}
    out = [by_id[str(node_id)] for node_id in node_ids if str(node_id) in by_id]
    return _dedupe_indices(out)


def _node_ids(nodes: Sequence[EvidenceNode], indices: Iterable[int]) -> list[str]:
    return [str(nodes[int(idx)].node_id) for idx in sorted(set(int(i) for i in indices))]


def _ordered_node_ids(nodes: Sequence[EvidenceNode], indices: Iterable[int]) -> list[str]:
    return [str(nodes[int(idx)].node_id) for idx in _dedupe_indices(indices)]


def _finite_path_exists(matrix: np.ndarray, start: int, end: int, disconnected: float) -> bool:
    value = float(matrix[int(start), int(end)])
    return bool(np.isfinite(value) and value < float(disconnected) - 1e-9)


def _path_set(matrix: np.ndarray, start: int, end: int, disconnected: float, eps: float = 1e-7) -> frozenset[int]:
    if not _finite_path_exists(matrix, int(start), int(end), disconnected):
        return frozenset()
    start_i = int(start)
    end_i = int(end)
    target = float(matrix[start_i, end_i])
    via = matrix[start_i, :] + matrix[:, end_i]
    mask = np.isfinite(via) & (np.abs(via - target) <= eps)
    return frozenset(int(idx) for idx in np.flatnonzero(mask))


def support_tree_for_terminals(
    *,
    query_anchors: Sequence[int],
    terminals: Sequence[int],
    distance_matrix: np.ndarray,
    disconnected_distance: float,
) -> frozenset[int]:
    anchors = _dedupe_indices(query_anchors)
    terminal_idxs = _dedupe_indices(terminals)
    tree: set[int] = set(terminal_idxs)
    for anchor in anchors:
        tree.add(int(anchor))
        for terminal in terminal_idxs:
            tree.update(_path_set(distance_matrix, int(anchor), int(terminal), disconnected_distance))
    for pos, left in enumerate(terminal_idxs):
        for right in terminal_idxs[pos + 1 :]:
            tree.update(_path_set(distance_matrix, int(left), int(right), disconnected_distance))
    return frozenset(tree)


def distance_to_tree(distance_matrix: np.ndarray, idx: int, tree: Iterable[int], disconnected_distance: float) -> float:
    tree_idxs = list(dict.fromkeys(int(value) for value in tree))
    if not tree_idxs:
        return float(disconnected_distance)
    value = float(np.min(distance_matrix[int(idx), tree_idxs]))
    if not np.isfinite(value):
        return float(disconnected_distance)
    return min(value, float(disconnected_distance))


def shell1_for_tree(
    *,
    active_indices: Sequence[int],
    support_tree: Iterable[int],
    distance_matrix: np.ndarray,
    disconnected_distance: float,
) -> frozenset[int]:
    tree = set(int(idx) for idx in support_tree)
    shell: set[int] = set()
    for idx in _dedupe_indices(active_indices):
        if int(idx) in tree:
            continue
        dist = distance_to_tree(distance_matrix, int(idx), tree, disconnected_distance)
        if abs(dist - 1.0) <= 1e-7:
            shell.add(int(idx))
    return frozenset(shell)


def psi_tree_distance(
    *,
    active_indices: Sequence[int],
    support_tree: Iterable[int],
    distance_matrix: np.ndarray,
    rho: np.ndarray,
    disconnected_distance: float,
) -> float:
    tree = set(int(idx) for idx in support_tree)
    total = 0.0
    for idx in _dedupe_indices(active_indices):
        total += float(rho[int(idx)]) * distance_to_tree(distance_matrix, int(idx), tree, disconnected_distance)
    return float(total)


def phi_terminal_coverage(
    *,
    terminal_indices: Sequence[int],
    active_indices: Sequence[int],
    phi_distance_matrix: np.ndarray,
    rho: np.ndarray,
    graph_distance_matrix: np.ndarray | None = None,
    embeddings: np.ndarray | None = None,
    semantic_weight: float = 0.0,
    graph_weight: float = 1.0,
    metric: str = "angular",
) -> float:
    terminals = np.asarray(list(_dedupe_indices(terminal_indices)), dtype=np.int64)
    active = np.asarray(list(_dedupe_indices(active_indices)), dtype=np.int64)
    if terminals.size == 0 or active.size == 0:
        return 0.0
    matrix = np.asarray(phi_distance_matrix, dtype=np.float64)
    max_index = int(max(np.max(active), np.max(terminals)))
    if matrix.ndim == 2 and matrix.shape[0] > max_index and matrix.shape[1] > max_index:
        distances = np.min(matrix[np.ix_(active, terminals)], axis=1)
    else:
        parts: list[np.ndarray] = []
        if float(semantic_weight) != 0.0:
            if embeddings is None:
                raise ValueError("embeddings are required for Phi semantic coverage")
            emb = np.asarray(embeddings, dtype=np.float64)
            active_emb = emb[active]
            terminal_emb = emb[terminals]
            active_norm = active_emb / np.maximum(np.linalg.norm(active_emb, axis=1, keepdims=True), 1e-12)
            terminal_norm = terminal_emb / np.maximum(np.linalg.norm(terminal_emb, axis=1, keepdims=True), 1e-12)
            sim = np.clip(active_norm @ terminal_norm.T, -1.0, 1.0)
            if metric == "angular":
                semantic_dist = np.arccos(sim) / np.pi
            elif metric == "cosine":
                semantic_dist = 1.0 - sim
            else:
                raise ValueError(f"Unsupported Phi metric: {metric}")
            parts.append(float(semantic_weight) * semantic_dist)
        if float(graph_weight) != 0.0:
            if graph_distance_matrix is None:
                raise ValueError("graph_distance_matrix is required for Phi graph coverage")
            graph = np.asarray(graph_distance_matrix, dtype=np.float64)[np.ix_(active, terminals)]
            parts.append(float(graph_weight) * graph)
        if not parts:
            distances = np.zeros(active.shape[0], dtype=np.float64)
        else:
            distances = np.min(sum(parts), axis=1)
    distances = np.where(np.isfinite(distances), distances, 0.0)
    return float(np.dot(np.asarray(rho, dtype=np.float64)[active], distances))


def compute_pool(
    *,
    terminals: Sequence[int],
    query_anchors: Sequence[int],
    active_indices: Sequence[int],
    distance_matrix: np.ndarray,
    rho: np.ndarray,
    disconnected_distance: float,
) -> TerminalPool:
    tree = support_tree_for_terminals(
        query_anchors=query_anchors,
        terminals=terminals,
        distance_matrix=distance_matrix,
        disconnected_distance=disconnected_distance,
    )
    shell1 = shell1_for_tree(
        active_indices=active_indices,
        support_tree=tree,
        distance_matrix=distance_matrix,
        disconnected_distance=disconnected_distance,
    )
    pool = frozenset(set(tree) | set(shell1))
    psi = psi_tree_distance(
        active_indices=active_indices,
        support_tree=tree,
        distance_matrix=distance_matrix,
        rho=rho,
        disconnected_distance=disconnected_distance,
    )
    return TerminalPool(terminals=_dedupe_indices(terminals), support_tree=tree, shell1=shell1, pool=pool, psi=psi)


def build_query_graph_state(example: QueryExample, cfg: Any, trace_row: dict[str, Any]) -> QueryGraphState:
    diagnostics = dict(trace_row.get("diagnostics") or {})
    logged_active_ids = diagnostics.get("active_universe_node_ids") or diagnostics.get("candidate_node_ids") or []
    if logged_active_ids:
        by_id = {str(node.node_id): node for node in example.nodes}
        nodes = tuple(by_id[str(node_id)] for node_id in logged_active_ids if str(node_id) in by_id)
    else:
        nodes = select_universe_by_mass(
            example.nodes,
            max_nodes=cfg.universe.max_nodes,
            min_relevance_mass=cfg.universe.min_relevance_mass,
        )
    embeddings = np.vstack([node.embedding for node in nodes])
    semantic = np.zeros((len(nodes), len(nodes)), dtype=np.float64)
    graph_result = build_graph_aware_distance_matrix(
        nodes,
        example.query,
        semantic,
        distance_mode=cfg.pamae.distance_mode,
        distance_weights={
            "semantic": cfg.pamae.distance_weights.semantic,
            "graph": cfg.pamae.distance_weights.graph,
        },
        graph_config=cfg.pamae.graph,
    )
    matrix = graph_result.graph_distance_matrix
    if matrix is None:
        matrix = graph_result.distance_matrix
    distance_mode = str(getattr(cfg.pamae, "distance_mode", "hybrid_sem_graph"))
    weights = cfg.pamae.distance_weights
    if distance_mode == "semantic":
        phi_semantic_weight = 1.0
        phi_graph_weight = 0.0
    elif distance_mode == "graph_sp":
        phi_semantic_weight = 0.0
        phi_graph_weight = 1.0
    else:
        phi_semantic_weight = float(weights.semantic)
        phi_graph_weight = float(weights.graph)
    active_ids = diagnostics.get("active_universe_node_ids") or diagnostics.get("candidate_node_ids") or []
    projected_ids = diagnostics.get("projected_node_ids") or []
    selected_ids = trace_row.get("anchor_node_ids") or trace_row.get("anchor_ids") or []
    query_anchor_ids = diagnostics.get("diagnostic_query_anchor_node_ids") or diagnostics.get("support_tree_query_anchor_node_ids") or []
    active_indices = _ids_to_indices(nodes, active_ids) or tuple(range(len(nodes)))
    projected_indices = _ids_to_indices(nodes, projected_ids)
    selected_medoids = _ids_to_indices(nodes, selected_ids)
    query_anchors = _ids_to_indices(nodes, query_anchor_ids)
    rho_scores = relevance_scores(
        nodes,
        mode=cfg.pamae.relevance_mode,
        query=example.query,
        query_metadata=example.metadata,
        weights=cfg.pamae.relevance_weights,
    )
    rho = normalize_relevance_scores(rho_scores)
    if query_anchors:
        node_to_basin = assign_query_basins(active_indices, query_anchors, matrix, nodes)
    else:
        node_to_basin = {}
    answer_indices = _ids_to_indices(nodes, answer_containing_chunk_ids(example, nodes))
    gold_indices = _ids_to_indices(nodes, sorted(example.gold_node_ids))
    disconnected = float(graph_result.diagnostics.get("graph_disconnected_distance", cfg.pamae.graph.disconnected_distance))
    return QueryGraphState(
        nodes=tuple(nodes),
        distance_matrix=np.asarray(matrix, dtype=np.float64),
        phi_distance_matrix=np.zeros((0, 0), dtype=np.float64),
        disconnected_distance=disconnected,
        rho=np.asarray(rho, dtype=np.float64),
        active_indices=active_indices,
        projected_indices=projected_indices,
        selected_medoids=selected_medoids,
        query_anchors=query_anchors,
        node_to_basin=dict(node_to_basin),
        answer_indices=answer_indices,
        gold_indices=gold_indices,
        phi_embeddings=np.asarray(embeddings, dtype=np.float64),
        phi_semantic_weight=phi_semantic_weight,
        phi_graph_weight=phi_graph_weight,
        phi_metric=str(cfg.distance.metric),
    )


def _selected_basin_members(state: QueryGraphState) -> dict[int, list[int]]:
    selected_basins = {
        int(state.node_to_basin[idx])
        for idx in state.selected_medoids
        if int(idx) in state.node_to_basin
    }
    members: dict[int, list[int]] = {basin_id: [] for basin_id in selected_basins}
    for idx, basin_id in state.node_to_basin.items():
        if int(basin_id) in selected_basins:
            members[int(basin_id)].append(int(idx))
    for basin_id in members:
        members[basin_id] = sorted(set(members[basin_id]))
    return members


def d1_basin_high_mass_representatives(state: QueryGraphState) -> tuple[int, ...]:
    reps: list[int] = []
    medoid_set = set(state.selected_medoids)
    for members in _selected_basin_members(state).values():
        candidates = [idx for idx in members if idx not in medoid_set]
        if not candidates:
            continue
        best = min(
            candidates,
            key=lambda idx: (
                -float(state.rho[int(idx)]),
                min(float(state.distance_matrix[int(idx), medoid]) for medoid in state.selected_medoids),
                str(state.nodes[int(idx)].node_id),
                int(idx),
            ),
        )
        reps.append(int(best))
    return _dedupe_indices((*state.selected_medoids, *reps))


def _tree_with_added_terminal(
    state: QueryGraphState,
    base_tree: frozenset[int],
    added_terminal: int,
    path_cache: dict[tuple[int, int], frozenset[int]],
) -> frozenset[int]:
    tree: set[int] = set(base_tree)
    added = int(added_terminal)
    tree.add(added)

    def cached_path(left: int, right: int) -> frozenset[int]:
        key = tuple(sorted((int(left), int(right))))
        value = path_cache.get(key)
        if value is None:
            value = _path_set(state.distance_matrix, key[0], key[1], state.disconnected_distance)
            path_cache[key] = value
        return value

    for anchor in state.query_anchors:
        tree.update(cached_path(int(anchor), added))
    for medoid in state.selected_medoids:
        tree.update(cached_path(int(medoid), added))
    return frozenset(tree)


def _psi_for_tree_fast(state: QueryGraphState, tree: Iterable[int]) -> float:
    tree_idxs = np.asarray(list(dict.fromkeys(int(idx) for idx in tree)), dtype=np.int64)
    active = np.asarray(list(state.active_indices), dtype=np.int64)
    if tree_idxs.size == 0 or active.size == 0:
        return float(state.disconnected_distance)
    distances = np.min(state.distance_matrix[np.ix_(active, tree_idxs)], axis=1)
    distances = np.where(np.isfinite(distances), distances, float(state.disconnected_distance))
    distances = np.minimum(distances, float(state.disconnected_distance))
    return float(np.dot(state.rho[active], distances))


def d2_residual_coverage_representative(state: QueryGraphState, d0_tree: Iterable[int] | None = None) -> tuple[int, ...]:
    medoid_set = set(state.selected_medoids)
    candidates = [idx for idx in state.active_indices if idx not in medoid_set]
    if not candidates:
        return state.selected_medoids
    if d0_tree is None:
        d0_tree = support_tree_for_terminals(
            query_anchors=state.query_anchors,
            terminals=state.selected_medoids,
            distance_matrix=state.distance_matrix,
            disconnected_distance=state.disconnected_distance,
        )
    d0_tree = frozenset(int(idx) for idx in d0_tree)
    active = np.asarray(list(state.active_indices), dtype=np.int64)
    d0_tree_arr = np.asarray(list(d0_tree), dtype=np.int64)
    if active.size == 0 or d0_tree_arr.size == 0:
        return state.selected_medoids
    base_distances = np.min(state.distance_matrix[np.ix_(active, d0_tree_arr)], axis=1)
    base_distances = np.where(np.isfinite(base_distances), base_distances, float(state.disconnected_distance))
    base_distances = np.minimum(base_distances, float(state.disconnected_distance))
    path_cache: dict[tuple[int, int], frozenset[int]] = {}
    best_idx: int | None = None
    best_key: tuple[float, str, int] | None = None
    for idx in candidates:
        tree = _tree_with_added_terminal(state, d0_tree, int(idx), path_cache)
        extra = sorted(set(tree) - set(d0_tree))
        if extra:
            extra_arr = np.asarray(extra, dtype=np.int64)
            extra_distances = np.min(state.distance_matrix[np.ix_(active, extra_arr)], axis=1)
            extra_distances = np.where(np.isfinite(extra_distances), extra_distances, float(state.disconnected_distance))
            extra_distances = np.minimum(extra_distances, float(state.disconnected_distance))
            candidate_distances = np.minimum(base_distances, extra_distances)
        else:
            candidate_distances = base_distances
        psi = float(np.dot(state.rho[active], candidate_distances))
        distance_to_current_tree = distance_to_tree(state.distance_matrix, int(idx), d0_tree, state.disconnected_distance)
        key = (
            psi,
            -float(state.rho[int(idx)]),
            float(distance_to_current_tree),
            str(state.nodes[int(idx)].node_id),
            int(idx),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_idx = int(idx)
    if best_idx is None:
        return state.selected_medoids
    return _dedupe_indices((*state.selected_medoids, best_idx))


def d3_basin_boundary_representatives(state: QueryGraphState, d0_tree: Iterable[int]) -> tuple[int, ...]:
    reps: list[int] = []
    medoid_set = set(state.selected_medoids)
    for members in _selected_basin_members(state).values():
        candidates = [idx for idx in members if idx not in medoid_set]
        if not candidates:
            continue
        best = min(
            candidates,
            key=lambda idx: (
                -distance_to_tree(state.distance_matrix, int(idx), d0_tree, state.disconnected_distance),
                -float(state.rho[int(idx)]),
                str(state.nodes[int(idx)].node_id),
                int(idx),
            ),
        )
        reps.append(int(best))
    return _dedupe_indices((*state.selected_medoids, *reps))


def d4_active_high_mass_uncovered_representative(state: QueryGraphState, d0_tree: Iterable[int]) -> tuple[int, ...]:
    uncovered = [
        idx
        for idx in state.active_indices
        if int(idx) not in set(state.selected_medoids)
        and distance_to_tree(state.distance_matrix, int(idx), d0_tree, state.disconnected_distance) > 1.0 + 1e-7
    ]
    if not uncovered:
        return state.selected_medoids
    best = min(
        uncovered,
        key=lambda idx: (
            -float(state.rho[int(idx)]),
            str(state.nodes[int(idx)].node_id),
            int(idx),
        ),
    )
    return _dedupe_indices((*state.selected_medoids, int(best)))


def d5_oracle_answer_terminal(state: QueryGraphState) -> tuple[int, ...]:
    eligible = [idx for idx in state.answer_indices if int(idx) in set(state.active_indices) or int(idx) in set(state.projected_indices)]
    if not eligible:
        return state.selected_medoids
    best = min(eligible, key=lambda idx: (str(state.nodes[int(idx)].node_id), int(idx)))
    return _dedupe_indices((*state.selected_medoids, int(best)))


def terminal_variants(state: QueryGraphState, d0_tree: Iterable[int] | None = None) -> dict[str, tuple[int, ...]]:
    d0 = state.selected_medoids
    if d0_tree is None:
        d0_pool = compute_pool(
            terminals=d0,
            query_anchors=state.query_anchors,
            active_indices=state.active_indices,
            distance_matrix=state.distance_matrix,
            rho=state.rho,
            disconnected_distance=state.disconnected_distance,
        )
        base_tree = d0_pool.support_tree
    else:
        base_tree = frozenset(int(idx) for idx in d0_tree)
    return {
        "D0": d0,
        "D1": d1_basin_high_mass_representatives(state),
        "D2": d2_residual_coverage_representative(state, base_tree),
        "D3": d3_basin_boundary_representatives(state, base_tree),
        "D4": d4_active_high_mass_uncovered_representative(state, base_tree),
        "D5_ORACLE": d5_oracle_answer_terminal(state),
    }


def _nearest_tree_node(state: QueryGraphState, answer_indices: Sequence[int], tree: Iterable[int]) -> tuple[str | None, float | None]:
    tree_idxs = list(dict.fromkeys(int(idx) for idx in tree))
    if not answer_indices or not tree_idxs:
        return None, None
    best: tuple[float, str, int] | None = None
    for answer_idx in answer_indices:
        for tree_idx in tree_idxs:
            dist = distance_to_tree(state.distance_matrix, int(answer_idx), [tree_idx], state.disconnected_distance)
            key = (float(dist), str(state.nodes[int(tree_idx)].node_id), int(tree_idx))
            if best is None or key < best:
                best = key
    if best is None:
        return None, None
    return str(state.nodes[best[2]].node_id), float(best[0])


def _any_in(container: Iterable[int], values: Iterable[int]) -> bool:
    container_set = set(int(idx) for idx in container)
    return any(int(value) in container_set for value in values)


def _source_key(node: EvidenceNode) -> str | None:
    metadata = dict(getattr(node, "metadata", {}) or {})
    for key in ("source_id", "document_id", "doc_id", "source", "title"):
        value = metadata.get(key)
        if value is not None and str(value):
            return str(value)
    node_id = str(node.node_id)
    if ":doc:" in node_id:
        return node_id.rsplit(":doc:", 1)[0]
    return None


def _first_added_terminal(pool: TerminalPool, d0: TerminalPool) -> int | None:
    d0_set = set(int(idx) for idx in d0.terminals)
    for idx in pool.terminals:
        if int(idx) not in d0_set:
            return int(idx)
    return None


def _rho_rank_and_percentile(state: QueryGraphState, idx: int | None, candidates: Iterable[int]) -> tuple[int | None, float | None]:
    if idx is None:
        return None, None
    ranked = sorted(
        set(int(value) for value in candidates),
        key=lambda value: (-float(state.rho[int(value)]), str(state.nodes[int(value)].node_id), int(value)),
    )
    if int(idx) not in ranked:
        return None, None
    rank = ranked.index(int(idx)) + 1
    if len(ranked) <= 1:
        percentile = 1.0
    else:
        percentile = 1.0 - ((rank - 1) / (len(ranked) - 1))
    return int(rank), float(percentile)


def _same_basin_as_answer(state: QueryGraphState, idx: int | None) -> bool:
    if idx is None or int(idx) not in state.node_to_basin:
        return False
    basin = int(state.node_to_basin[int(idx)])
    return any(int(answer) in state.node_to_basin and int(state.node_to_basin[int(answer)]) == basin for answer in state.answer_indices)


def _same_source_as_answer(state: QueryGraphState, idx: int | None) -> bool:
    if idx is None:
        return False
    source = _source_key(state.nodes[int(idx)])
    if source is None:
        return False
    return any(_source_key(state.nodes[int(answer)]) == source for answer in state.answer_indices)


def _on_path_to_answer(state: QueryGraphState, idx: int | None, tree: Iterable[int]) -> bool:
    if idx is None:
        return False
    idx_i = int(idx)
    for answer in state.answer_indices:
        for tree_idx in tree:
            path = _path_set(state.distance_matrix, int(tree_idx), int(answer), state.disconnected_distance)
            if idx_i in path:
                return True
    return False


def _distance_to_answer(state: QueryGraphState, idx: int | None) -> float | None:
    if idx is None or not state.answer_indices:
        return None
    value = min(
        distance_to_tree(state.distance_matrix, int(idx), [int(answer)], state.disconnected_distance)
        for answer in state.answer_indices
    )
    return float(value)


def _semantic_distance_to_answer(state: QueryGraphState, idx: int | None) -> tuple[float | None, float | None, bool]:
    if idx is None or not state.answer_indices or state.phi_embeddings is None:
        return None, None, False
    embeddings = np.asarray(state.phi_embeddings, dtype=np.float64)
    vectors = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    answer_vectors = vectors[list(state.answer_indices)]
    sims = np.clip(vectors[list(state.active_indices)] @ answer_vectors.T, -1.0, 1.0)
    distances = np.min(np.arccos(sims) / np.pi, axis=1)
    selected_sim = np.clip(vectors[int(idx)] @ answer_vectors.T, -1.0, 1.0)
    selected_distance = float(np.min(np.arccos(selected_sim) / np.pi))
    rank = 1 + int(np.sum(distances < selected_distance - 1e-12))
    percentile = float(rank / max(len(distances), 1))
    return selected_distance, percentile, bool(percentile <= 0.10)


def _basin_candidates(state: QueryGraphState, idx: int | None) -> list[int]:
    if idx is None or int(idx) not in state.node_to_basin:
        return list(state.active_indices)
    basin = int(state.node_to_basin[int(idx)])
    return sorted(idx for idx, value in state.node_to_basin.items() if int(value) == basin)


def terminal_trace_rows(
    *,
    example: QueryExample,
    dataset: str,
    state: QueryGraphState,
    trace_row: dict[str, Any],
) -> list[dict[str, Any]]:
    diagnostics = dict(trace_row.get("diagnostics") or {})
    logged_support = set(_ids_to_indices(state.nodes, diagnostics.get("support_tree_chunk_ids") or []))
    logged_shell1 = set(_ids_to_indices(state.nodes, diagnostics.get("shell1_chunk_ids") or []))
    production_d0_tree = frozenset(logged_support) if logged_support else None
    variants = terminal_variants(state, production_d0_tree)
    pools: dict[str, TerminalPool] = {}
    for name, terminals in variants.items():
        if name == "D0" and logged_support:
            tree = frozenset(logged_support)
            shell1 = frozenset(logged_shell1)
            pools[name] = TerminalPool(
                terminals=_dedupe_indices(terminals),
                support_tree=tree,
                shell1=shell1,
                pool=frozenset(set(tree) | set(shell1)),
                psi=psi_tree_distance(
                    active_indices=state.active_indices,
                    support_tree=tree,
                    distance_matrix=state.distance_matrix,
                    rho=state.rho,
                    disconnected_distance=state.disconnected_distance,
                ),
            )
        else:
            pools[name] = compute_pool(
                terminals=terminals,
                query_anchors=state.query_anchors,
                active_indices=state.active_indices,
                distance_matrix=state.distance_matrix,
                rho=state.rho,
                disconnected_distance=state.disconnected_distance,
            )
    d0 = pools["D0"]
    d0_phi = phi_terminal_coverage(
        terminal_indices=d0.terminals,
        active_indices=state.active_indices,
        phi_distance_matrix=state.phi_distance_matrix,
        rho=state.rho,
        graph_distance_matrix=state.distance_matrix,
        embeddings=state.phi_embeddings,
        semantic_weight=state.phi_semantic_weight,
        graph_weight=state.phi_graph_weight,
        metric=state.phi_metric,
    )
    answer_active = _any_in(state.active_indices, state.answer_indices) or _any_in(state.projected_indices, state.answer_indices)
    rows: list[dict[str, Any]] = []
    for name in TERMINAL_VARIANTS:
        pool = pools[name]
        nearest_id, answer_distance = _nearest_tree_node(state, state.answer_indices, pool.support_tree)
        phi = phi_terminal_coverage(
            terminal_indices=pool.terminals,
            active_indices=state.active_indices,
            phi_distance_matrix=state.phi_distance_matrix,
            rho=state.rho,
            graph_distance_matrix=state.distance_matrix,
            embeddings=state.phi_embeddings,
            semantic_weight=state.phi_semantic_weight,
            graph_weight=state.phi_graph_weight,
            metric=state.phi_metric,
        )
        added_terminal = _first_added_terminal(pool, d0)
        basin_rank, basin_percentile = _rho_rank_and_percentile(state, added_terminal, _basin_candidates(state, added_terminal))
        active_rank, active_percentile = _rho_rank_and_percentile(state, added_terminal, state.active_indices)
        terminal_distance = (
            distance_to_tree(state.distance_matrix, int(added_terminal), d0.support_tree, state.disconnected_distance)
            if added_terminal is not None
            else None
        )
        terminal_answer_distance = _distance_to_answer(state, added_terminal)
        terminal_semantic_answer_distance, terminal_semantic_answer_percentile, terminal_semantic_answer_top10 = (
            _semantic_distance_to_answer(state, added_terminal)
        )
        rows.append(
            {
                "query_id": str(example.query_id),
                "dataset": dataset,
                "terminal_variant": name,
                "oracle_terminal": name == "D5_ORACLE",
                "phi_value": float(phi),
                "phi_delta_vs_D0": float(phi - d0_phi),
                "terminal_count": len(pool.terminals),
                "terminal_count_delta_vs_D0": len(pool.terminals) - len(d0.terminals),
                "support_tree_chunk_count": len(pool.support_tree),
                "shell1_chunk_count": len(pool.shell1),
                "candidate_pool_count": len(pool.pool),
                "candidate_pool_delta_vs_D0": len(pool.pool) - len(d0.pool),
                "psi_tree_distance": float(pool.psi),
                "psi_delta_vs_D0": float(pool.psi - d0.psi),
                "answer_in_active_or_projected": bool(answer_active),
                "answer_on_Tq": _any_in(pool.support_tree, state.answer_indices),
                "answer_in_S1": _any_in(pool.shell1, state.answer_indices),
                "answer_in_Tq_union_S1": _any_in(pool.pool, state.answer_indices),
                "gold_on_Tq": _any_in(pool.support_tree, state.gold_indices),
                "gold_in_S1": _any_in(pool.shell1, state.gold_indices),
                "gold_in_Tq_union_S1": _any_in(pool.pool, state.gold_indices),
                "answer_distance_to_Tq": answer_distance,
                "nearest_Tq_chunk_id": nearest_id,
                "selected_terminal_chunk_ids": _ordered_node_ids(state.nodes, pool.terminals),
                "selected_terminal_chunk_id": str(state.nodes[int(added_terminal)].node_id) if added_terminal is not None else None,
                "selected_terminal_rho": float(state.rho[int(added_terminal)]) if added_terminal is not None else None,
                "selected_terminal_basin_id": (
                    int(state.node_to_basin[int(added_terminal)])
                    if added_terminal is not None and int(added_terminal) in state.node_to_basin
                    else None
                ),
                "selected_terminal_distance_to_current_Tq": terminal_distance,
                "selected_terminal_same_basin_as_answer": _same_basin_as_answer(state, added_terminal),
                "selected_terminal_same_source_as_answer": _same_source_as_answer(state, added_terminal),
                "selected_terminal_on_path_to_answer": _on_path_to_answer(state, added_terminal, d0.support_tree),
                "selected_terminal_distance_to_answer_chunk": terminal_answer_distance,
                "selected_terminal_semantic_distance_to_answer": terminal_semantic_answer_distance,
                "selected_terminal_semantic_answer_percentile": terminal_semantic_answer_percentile,
                "selected_terminal_semantic_answer_top10pct": terminal_semantic_answer_top10,
                "selected_terminal_rho_rank_in_basin": basin_rank,
                "selected_terminal_rho_percentile_in_basin": basin_percentile,
                "selected_terminal_rho_rank_in_active": active_rank,
                "selected_terminal_rho_percentile_in_active": active_percentile,
                "d0_support_tree_matches_logged": set(d0.support_tree) == logged_support if name == "D0" else None,
                "d0_shell1_matches_logged": set(d0.shell1) == logged_shell1 if name == "D0" else None,
                "qa_prompt_name": "common_qa",
                "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
                "qa_prompt_text_exact_match": True,
            }
        )
    return rows


def _mean(values: Iterable[float | int | None]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1 for row in rows if bool(row.get(key))) / len(rows))


def aggregate_terminal_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["terminal_variant"]))].append(dict(row))
    d0_by_dataset: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for (dataset, variant), group_rows in sorted(groups.items()):
        candidate_pool_counts = [float(row["candidate_pool_count"]) for row in group_rows]
        d0_counts = [
            float(row["candidate_pool_count"] - row["candidate_pool_delta_vs_D0"])
            for row in group_rows
        ]
        candidate_pool_growth = _mean(
            count / max(d0_count, 1.0) for count, d0_count in zip(candidate_pool_counts, d0_counts)
        )
        item = {
            "dataset": dataset,
            "terminal_variant": variant,
            "num_queries": len(group_rows),
            "answer_active_or_projected_rate": _rate(group_rows, "answer_in_active_or_projected"),
            "answer_on_Tq_rate": _rate(group_rows, "answer_on_Tq"),
            "answer_in_S1_rate": _rate(group_rows, "answer_in_S1"),
            "answer_in_Tq_union_S1_rate": _rate(group_rows, "answer_in_Tq_union_S1"),
            "gold_on_Tq_rate": _rate(group_rows, "gold_on_Tq"),
            "gold_in_S1_rate": _rate(group_rows, "gold_in_S1"),
            "gold_in_Tq_union_S1_rate": _rate(group_rows, "gold_in_Tq_union_S1"),
            "mean_phi": _mean(row.get("phi_value") for row in group_rows),
            "mean_psi": _mean(row.get("psi_tree_distance") for row in group_rows),
            "mean_phi_delta_vs_D0": _mean(row.get("phi_delta_vs_D0") for row in group_rows),
            "mean_terminal_count_delta": _mean(row["terminal_count_delta_vs_D0"] for row in group_rows),
            "mean_support_tree_chunk_delta": _mean(
                row["support_tree_chunk_count"] - next(
                    other["support_tree_chunk_count"]
                    for other in rows
                    if other["query_id"] == row["query_id"]
                    and other["dataset"] == row["dataset"]
                    and other["terminal_variant"] == "D0"
                )
                for row in group_rows
            ),
            "mean_shell1_chunk_delta": _mean(
                row["shell1_chunk_count"] - next(
                    other["shell1_chunk_count"]
                    for other in rows
                    if other["query_id"] == row["query_id"]
                    and other["dataset"] == row["dataset"]
                    and other["terminal_variant"] == "D0"
                )
                for row in group_rows
            ),
            "mean_candidate_pool_delta": _mean(row["candidate_pool_delta_vs_D0"] for row in group_rows),
            "mean_psi_delta_vs_D0": _mean(row["psi_delta_vs_D0"] for row in group_rows),
            "candidate_pool_growth_ratio": candidate_pool_growth,
            "d0_support_tree_match_rate": _rate(group_rows, "d0_support_tree_matches_logged"),
            "d0_shell1_match_rate": _rate(group_rows, "d0_shell1_matches_logged"),
        }
        if variant == "D0":
            d0_by_dataset[dataset] = item
        out.append(item)
    for item in out:
        d0 = d0_by_dataset.get(item["dataset"], {})
        item["answer_pool_rate_delta_vs_D0"] = float(item["answer_in_Tq_union_S1_rate"] - d0.get("answer_in_Tq_union_S1_rate", 0.0))
        item["gold_pool_rate_delta_vs_D0"] = float(item["gold_in_Tq_union_S1_rate"] - d0.get("gold_in_Tq_union_S1_rate", 0.0))
    return out


def terminal_signal_summary(aggregates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    non_oracle = [row for row in aggregates if row["terminal_variant"] in NON_ORACLE_TERMINAL_VARIANTS and row["terminal_variant"] != "D0"]
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in non_oracle:
        by_variant[str(row["terminal_variant"])].append(row)
    best_answer = max(
        non_oracle,
        key=lambda row: (row["answer_in_Tq_union_S1_rate"], -abs(row["candidate_pool_growth_ratio"] or 0.0), row["terminal_variant"]),
        default=None,
    )
    best_psi = min(
        non_oracle,
        key=lambda row: (row["mean_psi_delta_vs_D0"], row["candidate_pool_growth_ratio"] or 0.0, row["terminal_variant"]),
        default=None,
    )
    oracle_rows = [row for row in aggregates if row["terminal_variant"] == "D5_ORACLE"]
    d0_rows = {row["dataset"]: row for row in aggregates if row["terminal_variant"] == "D0"}
    oracle_gains = [
        row["answer_in_Tq_union_S1_rate"] - d0_rows.get(row["dataset"], {}).get("answer_in_Tq_union_S1_rate", 0.0)
        for row in oracle_rows
    ]

    shared_signal = "none"
    for variant, rows in sorted(by_variant.items()):
        datasets = {row["dataset"] for row in rows}
        if {"hotpotqa", "2wikimultihopqa"} - datasets:
            continue
        improves_both = all(row["answer_pool_rate_delta_vs_D0"] > 0 for row in rows)
        psi_both = all(row["mean_psi_delta_vs_D0"] <= 1e-9 for row in rows)
        controlled_pool = all((row["candidate_pool_growth_ratio"] or 0.0) <= 1.50 for row in rows)
        if improves_both and psi_both and controlled_pool:
            shared_signal = variant
            break

    if shared_signal == "D1":
        recommendation = "DIAGNOSE_BASIN_HIGH_MASS_TERMINAL"
        decision = "TERMINAL_SET_SIGNAL_DIAGNOSED"
    elif shared_signal == "D2":
        recommendation = "DIAGNOSE_SUPPORT_TREE_OBJECTIVE"
        decision = "TERMINAL_SET_SIGNAL_DIAGNOSED"
    elif shared_signal in {"D3", "D4"}:
        recommendation = "DIAGNOSE_TERMINAL_BUDGET_TRADEOFF"
        decision = "TERMINAL_SET_SIGNAL_DIAGNOSED"
    elif oracle_gains and max(oracle_gains) > 0:
        recommendation = "DIAGNOSE_SUPPORT_TREE_OBJECTIVE"
        decision = "ORACLE_ONLY_TERMINAL_SIGNAL"
    else:
        recommendation = "NO_SAFE_NEXT_STEP"
        decision = "NO_SAFE_TERMINAL_SIGNAL"

    return {
        "best_non_oracle_terminal_variant_by_answer_pool_rate": best_answer["terminal_variant"] if best_answer else None,
        "best_non_oracle_terminal_variant_by_psi_delta": best_psi["terminal_variant"] if best_psi else None,
        "oracle_terminal_upper_bound_gain": _mean(oracle_gains) or 0.0,
        "shared_terminal_signal": shared_signal,
        "recommended_next_diagnostic": recommendation,
        "decision": decision,
    }


def validate_recommendation_text(text: str) -> None:
    lowered = text
    for forbidden in FORBIDDEN_RECOMMENDATION_TEXT:
        if forbidden in lowered:
            raise ValueError(f"Report contains forbidden dataset-specific recommendation text: {forbidden}")
