from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from pamae_rag.qa.metrics import normalize_answer
from pamae_rag.semantic.angular_distance import angular_distance
from pamae_rag.semantic.compatible_embedding_cache import CompatibleEmbeddingCache

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
B2_RENDERER = "tree_shell1_semantic_query_order"
CURRENT_RENDERER = "current_renderer"
ANSWER_CONTAINING_ORACLE = "answer_containing_oracle"
ANSWER_COPY_ORACLE = "answer_copy_oracle"
B2_POOL_ANSWER_ORACLE = "b2_candidate_pool_answer_oracle"

MISSED_CARRIER_CATEGORIES = (
    "C0_NOT_FOUND_IN_CORPUS_MAPPING",
    "C1_OUTSIDE_ACTIVE_UNIVERSE",
    "C2_ACTIVE_BUT_OUTSIDE_PROJECTED",
    "C3_PROJECTED_BUT_OUTSIDE_SUPPORT_STRUCTURE",
    "C4_IN_SELECTED_BASIN_BUT_NOT_ON_TQ_OR_S1",
    "C5_GRAPH_SHELL2_CARRIER",
    "C6_GRAPH_SHELL3_OR_FAR_CARRIER",
    "C7_SAME_SOURCE_MISSED_CARRIER",
    "C8_SEMANTIC_NEAR_GRAPH_FAR_CARRIER",
    "C9_IN_POOL_BUT_NOT_RENDERED",
    "C10_RENDERED_BUT_NOT_USED",
    "C11_NO_CLEAR_LOCATION_PATTERN",
)

FORBIDDEN_RECOMMENDATION_FRAGMENTS = (
    "if dataset ==",
    "for 2wiki only",
    "for hotpot only",
    "only for 2wiki",
    "only for hotpot",
    "dataset-specific method",
)


@dataclass(frozen=True)
class LightNode:
    node_id: str
    text: str
    node_type: str
    token_count: int
    relevance: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class LightExample:
    query_id: str
    query: str
    answer: str
    possible_answers: tuple[str, ...]
    gold_node_ids: frozenset[str]
    nodes: tuple[LightNode, ...]
    metadata: dict[str, Any]


class _SemanticVectorCache:
    def __init__(self, cache: CompatibleEmbeddingCache) -> None:
        self.cache = cache
        self.metadata = cache.metadata
        self._query_vectors: dict[str, np.ndarray | None] = {}
        self._chunk_vectors: dict[str, np.ndarray | None] = {}

    def get_query(self, query_id: str) -> np.ndarray | None:
        key = str(query_id)
        if key not in self._query_vectors:
            self._query_vectors[key] = self.cache.get_query(key)
        value = self._query_vectors[key]
        return None if value is None else value.copy()

    def get_chunk(self, node_id: str) -> np.ndarray | None:
        key = str(node_id)
        if key not in self._chunk_vectors:
            self._chunk_vectors[key] = self.cache.get_chunk(key)
        value = self._chunk_vectors[key]
        return None if value is None else value.copy()

    def get_chunks(self, node_ids: Iterable[str]) -> tuple[dict[str, np.ndarray], list[str]]:
        found: dict[str, np.ndarray] = {}
        missing: list[str] = []
        for node_id in _ids(node_ids):
            value = self.get_chunk(node_id)
            if value is None:
                missing.append(node_id)
            else:
                found[node_id] = value
        return found, missing


def _ids(values: Iterable[Any] | None) -> list[str]:
    if not values:
        return []
    return list(dict.fromkeys(str(value) for value in values if value is not None))


def _set(values: Iterable[Any] | None) -> set[str]:
    return set(_ids(values))


def _diagnostics(row: dict[str, Any] | None) -> dict[str, Any]:
    if not row:
        return {}
    value = row.get("diagnostics")
    return value if isinstance(value, dict) else {}


def _nested_dict(root: dict[str, Any], *keys: str) -> dict[str, Any]:
    current: Any = root
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key)
    return current if isinstance(current, dict) else {}


def _first_present_dict(root: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    for key in keys:
        value = root.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _first_present_list(root: dict[str, Any], keys: Sequence[str]) -> list[Any]:
    for key in keys:
        value = root.get(key)
        if isinstance(value, list):
            return value
    return []


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _rate(values: Sequence[bool]) -> float:
    return float(sum(1 for value in values if value) / len(values)) if values else 0.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _nullable_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _node_from_json(obj: dict[str, Any]) -> LightNode:
    node_id = obj.get("node_id") or obj.get("id") or obj.get("chunk_id")
    if node_id is None:
        raise ValueError(f"Node lacks node_id/id/chunk_id: {obj}")
    text = str(obj.get("text") or obj.get("content") or "")
    return LightNode(
        node_id=str(node_id),
        text=text,
        node_type=str(obj.get("node_type", obj.get("type", "chunk"))),
        token_count=int(obj.get("token_count") or obj.get("tokens") or max(1, len(text.split()))),
        relevance=float(obj.get("relevance", obj.get("score", obj.get("query_score", 1.0))) or 0.0),
        metadata=dict(obj.get("metadata") or {}),
    )


def example_from_json(obj: dict[str, Any]) -> LightExample:
    query_id = obj.get("query_id") or obj.get("qid") or obj.get("id")
    if query_id is None:
        raise ValueError("Example lacks query_id/qid/id")
    possible = obj.get("possible_answers")
    if not isinstance(possible, list):
        meta_possible = _nested_dict(obj, "metadata").get("possible_answers")
        possible = meta_possible if isinstance(meta_possible, list) else []
    answer = str(obj.get("answer") or "")
    answers = [answer, *(str(value) for value in possible if value is not None)]
    seen: set[str] = set()
    unique_answers: list[str] = []
    for value in answers:
        key = normalize_answer(value)
        if key and key not in seen:
            seen.add(key)
            unique_answers.append(value)
    raw_nodes = obj.get("nodes") or obj.get("chunks") or []
    metadata = dict(obj.get("metadata") or {})
    if obj.get("query_embedding") is not None:
        metadata["query_embedding"] = obj.get("query_embedding")
    return LightExample(
        query_id=str(query_id),
        query=str(obj.get("query") or obj.get("question") or ""),
        answer=answer,
        possible_answers=tuple(unique_answers),
        gold_node_ids=frozenset(str(value) for value in obj.get("gold_node_ids", []) if value is not None),
        nodes=tuple(_node_from_json(node) for node in raw_nodes),
        metadata=metadata,
    )


def _strip_embedding_fields(line: str) -> str:
    text = line
    cursor = 0
    key = '"embedding"'
    while True:
        key_start = text.find(key, cursor)
        if key_start < 0:
            return text
        colon = text.find(":", key_start + len(key))
        if colon < 0:
            return text
        array_start = text.find("[", colon + 1)
        if array_start < 0:
            cursor = key_start + len(key)
            continue
        depth = 0
        pos = array_start
        while pos < len(text):
            char = text[pos]
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    pos += 1
                    break
            pos += 1
        if depth != 0:
            return text
        left = key_start
        probe = key_start - 1
        while probe >= 0 and text[probe].isspace():
            probe -= 1
        if probe >= 0 and text[probe] == ",":
            left = probe
            right = pos
        else:
            right = pos
            probe = right
            while probe < len(text) and text[probe].isspace():
                probe += 1
            if probe < len(text) and text[probe] == ",":
                right = probe + 1
        text = text[:left] + text[right:]
        cursor = max(0, left)


def read_jsonl(path: Path, *, limit: int | None = None, strip_embeddings: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(_strip_embedding_fields(line) if strip_embeddings else line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def read_jsonl_index(path: Path, *, limit: int | None = None) -> dict[str, dict[str, Any]]:
    return {str(row.get("query_id")): row for row in read_jsonl(path, limit=limit) if row.get("query_id") is not None}


def read_examples(path: Path, *, limit: int | None = None) -> list[LightExample]:
    return [example_from_json(row) for row in read_jsonl(path, limit=limit, strip_embeddings=True)]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def git_value(args: Sequence[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def answer_containing_node_ids(example: LightExample) -> list[str]:
    answers = [answer for answer in example.possible_answers if normalize_answer(answer)]
    if not answers:
        return []
    out: list[str] = []
    for node in example.nodes:
        if node.node_type != "chunk":
            continue
        normalized_text = normalize_answer(node.text)
        if any(normalize_answer(answer) in normalized_text for answer in answers):
            out.append(node.node_id)
    return out


def node_lookup(example: LightExample) -> dict[str, LightNode]:
    return {node.node_id: node for node in example.nodes}


def source_id(node: LightNode | None) -> str | None:
    if node is None:
        return None
    meta = node.metadata
    for key in ("source_id", "document_id", "doc_id", "corpus_index", "wiki_id", "source_path"):
        if meta.get(key) is not None:
            return str(meta[key])
    if meta.get("title") is not None:
        return str(meta["title"])
    return None


def source_metadata_is_title_like(node: LightNode | None) -> bool:
    if node is None:
        return False
    meta = node.metadata
    source_keys = ("source_id", "document_id", "doc_id", "corpus_index", "wiki_id", "source_path")
    return all(meta.get(key) is None for key in source_keys) and meta.get("title") is not None


def _stage_sets(example: LightExample, b2_row: dict[str, Any], diagnostic_row: dict[str, Any]) -> dict[str, Any]:
    diag = _diagnostics(diagnostic_row) or _diagnostics(b2_row)
    path = _nested_dict(diag, "path_realizability")
    active = _set(diag.get("active_universe_node_ids"))
    if not active:
        active = {node.node_id for node in example.nodes if node.node_type == "chunk"}
    projected = _set(
        diag.get("projected_node_ids")
        or diag.get("candidate_node_ids")
        or _nested_dict(diag, "stage_diagnostics", "content_graph_projection").get("node_ids")
    )
    if not projected:
        projected = active
    phase1 = _set(
        diag.get("pre_refinement_anchor_ids")
        or _nested_dict(diag, "stage_diagnostics", "reranking_scoring").get("pre_refinement_anchor_ids")
    )
    phase2 = _set(diagnostic_row.get("anchor_node_ids") or b2_row.get("anchor_node_ids") or b2_row.get("anchor_ids"))
    selected_basin = _set(diag.get("diagnostic_selected_basin_node_ids"))
    basin_rows = diag.get("basin_position_rows")
    if isinstance(basin_rows, list):
        for row in basin_rows:
            if isinstance(row, dict):
                selected_basin.update(_ids([row.get("gold_chunk_id"), row.get("answer_chunk_id"), row.get("chunk_id")]))
    support_tree = _set(
        diag.get("support_tree_chunk_ids")
        or diag.get("refined_support_tree_node_ids")
        or path.get("support_tree_node_ids")
        or diag.get("support_tree_node_ids")
    )
    shell1 = _set(diag.get("shell1_chunk_ids"))
    shell2 = _set(diag.get("shell2_chunk_ids"))
    rendered = _set(b2_row.get("context_node_ids") or diagnostic_row.get("context_node_ids"))
    order = _ids(diag.get("semantic_carrier_order_node_ids") or diag.get("renderer_budget_order_node_ids"))
    cutoff = _set(diag.get("budget_cutoff_node_ids"))
    ranks = {node_id: idx for idx, node_id in enumerate(order, start=1)}
    return {
        "active": active,
        "projected": projected,
        "phase1": phase1,
        "phase2": phase2,
        "selected_basin": selected_basin,
        "support_tree": support_tree,
        "shell1": shell1,
        "shell2": shell2,
        "pool": set(support_tree) | set(shell1),
        "rendered": rendered,
        "order": order,
        "ranks": ranks,
        "cutoff": cutoff,
        "diag": diag,
    }


def _nearest_tq_role(nearest_id: str | None, stage: dict[str, Any]) -> str:
    if nearest_id is None:
        return "none"
    if nearest_id in stage["phase2"]:
        return "medoid"
    if nearest_id in stage["support_tree"]:
        return "support_path"
    return "unknown"


def _graph_distance_to_tq(answer_chunk_id: str, stage: dict[str, Any]) -> tuple[float | None, str | None, bool]:
    if answer_chunk_id in stage["support_tree"]:
        return 0.0, answer_chunk_id, False
    if answer_chunk_id in stage["shell1"]:
        nearest = _nearest_from_diagnostics(answer_chunk_id, stage)
        return 1.0, nearest, False
    if answer_chunk_id in stage["shell2"]:
        nearest = _nearest_from_diagnostics(answer_chunk_id, stage)
        return 2.0, nearest, False
    diag = stage["diag"]
    value = _nullable_float(diag.get("d_graph_to_Tq"))
    nearest = diag.get("nearest_Tq_chunk_id")
    if value is not None:
        return value, str(nearest) if nearest is not None else None, False
    attribution = _first_present_dict(
        diag,
        (
            "answer_carrier_attribution",
            "path_realizability",
        ),
    )
    answer_trace = attribution.get("answer_trace")
    if isinstance(answer_trace, dict):
        for key in ("d_graph_to_Tq", "d_answer_to_support_tree", "d_medoid_answer_chunk"):
            value = _nullable_float(answer_trace.get(key))
            if value is not None:
                nearest = answer_trace.get("nearest_Tq_chunk_id") or answer_trace.get("nearest_selected_medoid_to_answer_chunk")
                return value, str(nearest) if nearest is not None else None, key == "d_medoid_answer_chunk"
    for key in ("d_answer_to_support_tree", "d_medoid_answer_chunk"):
        value = _nullable_float(diag.get(key))
        if value is not None:
            nearest = diag.get("nearest_Tq_chunk_id") or diag.get("nearest_selected_medoid_to_answer_chunk")
            return value, str(nearest) if nearest is not None else None, key == "d_medoid_answer_chunk"
    return None, None, False


def _nearest_from_diagnostics(answer_chunk_id: str, stage: dict[str, Any]) -> str | None:
    diag = stage["diag"]
    nearest = diag.get("nearest_Tq_chunk_id") or diag.get("nearest_selected_medoid_to_answer_chunk")
    if nearest is not None:
        return str(nearest)
    if stage["support_tree"]:
        return sorted(stage["support_tree"])[0]
    return None


def _cache_for_dataset(dataset: str, cache_root: Path | None) -> _SemanticVectorCache | None:
    if cache_root is None:
        root = Path("outputs") / "semantic_embedding_cache" / "nvidia__NV_Embed_v2" / dataset
    else:
        root = Path(cache_root)
    if not (root / "metadata.json").exists():
        return None
    try:
        cache = CompatibleEmbeddingCache(root)
        meta = cache.metadata
        if meta.model_id != "nvidia/NV-Embed-v2" or int(meta.embedding_dim) != 4096 or not bool(meta.normalized):
            return None
        return _SemanticVectorCache(cache)
    except Exception:
        return None


def _percentile_smaller_is_nearer(value: float | None, distribution: Sequence[float]) -> float | None:
    if value is None or not distribution:
        return None
    clean = [float(item) for item in distribution if math.isfinite(float(item))]
    if not clean:
        return None
    return float(sum(1 for item in clean if item <= value) / len(clean))


def _semantic_diagnostics(
    *,
    query_id: str,
    answer_chunk_id: str,
    active_ids: set[str],
    support_tree_ids: set[str],
    cache: _SemanticVectorCache | None,
) -> dict[str, Any]:
    base = {
        "d_ang_query_answer_chunk": None,
        "d_ang_answer_chunk_to_Tq": None,
        "semantic_near_query_percentile": None,
        "semantic_near_Tq_percentile": None,
        "answer_d_ang_query_percentile_among_active": None,
        "answer_d_ang_Tq_percentile_among_active": None,
        "answer_semantic_near_query_top10pct": False,
        "answer_semantic_near_Tq_top10pct": False,
        "semantic_embedding_available": False,
        "semantic_embedding_model_id": None,
        "semantic_embedding_dim": None,
    }
    if cache is None:
        return base
    query_embedding = cache.get_query(query_id)
    answer_embedding = cache.get_chunk(answer_chunk_id)
    active_embeddings, _ = cache.get_chunks(sorted(active_ids))
    tree_embeddings, _ = cache.get_chunks(sorted(support_tree_ids))
    if query_embedding is None or answer_embedding is None:
        return {
            **base,
            "semantic_embedding_model_id": cache.metadata.model_id,
            "semantic_embedding_dim": cache.metadata.embedding_dim,
        }
    query_answer = angular_distance(query_embedding, answer_embedding)
    active_items = [(node_id, vector) for node_id, vector in active_embeddings.items() if node_id != answer_chunk_id]
    active_matrix = np.stack([vector for _, vector in active_items]) if active_items else np.zeros((0, answer_embedding.shape[0]))
    query_distances = _angular_distances_from_normalized(active_matrix, query_embedding)
    tree_items = [(node_id, vector) for node_id, vector in tree_embeddings.items() if node_id != answer_chunk_id]
    tree_matrix = np.stack([vector for _, vector in tree_items]) if tree_items else np.zeros((0, answer_embedding.shape[0]))
    tree_answer = None
    if tree_matrix.size:
        answer_tree_dots = np.clip(tree_matrix @ answer_embedding, -1.0, 1.0)
        tree_answer = float(np.min(np.arccos(answer_tree_dots) / np.pi))
    active_tree_distances: list[float] = []
    if active_matrix.size and tree_matrix.size:
        active_tree_dots = np.clip(active_matrix @ tree_matrix.T, -1.0, 1.0)
        nearest_dots = np.max(active_tree_dots, axis=1)
        active_tree_distances = [float(value) for value in np.arccos(nearest_dots) / np.pi]
    query_percentile = _percentile_smaller_is_nearer(query_answer, query_distances)
    tree_percentile = _percentile_smaller_is_nearer(tree_answer, active_tree_distances)
    return {
        **base,
        "d_ang_query_answer_chunk": float(query_answer),
        "d_ang_answer_chunk_to_Tq": None if tree_answer is None else float(tree_answer),
        "semantic_near_query_percentile": query_percentile,
        "semantic_near_Tq_percentile": tree_percentile,
        "answer_d_ang_query_percentile_among_active": query_percentile,
        "answer_d_ang_Tq_percentile_among_active": tree_percentile,
        "answer_semantic_near_query_top10pct": bool(query_percentile is not None and query_percentile <= 0.10),
        "answer_semantic_near_Tq_top10pct": bool(tree_percentile is not None and tree_percentile <= 0.10),
        "semantic_embedding_available": True,
        "semantic_embedding_model_id": cache.metadata.model_id,
        "semantic_embedding_dim": cache.metadata.embedding_dim,
    }


def _semantic_not_run(cache: _SemanticVectorCache | None, *, reason: str) -> dict[str, Any]:
    return {
        "d_ang_query_answer_chunk": None,
        "d_ang_answer_chunk_to_Tq": None,
        "semantic_near_query_percentile": None,
        "semantic_near_Tq_percentile": None,
        "answer_d_ang_query_percentile_among_active": None,
        "answer_d_ang_Tq_percentile_among_active": None,
        "answer_semantic_near_query_top10pct": False,
        "answer_semantic_near_Tq_top10pct": False,
        "semantic_embedding_available": False,
        "semantic_embedding_model_id": None if cache is None else cache.metadata.model_id,
        "semantic_embedding_dim": None if cache is None else cache.metadata.embedding_dim,
        "semantic_proximity_scope": reason,
    }


def _angular_distances_from_normalized(matrix: np.ndarray, vector: np.ndarray) -> list[float]:
    if not matrix.size:
        return []
    dots = np.clip(matrix @ vector, -1.0, 1.0)
    return [float(value) for value in np.arccos(dots) / np.pi]


def classify_missed_carrier(row: dict[str, Any]) -> str:
    if not row["answer_chunk_found_in_corpus"]:
        return "C0_NOT_FOUND_IN_CORPUS_MAPPING"
    if row["answer_rendered_by_B2"]:
        return "C10_RENDERED_BUT_NOT_USED" if float(row.get("current_b2_f1", 0.0) or 0.0) <= 0.0 else "C11_NO_CLEAR_LOCATION_PATTERN"
    if row["answer_in_B2_candidate_pool"]:
        return "C9_IN_POOL_BUT_NOT_RENDERED"
    if not row["answer_in_active_or_projected"] and not row["answer_in_initial_candidate"]:
        return "C1_OUTSIDE_ACTIVE_UNIVERSE"
    if row["answer_in_initial_candidate"] and not row["answer_in_active_or_projected"]:
        return "C2_ACTIVE_BUT_OUTSIDE_PROJECTED"
    if row["answer_in_selected_basin"] and not row["answer_on_support_tree_Tq"] and not row["answer_in_shell1_S1"]:
        return "C4_IN_SELECTED_BASIN_BUT_NOT_ON_TQ_OR_S1"
    if row["answer_in_shell2"] or row.get("d_graph_to_Tq") == 2.0:
        return "C5_GRAPH_SHELL2_CARRIER"
    distance = row.get("d_graph_to_Tq")
    if isinstance(distance, (int, float)) and not isinstance(distance, bool) and float(distance) >= 3.0:
        return "C6_GRAPH_SHELL3_OR_FAR_CARRIER"
    if row["answer_in_active_or_projected"] and not row["answer_in_selected_basin"]:
        return "C3_PROJECTED_BUT_OUTSIDE_SUPPORT_STRUCTURE"
    if row["same_source_as_Tq_chunk"] or row["same_source_as_B2_rendered_chunk"]:
        return "C7_SAME_SOURCE_MISSED_CARRIER"
    if (
        bool(row.get("answer_semantic_near_query_top10pct"))
        or bool(row.get("answer_semantic_near_Tq_top10pct"))
    ) and not row["answer_in_B2_candidate_pool"]:
        return "C8_SEMANTIC_NEAR_GRAPH_FAR_CARRIER"
    return "C11_NO_CLEAR_LOCATION_PATTERN"


def carrier_rows_for_example(
    *,
    dataset: str,
    example: LightExample,
    b2_row: dict[str, Any],
    diagnostic_row: dict[str, Any],
    answer_oracle_row: dict[str, Any] | None = None,
    copy_oracle_row: dict[str, Any] | None = None,
    cache: _SemanticVectorCache | None = None,
) -> list[dict[str, Any]]:
    stage = _stage_sets(example, b2_row, diagnostic_row)
    by_id = node_lookup(example)
    answer_ids = answer_containing_node_ids(example)
    if not answer_ids:
        row = _base_row(
            dataset=dataset,
            example=example,
            answer_chunk_id=None,
            b2_row=b2_row,
            answer_oracle_row=answer_oracle_row,
            copy_oracle_row=copy_oracle_row,
        )
        row["missed_carrier_category"] = classify_missed_carrier(row)
        return [row]
    rows: list[dict[str, Any]] = []
    support_sources = {source_id(by_id.get(node_id)) for node_id in stage["support_tree"]}
    support_sources.discard(None)
    rendered_sources = {source_id(by_id.get(node_id)) for node_id in stage["rendered"]}
    rendered_sources.discard(None)
    refined_sources = {source_id(by_id.get(node_id)) for node_id in stage["phase2"]}
    refined_sources.discard(None)
    for answer_chunk_id in answer_ids:
        row = _base_row(
            dataset=dataset,
            example=example,
            answer_chunk_id=answer_chunk_id,
            b2_row=b2_row,
            answer_oracle_row=answer_oracle_row,
            copy_oracle_row=copy_oracle_row,
        )
        answer_node = by_id.get(answer_chunk_id)
        answer_source = source_id(answer_node)
        d_graph, nearest, approximated = _graph_distance_to_tq(answer_chunk_id, stage)
        outside_pool = answer_chunk_id not in stage["pool"]
        semantic = (
            _semantic_diagnostics(
                query_id=example.query_id,
                answer_chunk_id=answer_chunk_id,
                active_ids=stage["active"],
                support_tree_ids=stage["support_tree"],
                cache=cache,
            )
            if outside_pool
            else _semantic_not_run(cache, reason="in_B2_candidate_pool_or_rendered")
        )
        row.update(
            {
                "answer_in_initial_candidate": answer_chunk_id in stage["active"],
                "answer_in_active_or_projected": answer_chunk_id in stage["projected"],
                "answer_in_phase1_medoid": answer_chunk_id in stage["phase1"],
                "answer_in_phase2_refined_medoid": answer_chunk_id in stage["phase2"],
                "answer_in_selected_basin": answer_chunk_id in stage["selected_basin"],
                "answer_on_support_tree_Tq": answer_chunk_id in stage["support_tree"],
                "answer_in_shell1_S1": answer_chunk_id in stage["shell1"],
                "answer_in_B2_candidate_pool": answer_chunk_id in stage["pool"],
                "answer_rendered_by_B2": answer_chunk_id in stage["rendered"],
                "answer_in_B2_context": bool(b2_row.get("answer_coverage", False)),
                "d_graph_to_Tq": d_graph,
                "d_graph_to_Tq_approximated_from_medoid": approximated,
                "nearest_Tq_chunk_id": nearest,
                "nearest_Tq_role": _nearest_tq_role(nearest, stage),
                "answer_in_shell2": answer_chunk_id in stage["shell2"] or d_graph == 2.0,
                "answer_in_shell3": isinstance(d_graph, (int, float)) and not isinstance(d_graph, bool) and float(d_graph) >= 3.0,
                "same_source_as_Tq_chunk": bool(answer_source is not None and answer_source in support_sources),
                "same_source_as_B2_rendered_chunk": bool(answer_source is not None and answer_source in rendered_sources),
                "same_source_as_refined_medoid": bool(answer_source is not None and answer_source in refined_sources),
                "same_selected_basin_as_medoid": bool(answer_chunk_id in stage["selected_basin"]),
                "same_selected_basin_as_Tq_chunk": bool(answer_chunk_id in stage["selected_basin"] and stage["support_tree"]),
                "answer_render_rank": stage["ranks"].get(answer_chunk_id),
                "answer_cut_by_budget": bool(answer_chunk_id in stage["cutoff"]),
                "answer_source_id": answer_source,
                "nearest_Tq_source_id": source_id(by_id.get(nearest)) if nearest is not None else None,
                "source_metadata_is_title_like": source_metadata_is_title_like(answer_node),
                **semantic,
            }
        )
        row["missed_carrier_category"] = classify_missed_carrier(row)
        rows.append(row)
    return rows


def _base_row(
    *,
    dataset: str,
    example: LightExample,
    answer_chunk_id: str | None,
    b2_row: dict[str, Any],
    answer_oracle_row: dict[str, Any] | None,
    copy_oracle_row: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "query_id": example.query_id,
        "dataset": dataset,
        "answer": example.answer,
        "answer_chunk_id": answer_chunk_id,
        "answer_chunk_found_in_corpus": answer_chunk_id is not None,
        "answer_in_initial_candidate": False,
        "answer_in_active_or_projected": False,
        "answer_in_phase1_medoid": False,
        "answer_in_phase2_refined_medoid": False,
        "answer_in_selected_basin": False,
        "answer_on_support_tree_Tq": False,
        "answer_in_shell1_S1": False,
        "answer_in_B2_candidate_pool": False,
        "answer_rendered_by_B2": False,
        "answer_in_B2_context": bool(b2_row.get("answer_coverage", False)),
        "d_graph_to_Tq": None,
        "d_graph_to_Tq_approximated_from_medoid": False,
        "nearest_Tq_chunk_id": None,
        "nearest_Tq_role": "none",
        "answer_in_shell2": False,
        "answer_in_shell3": False,
        "same_source_as_Tq_chunk": False,
        "same_source_as_B2_rendered_chunk": False,
        "same_source_as_refined_medoid": False,
        "same_selected_basin_as_medoid": False,
        "same_selected_basin_as_Tq_chunk": False,
        "d_ang_query_answer_chunk": None,
        "d_ang_answer_chunk_to_Tq": None,
        "semantic_near_query_percentile": None,
        "semantic_near_Tq_percentile": None,
        "answer_d_ang_query_percentile_among_active": None,
        "answer_d_ang_Tq_percentile_among_active": None,
        "answer_semantic_near_query_top10pct": False,
        "answer_semantic_near_Tq_top10pct": False,
        "current_b2_f1": _safe_float(b2_row.get("f1")),
        "answer_containing_oracle_f1": None if answer_oracle_row is None else _safe_float(answer_oracle_row.get("f1")),
        "answer_copy_oracle_f1": None if copy_oracle_row is None else _safe_float(copy_oracle_row.get("f1")),
    }


def aggregate_candidate_coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["query_id"])].append(row)

    def query_any(key: str) -> list[bool]:
        return [any(bool(row.get(key)) for row in query_rows) for query_rows in grouped.values()]

    def query_float_any(key: str) -> list[float]:
        values: list[float] = []
        for query_rows in grouped.values():
            query_values = [_nullable_float(row.get(key)) for row in query_rows]
            query_values = [value for value in query_values if value is not None]
            if query_values:
                values.append(float(min(query_values)))
        return values

    category_by_query: Counter[str] = Counter()
    for query_id, query_rows in grouped.items():
        missed = [row for row in query_rows if not bool(row.get("answer_rendered_by_B2"))]
        selected_rows = missed or query_rows
        category = Counter(
            str(row.get("missed_carrier_category") or classify_missed_carrier(row)) for row in selected_rows
        ).most_common(1)[0][0]
        category_by_query[category] += 1

    semantic_query_available = query_any("semantic_embedding_available")
    aggregate = {
        "num_queries": len(grouped),
        "b2_f1": _mean([max(_safe_float(row.get("current_b2_f1")) for row in query_rows) for query_rows in grouped.values()]),
        "b2_answer_in_context_rate": _rate(query_any("answer_in_B2_context")),
        "b2_rendered_recall": _rate(query_any("answer_rendered_by_B2")),
        "answer_in_initial_candidate_rate": _rate(query_any("answer_in_initial_candidate")),
        "answer_in_active_or_projected_rate": _rate(query_any("answer_in_active_or_projected")),
        "answer_in_phase1_medoid_rate": _rate(query_any("answer_in_phase1_medoid")),
        "answer_in_phase2_refined_medoid_rate": _rate(query_any("answer_in_phase2_refined_medoid")),
        "answer_in_selected_basin_rate": _rate(query_any("answer_in_selected_basin")),
        "answer_on_Tq_rate": _rate(query_any("answer_on_support_tree_Tq")),
        "answer_in_S1_rate": _rate(query_any("answer_in_shell1_S1")),
        "answer_in_Tq_union_S1_rate": _rate(query_any("answer_in_B2_candidate_pool")),
        "answer_rendered_by_B2_rate": _rate(query_any("answer_rendered_by_B2")),
        "answer_in_shell2_rate": _rate(query_any("answer_in_shell2")),
        "answer_in_shell3_or_far_rate": _rate(query_any("answer_in_shell3")),
        "answer_same_source_as_Tq_rate": _rate(query_any("same_source_as_Tq_chunk")),
        "answer_same_source_as_B2_rate": _rate(query_any("same_source_as_B2_rendered_chunk")),
        "answer_semantic_near_query_rate": _rate(query_any("answer_semantic_near_query_top10pct")),
        "answer_semantic_near_Tq_rate": _rate(query_any("answer_semantic_near_Tq_top10pct")),
        "semantic_diagnostic_available_rate": _rate(semantic_query_available),
        "mean_d_graph_to_Tq": _mean(query_float_any("d_graph_to_Tq")),
        "median_d_graph_to_Tq": _median(query_float_any("d_graph_to_Tq")),
        "missed_carrier_category_distribution": {
            category: int(category_by_query.get(category, 0)) for category in MISSED_CARRIER_CATEGORIES
        },
    }
    aggregate.update(graph_shell_and_semantic_profile(rows))
    return aggregate


def graph_shell_and_semantic_profile(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["query_id"])].append(row)

    missed = {
        query_id: [row for row in query_rows if not bool(row.get("answer_rendered_by_B2"))]
        for query_id, query_rows in grouped.items()
    }
    missed = {query_id: query_rows for query_id, query_rows in missed.items() if query_rows}
    shell2 = [any(bool(row.get("answer_in_shell2")) for row in query_rows) for query_rows in missed.values()]
    shell3 = [any(bool(row.get("answer_in_shell3")) for row in query_rows) for query_rows in missed.values()]
    same_source = [
        any(bool(row.get("same_source_as_Tq_chunk")) or bool(row.get("same_source_as_B2_rendered_chunk")) for row in query_rows)
        for query_rows in missed.values()
    ]
    semantic_near_query = [
        any(bool(row.get("answer_semantic_near_query_top10pct")) for row in query_rows)
        for query_rows in missed.values()
    ]
    semantic_near_tree = [
        any(bool(row.get("answer_semantic_near_Tq_top10pct")) for row in query_rows)
        for query_rows in missed.values()
    ]
    semantic_available = [
        any(bool(row.get("semantic_embedding_available")) for row in query_rows)
        for query_rows in missed.values()
    ]
    return {
        "missed_answer_query_count": len(missed),
        "missed_answer_shell2_rate": _rate(shell2),
        "missed_answer_shell3_or_far_rate": _rate(shell3),
        "missed_answer_same_source_rate": _rate(same_source),
        "missed_answer_semantic_near_query_rate": _rate(semantic_near_query),
        "missed_answer_semantic_near_Tq_rate": _rate(semantic_near_tree),
        "missed_answer_semantic_available_rate": _rate(semantic_available),
        "semantic_proximity_is_diagnostic_only": True,
        "graph_shells_are_diagnostic_only": True,
        "candidate_pool_changed": False,
        "rendered_s2": False,
    }


def load_baseline_reference(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "dataset",
            "method",
            "Recall@5",
            "EM",
            "F1",
            "avg_context_tokens",
            "avg_prompt_tokens",
            "F1_per_1k_ctx",
            "SF-P",
            "SF-R",
            "SF-F1",
            "retrieval_ms",
            "generation_ms",
            "total_ms",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"baseline reference missing columns: {sorted(missing)}")
        numeric = required - {"dataset", "method"}
        for row in reader:
            parsed = dict(row)
            for key in numeric:
                parsed[key] = float(parsed[key])
            rows.append(parsed)
    return rows


def baseline_parser_status(path: Path) -> dict[str, Any]:
    rows = load_baseline_reference(path)
    datasets = sorted({str(row["dataset"]) for row in rows})
    methods_by_dataset = {
        dataset: sorted({str(row["method"]) for row in rows if row["dataset"] == dataset}) for dataset in datasets
    }
    ace = {str(row["dataset"]) for row in rows if row["method"] == "ACE-RAG"}
    return {
        "row_count": len(rows),
        "dataset_count": len(datasets),
        "datasets": datasets,
        "methods_per_dataset": {dataset: len(methods) for dataset, methods in methods_by_dataset.items()},
        "ace_rag_rows_for_all_datasets": set(datasets) == ace,
        "valid": len(rows) == 24 and len(datasets) == 4 and all(len(methods) == 6 for methods in methods_by_dataset.values()),
    }


def adoption_comparison_variants() -> tuple[str, ...]:
    return (CURRENT_RENDERER, B2_RENDERER)


def baseline_comparison(dataset: str, b2_summary: dict[str, Any], baseline_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in baseline_rows if row["dataset"] == dataset]
    if not rows:
        return {"dataset": dataset, "comparison_type": "aggregate_reference", "missing": True}
    best = max(rows, key=lambda row: float(row["F1"]))
    ace = next((row for row in rows if row["method"] == "ACE-RAG"), None)
    b2_f1 = float(b2_summary.get("b2_f1", 0.0) or 0.0)
    return {
        "dataset": dataset,
        "comparison_type": "aggregate_reference",
        "b2_f1": b2_f1,
        "ace_rag_f1": None if ace is None else float(ace["F1"]),
        "best_baseline_method": str(best["method"]),
        "best_baseline_f1": float(best["F1"]),
        "b2_gap_to_ace": None if ace is None else b2_f1 - float(ace["F1"]),
        "b2_gap_to_best_baseline": b2_f1 - float(best["F1"]),
    }


def reject_dataset_specific_recommendation(text: str) -> None:
    lowered = text.lower()
    for fragment in FORBIDDEN_RECOMMENDATION_FRAGMENTS:
        if fragment in lowered:
            raise ValueError(f"dataset-specific improvement wording is forbidden: {fragment}")


def shared_coverage_signal(dataset_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not dataset_summaries:
        return {
            "shared_coverage_signal": "NO_SHARED_SIGNAL",
            "dataset_specific_signals": [],
            "safe_unified_candidate_extension_hypothesis": "No primary dataset summaries were available.",
            "next_recommendation": "NO_SAFE_NEXT_STEP",
        }
    candidates = {
        "GRAPH_SHELL2": "answer_in_shell2_rate",
        "SAME_SOURCE": "answer_same_source_as_Tq_rate",
        "SEMANTIC_NEAR": "answer_semantic_near_query_rate",
        "ACTIVE_UNIVERSE": "answer_in_active_or_projected_rate",
    }
    means = {name: _mean([float(summary.get(key, 0.0) or 0.0) for summary in dataset_summaries]) for name, key in candidates.items()}
    per_dataset_top: list[dict[str, Any]] = []
    for summary in dataset_summaries:
        top = max(candidates, key=lambda name: float(summary.get(candidates[name], 0.0) or 0.0))
        per_dataset_top.append({"dataset": summary.get("dataset"), "top_signal": top, "value": summary.get(candidates[top], 0.0)})
    shared = max(means, key=lambda name: means[name])
    if means[shared] < 0.10:
        shared = "NO_SHARED_SIGNAL"
    recommendation = {
        "GRAPH_SHELL2": "DIAGNOSE_GRAPH_SHELL2_CORRIDOR",
        "SAME_SOURCE": "DIAGNOSE_SAME_SOURCE_CORRIDOR",
        "SEMANTIC_NEAR": "DIAGNOSE_SEMANTIC_NEAR_GRAPH_FAR_CARRIERS",
        "ACTIVE_UNIVERSE": "DIAGNOSE_TERMINAL_SET_REDESIGN",
        "NO_SHARED_SIGNAL": "NO_SAFE_NEXT_STEP",
    }[shared]
    hypothesis = {
        "GRAPH_SHELL2": "Missed carriers often appear one graph hop beyond the validated B2 shell, suggesting a future diagnostic should inspect shell-2 corridors without rendering S2 as a method.",
        "SAME_SOURCE": "Missed carriers often share source identity with T_q or rendered B2 chunks, suggesting a future diagnostic should inspect same-source corridors without adopting source expansion.",
        "SEMANTIC_NEAR": "Missed carriers are often semantically near while graph-far, suggesting a future diagnostic should inspect graph failure modes for semantic-near carriers without adding dense retrieval.",
        "ACTIVE_UNIVERSE": "Missed carriers often survive into active/projected space but do not enter T_q union S1, suggesting terminal-set preservation diagnostics are the safest next target.",
        "NO_SHARED_SIGNAL": "Missed carriers are scattered across structural signals; no candidate extension hypothesis is safe yet.",
    }[shared]
    reject_dataset_specific_recommendation(hypothesis)
    return {
        "shared_coverage_signal": shared,
        "signal_means": means,
        "dataset_specific_signals": per_dataset_top,
        "safe_unified_candidate_extension_hypothesis": hypothesis,
        "next_recommendation": recommendation,
    }


def analyze_dataset(
    *,
    dataset: str,
    source_root: Path,
    out_root: Path,
    max_queries: int | None,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    dataset_source = source_root / dataset
    input_path = dataset_source / "inputs" / "examples_500.jsonl"
    if max_queries and max_queries > 500 and (dataset_source / "inputs" / "examples_1000.jsonl").exists():
        input_path = dataset_source / "inputs" / "examples_1000.jsonl"
    b2_dir = dataset_source / f"entity_chunk_reference_{B2_RENDERER}"
    b2_diag_dir = dataset_source / f"entity_chunk_reference_{B2_RENDERER}_diagnostic_trace"
    answer_oracle_dir = dataset_source / f"entity_chunk_reference_{ANSWER_CONTAINING_ORACLE}"
    copy_oracle_dir = dataset_source / f"entity_chunk_reference_{ANSWER_COPY_ORACLE}"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing diagnostic input file: {input_path}")
    examples = read_examples(input_path, limit=max_queries)
    b2_rows = read_jsonl_index(b2_dir / "qa.jsonl", limit=max_queries)
    b2_trace = read_jsonl_index(b2_diag_dir / "retrieval_trace.jsonl", limit=max_queries)
    answer_oracle = read_jsonl_index(answer_oracle_dir / "qa.jsonl", limit=max_queries)
    copy_oracle = read_jsonl_index(copy_oracle_dir / "qa.jsonl", limit=max_queries)
    cache = _cache_for_dataset(dataset, cache_root)
    rows: list[dict[str, Any]] = []
    for example in examples:
        b2_row = b2_rows.get(example.query_id, {})
        diagnostic_row = b2_trace.get(example.query_id, {})
        rows.extend(
            carrier_rows_for_example(
                dataset=dataset,
                example=example,
                b2_row=b2_row,
                diagnostic_row=diagnostic_row,
                answer_oracle_row=answer_oracle.get(example.query_id),
                copy_oracle_row=copy_oracle.get(example.query_id),
                cache=cache,
            )
        )
    summary = aggregate_candidate_coverage(rows)
    summary["dataset"] = dataset
    summary["input_path"] = str(input_path)
    summary["max_queries_requested"] = max_queries
    summary["trace_rows"] = len(rows)
    summary["terminal_set_diagnostic_run"] = False
    summary["terminal_set_diagnostic_note"] = "D1/D2/D3 were not run; changing terminals would require recomputing support-tree construction and is intentionally left for a future diagnostic."
    dataset_out = out_root / dataset
    dataset_out.mkdir(parents=True, exist_ok=True)
    write_jsonl(dataset_out / "b2_candidate_coverage_trace.jsonl", rows)
    (dataset_out / "b2_candidate_coverage_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


__all__ = [
    "ANSWER_CONTAINING_ORACLE",
    "ANSWER_COPY_ORACLE",
    "B2_POOL_ANSWER_ORACLE",
    "B2_RENDERER",
    "CURRENT_RENDERER",
    "EXPECTED_COMMON_QA_HASH",
    "MISSED_CARRIER_CATEGORIES",
    "adoption_comparison_variants",
    "aggregate_candidate_coverage",
    "analyze_dataset",
    "baseline_comparison",
    "baseline_parser_status",
    "carrier_rows_for_example",
    "classify_missed_carrier",
    "example_from_json",
    "git_value",
    "graph_shell_and_semantic_profile",
    "load_baseline_reference",
    "read_examples",
    "read_jsonl",
    "read_jsonl_index",
    "reject_dataset_specific_recommendation",
    "shared_coverage_signal",
    "write_jsonl",
]
