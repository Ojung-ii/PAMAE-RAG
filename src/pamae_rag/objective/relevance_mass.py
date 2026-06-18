from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.objective.query_grounding import (
    entity_title_grounding_score,
    extract_query_title_spans,
    normalize_text,
    title_overlap_score,
)


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAPITALIZED_RE = re.compile(r"\b[A-Z][A-Za-z0-9]+(?:\s+(?:of|the|and|de|van|von|[A-Z][A-Za-z0-9]+))*\b")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{2,})['\"]")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _token_list(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _normalise_text(text: str) -> str:
    return normalize_text(text)


def _node_title(node: EvidenceNode) -> str:
    return str(node.metadata.get("title") or "")


def _lexical_overlap(query: str, text: str) -> float:
    q_tokens = _tokens(query)
    if not q_tokens:
        return 0.0
    t_tokens = _tokens(text)
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def _lexical_jaccard(query: str, text: str) -> float:
    q_tokens = _tokens(query)
    t_tokens = _tokens(text)
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens | t_tokens)


def _normalised_title_match(query: str, title: str) -> float:
    q_norm = _normalise_text(query)
    t_norm = _normalise_text(title)
    if not q_norm or not t_norm:
        return 0.0
    if q_norm == t_norm:
        return 1.0
    if t_norm in q_norm:
        return 0.85
    if q_norm in t_norm:
        return 0.65
    return 0.0


def _metadata_value(metadata: dict[str, Any] | None, key: str) -> Any:
    if not isinstance(metadata, dict):
        return None
    if key in metadata:
        return metadata[key]
    nested = metadata.get("metadata")
    if isinstance(nested, dict):
        return nested.get(key)
    return None


def _parent_chunk_text(node: EvidenceNode) -> str:
    """Return the source chunk text available without gold/query-specific fields."""

    metadata = node.metadata if isinstance(node.metadata, dict) else {}
    for key in (
        "parent_chunk_text",
        "source_chunk_text",
        "chunk_text",
        "paragraph_text",
        "source_text",
    ):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value
    nested = metadata.get("metadata")
    if isinstance(nested, dict):
        for key in ("parent_chunk_text", "source_chunk_text", "chunk_text", "paragraph_text", "source_text"):
            value = nested.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return str(node.text or "")


def _normalise_component(values: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    if arr.size == 0:
        return arr
    max_value = float(np.max(arr))
    if max_value <= 0.0:
        return np.zeros_like(arr)
    return arr / max_value


def _entity_surfaces(text: str) -> list[tuple[str, int]]:
    surfaces: list[tuple[str, int]] = []
    for pattern in (_QUOTED_RE, _CAPITALIZED_RE):
        for match in pattern.finditer(str(text)):
            surface = match.group(1) if pattern is _QUOTED_RE else match.group(0)
            norm = _normalise_text(surface)
            if not norm or norm in {"a", "an", "and", "he", "it", "she", "the", "they", "this", "who"}:
                continue
            start = match.start(1) if pattern is _QUOTED_RE else match.start(0)
            surfaces.append((norm, int(start)))
    seen: set[str] = set()
    out: list[tuple[str, int]] = []
    for surface, start in sorted(surfaces, key=lambda item: (item[1], item[0])):
        if surface in seen:
            continue
        seen.add(surface)
        out.append((surface, start))
    return out


def _local_entity_salience(query: str, chunk_text: str) -> float:
    """Query-conditioned salience of chunk-local entity surfaces.

    This is not answer/gold aware. It asks whether salient entity surfaces
    already present in the source chunk overlap the question surface. Early
    repeated mentions receive a deterministic prior because they are usually
    subject/anchor material inside a chunk.
    """

    q_tokens = _tokens(query)
    if not q_tokens:
        return 0.0
    text = str(chunk_text or "")
    if not text:
        return 0.0
    text_len = max(len(text), 1)
    counts: dict[str, int] = {}
    starts: dict[str, int] = {}
    for surface, start in _entity_surfaces(text):
        counts[surface] = counts.get(surface, 0) + 1
        starts[surface] = min(starts.get(surface, start), start)
    if not counts:
        return 0.0
    values: list[float] = []
    for surface, count in counts.items():
        surface_tokens = set(surface.split())
        overlap = len(q_tokens & surface_tokens) / max(len(q_tokens), 1)
        if overlap <= 0.0:
            continue
        frequency = math.log1p(float(count))
        early = 1.0 - min(float(starts[surface]) / float(text_len), 1.0)
        values.append(overlap * (0.5 + 0.5 * early) * frequency)
    return float(max(values, default=0.0))


def _chunk_text_query_scores(nodes: tuple[EvidenceNode, ...] | list[EvidenceNode], query: str) -> np.ndarray:
    return np.asarray(
        [
            0.75 * _lexical_overlap(query, _parent_chunk_text(node))
            + 0.25 * _lexical_jaccard(query, _parent_chunk_text(node))
            for node in nodes
        ],
        dtype=np.float64,
    )


def _chunk_entity_salience_scores(nodes: tuple[EvidenceNode, ...] | list[EvidenceNode], query: str) -> np.ndarray:
    return np.asarray([_local_entity_salience(query, _parent_chunk_text(node)) for node in nodes], dtype=np.float64)


def _chunk_grounded_node_scores(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    query: str,
) -> np.ndarray:
    """Chunk-grounded node relevance for PAMAE mass alignment diagnostics.

    The score combines three gold-free signals:
    1. current upstream node relevance,
    2. source/parent chunk query relevance,
    3. chunk-local entity salience.

    A geometric form avoids allowing one large component to dominate when the
    other evidence that the node is a useful carrier is absent.
    """

    eps = 1e-6
    node = _normalise_component(np.asarray([max(0.0, n.relevance) for n in nodes], dtype=np.float64))
    chunk = _normalise_component(_chunk_text_query_scores(nodes, query))
    local = _normalise_component(_chunk_entity_salience_scores(nodes, query))
    if not np.any(local > 0.0):
        local = np.ones_like(chunk)
    return np.power(eps + node, 1.0 / 3.0) * np.power(eps + chunk, 1.0 / 3.0) * np.power(
        eps + local,
        1.0 / 3.0,
    )


def _title_aware_scores(nodes: tuple[EvidenceNode, ...] | list[EvidenceNode], query: str) -> np.ndarray:
    scores = []
    for node in nodes:
        title = _node_title(node)
        title_overlap = _lexical_overlap(query, title)
        title_match = _normalised_title_match(query, title)
        body_relevance = _lexical_overlap(query, f"{title} {node.text}")
        score = 0.30 * title_overlap + 0.25 * title_match + 0.45 * body_relevance
        scores.append(max(0.0, score))
    return np.asarray(scores, dtype=np.float64)


def _weights(values: dict[str, float] | None, defaults: dict[str, float]) -> dict[str, float]:
    out = dict(defaults)
    if values:
        for key, value in values.items():
            if key in out:
                out[key] = float(value)
    return out


def _query_embedding(query_metadata: dict[str, Any] | None) -> np.ndarray | None:
    if not isinstance(query_metadata, dict):
        return None
    value = query_metadata.get("query_embedding")
    if value is None:
        value = query_metadata.get("embedding")
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0:
        return None
    return arr / norm


def _semantic_scores(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    query_metadata: dict[str, Any] | None,
) -> tuple[np.ndarray, bool]:
    q_emb = _query_embedding(query_metadata)
    if q_emb is None:
        return np.zeros(len(nodes), dtype=np.float64), False
    scores: list[float] = []
    for node in nodes:
        emb = np.asarray(node.embedding, dtype=np.float64)
        if emb.shape != q_emb.shape:
            scores.append(0.0)
            continue
        norm = float(np.linalg.norm(emb))
        if norm <= 0:
            scores.append(0.0)
            continue
        cosine = float(np.dot(q_emb, emb / norm))
        scores.append(max(0.0, (cosine + 1.0) / 2.0))
    return np.asarray(scores, dtype=np.float64), True


def _entity_title_scores(nodes: tuple[EvidenceNode, ...] | list[EvidenceNode], query: str) -> np.ndarray:
    return np.asarray(
        [entity_title_grounding_score(query, _node_title(node)) for node in nodes],
        dtype=np.float64,
    )


def _combined_scores(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    query: str,
    query_metadata: dict[str, Any] | None,
    weights: dict[str, float] | None,
    defaults: dict[str, float],
    *,
    include_semantic: bool,
) -> tuple[np.ndarray, bool]:
    w = _weights(weights, defaults)
    lexical = np.asarray([_lexical_overlap(query, f"{_node_title(node)} {node.text}") for node in nodes])
    title = np.asarray([title_overlap_score(query, _node_title(node)) for node in nodes])
    entity_title = _entity_title_scores(nodes, query)
    semantic, semantic_available = _semantic_scores(nodes, query_metadata) if include_semantic else (
        np.zeros(len(nodes), dtype=np.float64),
        False,
    )
    scores = (
        w.get("lexical", 0.0) * lexical
        + w.get("title", 0.0) * title
        + w.get("entity_title", 0.0) * entity_title
        + w.get("semantic", 0.0) * semantic
    )
    return np.maximum(scores, 0.0), semantic_available


def _diagnostic_subject_title_scores(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    query: str,
    query_metadata: dict[str, Any] | None,
) -> np.ndarray:
    subject = _metadata_value(query_metadata, "s_wiki_title")
    if subject is None:
        subject = _metadata_value(query_metadata, "subj")
    base = _title_aware_scores(nodes, query)
    if subject is None:
        return base
    subject_norm = _normalise_text(str(subject))
    subject_scores = []
    for node in nodes:
        title_norm = _normalise_text(_node_title(node))
        subject_scores.append(1.0 if subject_norm and title_norm == subject_norm else 0.0)
    subject_arr = np.asarray(subject_scores, dtype=np.float64)
    return 0.30 * base + 0.70 * subject_arr


def relevance_scores(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    *,
    mode: str = "current",
    query: str = "",
    query_metadata: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    if not nodes:
        raise ValueError("nodes must not be empty")
    if mode == "current":
        return np.asarray([max(0.0, n.relevance) for n in nodes], dtype=np.float64)
    if mode == "title_aware":
        return _title_aware_scores(nodes, query)
    if mode == "entity_title_aware":
        scores, _ = _combined_scores(
            nodes,
            query,
            query_metadata,
            weights,
            {"lexical": 0.35, "title": 0.25, "entity_title": 0.40, "semantic": 0.0},
            include_semantic=False,
        )
        return scores
    if mode == "hybrid_title_semantic":
        semantic_available = _semantic_scores(nodes, query_metadata)[1]
        if not semantic_available:
            return _title_aware_scores(nodes, query)
        scores, _ = _combined_scores(
            nodes,
            query,
            query_metadata,
            weights,
            {"lexical": 0.25, "title": 0.20, "entity_title": 0.25, "semantic": 0.30},
            include_semantic=True,
        )
        return scores
    if mode == "diagnostic_subject_title":
        return _diagnostic_subject_title_scores(nodes, query, query_metadata)
    if mode == "chunk_text_query":
        return _chunk_text_query_scores(nodes, query)
    if mode == "chunk_entity_salience":
        return _chunk_entity_salience_scores(nodes, query)
    if mode == "chunk_grounded_node":
        return _chunk_grounded_node_scores(nodes, query)
    raise ValueError(f"Unknown relevance mode: {mode}")


def normalize_relevance_scores(scores: np.ndarray, smoothing: float = 1e-8) -> np.ndarray:
    scores = np.maximum(np.asarray(scores, dtype=np.float64), 0.0) + smoothing
    total = float(scores.sum())
    if total <= 0:
        return np.full(scores.shape[0], 1.0 / scores.shape[0], dtype=np.float64)
    return scores / total


def relevance_mass(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    smoothing: float = 1e-8,
    *,
    mode: str = "current",
    query: str = "",
    query_metadata: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    scores = relevance_scores(nodes, mode=mode, query=query, query_metadata=query_metadata, weights=weights)
    return normalize_relevance_scores(scores, smoothing=smoothing)


def relevance_diagnostics(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    *,
    mode: str,
    query: str,
    query_metadata: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    top_k: int = 5,
    scores: np.ndarray | None = None,
) -> dict[str, Any]:
    if scores is None:
        scores = relevance_scores(nodes, mode=mode, query=query, query_metadata=query_metadata, weights=weights)
    else:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (len(nodes),):
            raise ValueError("precomputed relevance scores must match node count")
    semantic_available = bool(_semantic_scores(nodes, query_metadata)[1]) if mode == "hybrid_title_semantic" else False
    ranked = sorted(range(len(nodes)), key=lambda i: (-float(scores[int(i)]), int(i)))[:top_k]
    return {
        "relevance_mode": mode,
        "relevance_weights": dict(weights or {}),
        "semantic_component_available": semantic_available,
        "query_title_spans": extract_query_title_spans(query),
        "top_relevance_node_ids": [nodes[int(i)].node_id for i in ranked],
        "chunk_grounded_components": chunk_grounded_component_summary(nodes, query)
        if mode in {"chunk_text_query", "chunk_entity_salience", "chunk_grounded_node"}
        else None,
    }


def chunk_grounded_component_summary(
    nodes: tuple[EvidenceNode, ...] | list[EvidenceNode],
    query: str,
) -> dict[str, Any]:
    node = _normalise_component(np.asarray([max(0.0, n.relevance) for n in nodes], dtype=np.float64))
    chunk = _normalise_component(_chunk_text_query_scores(nodes, query))
    local = _normalise_component(_chunk_entity_salience_scores(nodes, query))

    def mean(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else 0.0

    def nonzero(values: np.ndarray) -> float:
        return float(np.mean(values > 0.0)) if values.size else 0.0

    return {
        "node_query_component_mean": mean(node),
        "chunk_query_component_mean": mean(chunk),
        "local_entity_salience_component_mean": mean(local),
        "chunk_query_nonzero_rate": nonzero(chunk),
        "local_entity_salience_nonzero_rate": nonzero(local),
        "parent_chunk_fallback_self_rate": float(
            sum(1 for node_obj in nodes if _parent_chunk_text(node_obj) == str(node_obj.text or "")) / max(len(nodes), 1)
        ),
    }
