from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from math import inf
from typing import Iterable, Mapping, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.graph.content_graph import ContentGraphIndex, build_content_graph_index, normalize_content_text

B2_FLAT = "b2_flat"
B2_TITLE_GROUPED = "b2_title_grouped"
B2_TITLE_MASKED = "b2_title_masked"
B2_GROUNDING_ENTITY_HEADER = "b2_grounding_entity_header"
B2_GROUNDING_ENTITY_PLUS_SOURCE_ID = "b2_grounding_entity_plus_source_id"
B2_PATH_ROLE_GROUNDING_HEADER = "b2_path_role_grounding_header"
B2_TITLE_PLUS_GROUNDING_ENTITY = "b2_title_plus_grounding_entity"

GRAPH_GROUNDED_FORMATS = (
    B2_FLAT,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_PLUS_GROUNDING_ENTITY,
)

TITLE_FORMATS = {B2_TITLE_GROUPED, B2_TITLE_PLUS_GROUNDING_ENTITY}
GROUNDING_FORMATS = {
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
    B2_TITLE_PLUS_GROUNDING_ENTITY,
}
GROUNDING_ONLY_FORMATS = {
    B2_GROUNDING_ENTITY_HEADER,
    B2_GROUNDING_ENTITY_PLUS_SOURCE_ID,
    B2_PATH_ROLE_GROUNDING_HEADER,
}

MAX_GROUNDING_ENTITIES_PER_CHUNK = 2

FORBIDDEN_FORMAT_LABELS = (
    "answer candidate",
    "gold evidence",
    "supporting fact",
    "correct evidence",
    "important evidence",
    "relevant evidence",
)


@dataclass(frozen=True)
class ChunkEntityMention:
    entity_id: str
    surface: str
    canonical: str
    char_start: int


@dataclass(frozen=True)
class GroundingHeader:
    entities: tuple[str, ...]
    available_entity_count: int
    truncated: bool
    role: str
    source: str
    nearest_tree_node_id: str | None


@dataclass(frozen=True)
class GraphGroundingCache:
    headers: dict[str, GroundingHeader]
    local_entities: dict[str, tuple[str, ...]]
    titles: dict[str, str]
    source_ids: dict[str, str]
    content_graph_title_metadata_used: bool


@dataclass(frozen=True)
class FormattedContext:
    nodes: tuple[EvidenceNode, ...]
    diagnostics: dict[str, object]


def _title(node: EvidenceNode) -> str:
    value = node.metadata.get("title") or node.metadata.get("source_title") or ""
    return str(value).strip()


def _source_key(node: EvidenceNode) -> str:
    title = _title(node)
    if title:
        return f"title:{title}"
    source = node.metadata.get("source_id") or node.metadata.get("document_id") or node.metadata.get("corpus_index")
    if source is not None:
        return f"source:{source}"
    return f"node:{node.node_id}"


def _source_ids(nodes: Sequence[EvidenceNode]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in nodes:
        key = _source_key(node)
        if key not in mapping:
            mapping[key] = f"DOC_{len(mapping) + 1:03d}"
    return mapping


def _group_starts(nodes: Sequence[EvidenceNode]) -> set[int]:
    starts: set[int] = set()
    previous: str | None = None
    for pos, node in enumerate(nodes):
        key = _source_key(node)
        if key != previous:
            starts.add(pos)
            previous = key
    return starts


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def _normalized_tokens(text: str) -> list[str]:
    return normalize_content_text(text).split()


def _contains_normalized_phrase(haystack: str, phrase: str) -> bool:
    phrase_tokens = _normalized_tokens(phrase)
    if not phrase_tokens:
        return False
    haystack_tokens = _normalized_tokens(haystack)
    width = len(phrase_tokens)
    return any(haystack_tokens[pos : pos + width] == phrase_tokens for pos in range(0, len(haystack_tokens) - width + 1))


def context_text_hash(texts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\n\n")
    return digest.hexdigest()


def _entity_mentions_by_chunk(nodes: Sequence[EvidenceNode], index: ContentGraphIndex) -> dict[str, tuple[ChunkEntityMention, ...]]:
    by_entity_id = {entity.entity_id: entity for entity in index.entities}
    per_node: dict[str, dict[str, ChunkEntityMention]] = defaultdict(dict)
    node_ids = {str(node.node_id) for node in nodes}
    for mention in index.mentions:
        if mention.node_id not in node_ids:
            continue
        entity = by_entity_id.get(mention.entity_id)
        canonical = str(entity.canonical if entity is not None else normalize_content_text(mention.surface))
        candidate = ChunkEntityMention(
            entity_id=str(mention.entity_id),
            surface=str(mention.surface),
            canonical=canonical,
            char_start=int(mention.char_start),
        )
        current = per_node[mention.node_id].get(mention.entity_id)
        if current is None or (candidate.char_start, candidate.canonical, candidate.surface) < (
            current.char_start,
            current.canonical,
            current.surface,
        ):
            per_node[mention.node_id][mention.entity_id] = candidate
    return {
        node.node_id: tuple(
            sorted(
                per_node.get(node.node_id, {}).values(),
                key=lambda item: (item.char_start, item.canonical, item.surface),
            )
        )
        for node in nodes
    }


def _role_for(node_id: str, *, anchor_ids: set[str], roles_by_node_id: Mapping[str, Mapping[str, object]]) -> str:
    role = str(roles_by_node_id.get(node_id, {}).get("role", ""))
    if node_id in anchor_ids or role == "medoid":
        return "medoid"
    if role in {"anchor_medoid_path", "medoid_medoid_path", "strict_tree"}:
        return "support_path"
    if role == "shell1":
        return "shell_neighbor"
    return "support_path" if role else "unknown"


def _tree_order(
    nodes: Sequence[EvidenceNode],
    *,
    support_tree_node_ids: set[str],
    roles_by_node_id: Mapping[str, Mapping[str, object]],
) -> dict[str, int]:
    def key(node: EvidenceNode) -> tuple[int, int, str]:
        role = roles_by_node_id.get(node.node_id, {})
        priority = int(role.get("role_priority", 9)) if role else 9
        position = int(role.get("path_position", 10**9)) if role else 10**9
        return priority, position, str(node.node_id)

    ordered = [
        node.node_id
        for node in sorted(nodes, key=key)
        if str(node.node_id) in support_tree_node_ids and str(getattr(node, "node_type", "chunk")) == "chunk"
    ]
    return {node_id: pos for pos, node_id in enumerate(ordered)}


def _distance(
    source: str,
    target: str,
    *,
    index_by_node_id: Mapping[str, int],
    distance_matrix: np.ndarray | None,
) -> float:
    if distance_matrix is None:
        return inf
    left = index_by_node_id.get(source)
    right = index_by_node_id.get(target)
    if left is None or right is None:
        return inf
    value = float(distance_matrix[int(left), int(right)])
    return value if np.isfinite(value) else inf


def _nearest_tree_node(
    node_id: str,
    *,
    support_tree_node_ids: set[str],
    tree_order: Mapping[str, int],
    index_by_node_id: Mapping[str, int],
    distance_matrix: np.ndarray | None,
) -> str | None:
    if node_id in support_tree_node_ids:
        return node_id
    if not support_tree_node_ids:
        return None
    return min(
        support_tree_node_ids,
        key=lambda other: (
            _distance(node_id, other, index_by_node_id=index_by_node_id, distance_matrix=distance_matrix),
            int(tree_order.get(other, 10**9)),
            other,
        ),
    )


def _surface_for_entity(mentions: Sequence[ChunkEntityMention], entity_id: str) -> str | None:
    for mention in mentions:
        if mention.entity_id == entity_id:
            return mention.surface
    return None


def _entity_rank(
    entity_id: str,
    *,
    mentions: Sequence[ChunkEntityMention],
    shared_with_tree: bool,
    other_tree_order: int,
) -> tuple[int, int, int, str]:
    mention = next((item for item in mentions if item.entity_id == entity_id), None)
    appears = mention is not None
    char_start = int(mention.char_start) if mention is not None else 10**9
    canonical = str(mention.canonical) if mention is not None else entity_id
    return (0 if shared_with_tree else 1, other_tree_order, 0 if appears else 1, char_start, canonical)


def _select_grounding_entities(
    *,
    node: EvidenceNode,
    role: str,
    mentions_by_node: Mapping[str, tuple[ChunkEntityMention, ...]],
    support_tree_node_ids: set[str],
    tree_order: Mapping[str, int],
    nearest_tree_node_id: str | None,
    forbidden_surfaces: set[str] | None = None,
) -> tuple[tuple[str, ...], int, bool, str]:
    mentions = mentions_by_node.get(node.node_id, ())
    local_ids = {mention.entity_id for mention in mentions}
    selected_ids: list[str] = []
    source = "chunk_local_entities"

    def add_shared(other_node_id: str | None, *, source_name: str) -> None:
        nonlocal source
        if not other_node_id:
            return
        other_ids = {mention.entity_id for mention in mentions_by_node.get(other_node_id, ())}
        shared = sorted(
            local_ids & other_ids,
            key=lambda entity_id: _entity_rank(
                entity_id,
                mentions=mentions,
                shared_with_tree=True,
                other_tree_order=int(tree_order.get(other_node_id, 10**9)),
            ),
        )
        if shared:
            source = source_name
            selected_ids.extend(shared)

    if role == "shell_neighbor":
        add_shared(nearest_tree_node_id, source_name="shell_to_tree_shared_entity")
        if not selected_ids:
            ordered_tree = sorted(support_tree_node_ids, key=lambda other: (int(tree_order.get(other, 10**9)), other))
            for other_node_id in ordered_tree:
                add_shared(other_node_id, source_name="shell_to_rendered_tree_shared_entity")
                if selected_ids:
                    break
    else:
        ordered_tree = sorted(support_tree_node_ids, key=lambda other: (int(tree_order.get(other, 10**9)), other))
        for other_node_id in ordered_tree:
            if other_node_id == node.node_id:
                continue
            add_shared(other_node_id, source_name="support_tree_shared_entity")
            if selected_ids:
                break

    if not selected_ids:
        source = "chunk_local_entities"
        selected_ids = [mention.entity_id for mention in mentions]

    deduped_ids = list(dict.fromkeys(selected_ids))
    forbidden = {normalize_content_text(value) for value in (forbidden_surfaces or set()) if normalize_content_text(value)}
    surfaces = tuple(
        surface
        for entity_id in deduped_ids
        if (surface := _surface_for_entity(mentions, entity_id)) is not None
        and not any(_contains_normalized_phrase(surface, value) for value in forbidden)
    )
    limited_values = list(surfaces[:MAX_GROUNDING_ENTITIES_PER_CHUNK])
    for forbidden_value in forbidden:
        while limited_values and _contains_normalized_phrase("; ".join(limited_values), forbidden_value):
            limited_values.pop()
    limited = tuple(limited_values)
    return limited, len(surfaces), len(surfaces) > MAX_GROUNDING_ENTITIES_PER_CHUNK, source


def build_graph_grounding_cache(
    nodes: Sequence[EvidenceNode],
    *,
    support_tree_node_ids: Iterable[str] = (),
    roles_by_node_id: Mapping[str, Mapping[str, object]] | None = None,
    anchor_node_ids: Iterable[str] = (),
    distance_matrix: np.ndarray | None = None,
) -> GraphGroundingCache:
    node_tuple = tuple(nodes)
    index = build_content_graph_index(node_tuple)
    mentions_by_node = _entity_mentions_by_chunk(node_tuple, index)
    roles = roles_by_node_id or {}
    support_tree_ids = {str(node_id) for node_id in support_tree_node_ids}
    anchors = {str(node_id) for node_id in anchor_node_ids}
    tree_order = _tree_order(node_tuple, support_tree_node_ids=support_tree_ids, roles_by_node_id=roles)
    index_by_node_id = {str(node.node_id): idx for idx, node in enumerate(node_tuple)}
    source_id_by_key = _source_ids(node_tuple)
    titles = {str(node.node_id): _title(node) for node in node_tuple}
    source_ids = {str(node.node_id): source_id_by_key[_source_key(node)] for node in node_tuple}
    headers: dict[str, GroundingHeader] = {}
    local_entities: dict[str, tuple[str, ...]] = {}

    for node in node_tuple:
        node_id = str(node.node_id)
        mentions = mentions_by_node.get(node_id, ())
        local_entities[node_id] = tuple(mention.surface for mention in mentions)
        role = _role_for(node_id, anchor_ids=anchors, roles_by_node_id=roles)
        nearest = _nearest_tree_node(
            node_id,
            support_tree_node_ids=support_tree_ids,
            tree_order=tree_order,
            index_by_node_id=index_by_node_id,
            distance_matrix=distance_matrix,
        )
        entities, available_count, truncated, source = _select_grounding_entities(
            node=node,
            role=role,
            mentions_by_node=mentions_by_node,
            support_tree_node_ids=support_tree_ids,
            tree_order=tree_order,
            nearest_tree_node_id=nearest,
            forbidden_surfaces={_title(node)},
        )
        headers[node_id] = GroundingHeader(
            entities=entities,
            available_entity_count=available_count,
            truncated=truncated,
            role=role,
            source=source,
            nearest_tree_node_id=nearest,
        )

    return GraphGroundingCache(
        headers=headers,
        local_entities=local_entities,
        titles=titles,
        source_ids=source_ids,
        content_graph_title_metadata_used=bool(index.diagnostics.get("content_graph_title_metadata_used", False)),
    )


def _grounding_line(header: GroundingHeader) -> str:
    entities = "; ".join(header.entities) if header.entities else "none"
    return f"Grounding: {entities}"


def _format_text(
    *,
    node: EvidenceNode,
    pos: int,
    format_name: str,
    group_starts: set[int],
    cache: GraphGroundingCache,
) -> str:
    text = node.text
    title = cache.titles.get(node.node_id) or node.node_id
    source_id = cache.source_ids.get(node.node_id, "DOC_000")
    header = cache.headers.get(
        node.node_id,
        GroundingHeader(entities=(), available_entity_count=0, truncated=False, role="unknown", source="none", nearest_tree_node_id=None),
    )
    if format_name == B2_FLAT:
        return text
    if format_name == B2_TITLE_GROUPED:
        if pos in group_starts:
            return f"[Title] {title}\n{text}"
        return text
    if format_name == B2_TITLE_MASKED:
        if pos in group_starts:
            return f"[Title] [TITLE_MASKED]\n{text}"
        return text
    if format_name == B2_GROUNDING_ENTITY_HEADER:
        return f"{_grounding_line(header)}\nText: {text}"
    if format_name == B2_GROUNDING_ENTITY_PLUS_SOURCE_ID:
        return f"Source: {source_id}\n{_grounding_line(header)}\nText: {text}"
    if format_name == B2_PATH_ROLE_GROUNDING_HEADER:
        return f"Role: {header.role}\n{_grounding_line(header)}\nText: {text}"
    if format_name == B2_TITLE_PLUS_GROUNDING_ENTITY:
        return f"Title: {title}\n{_grounding_line(header)}\nText: {text}"
    raise ValueError(f"Unknown graph-grounded format: {format_name}")


def format_b2_graph_grounded_context_nodes(
    nodes: Sequence[EvidenceNode],
    *,
    format_name: str,
    grounding_cache: GraphGroundingCache,
) -> FormattedContext:
    if format_name not in GRAPH_GROUNDED_FORMATS:
        raise ValueError(f"Unknown graph-grounded format: {format_name}")
    starts = _group_starts(nodes)
    formatted: list[EvidenceNode] = []
    grounding_counts: list[int] = []
    truncated_count = 0
    missing_count = 0
    title_leak_count = 0

    for pos, node in enumerate(nodes):
        formatted_text = _format_text(node=node, pos=pos, format_name=format_name, group_starts=starts, cache=grounding_cache)
        lower = formatted_text.lower()
        if any(label in lower for label in FORBIDDEN_FORMAT_LABELS):
            raise ValueError(f"Forbidden context label emitted by {format_name}")
        header = grounding_cache.headers.get(
            node.node_id,
            GroundingHeader(entities=(), available_entity_count=0, truncated=False, role="unknown", source="none", nearest_tree_node_id=None),
        )
        grounding_counts.append(len(header.entities))
        truncated_count += int(header.truncated)
        missing_count += int(not header.entities)
        if format_name in GROUNDING_ONLY_FORMATS:
            title = grounding_cache.titles.get(node.node_id, "")
            header_parts: list[str] = []
            for line in formatted_text.splitlines():
                if line.startswith("Text:"):
                    break
                header_parts.append(line)
            header_lines = "\n".join(header_parts)
            if title and _contains_normalized_phrase(header_lines, title):
                title_leak_count += 1
        metadata = dict(node.metadata)
        metadata.update(
            {
                "context_format_name": format_name,
                "graph_grounding_entities": list(header.entities),
                "graph_grounding_entity_count": len(header.entities),
                "graph_grounding_available_entity_count": header.available_entity_count,
                "graph_grounding_entity_truncated": header.truncated,
                "graph_grounding_role": header.role,
                "graph_grounding_source": header.source,
                "graph_grounding_nearest_tree_node_id": header.nearest_tree_node_id,
                "graph_grounding_source_id": grounding_cache.source_ids.get(node.node_id),
            }
        )
        formatted.append(
            EvidenceNode(
                node_id=node.node_id,
                text=formatted_text,
                embedding=np.zeros(1, dtype=np.float64),
                relevance=node.relevance,
                token_count=_token_count(formatted_text),
                node_type=node.node_type,
                is_anchor_candidate=node.is_anchor_candidate,
                metadata=metadata,
            )
        )

    diagnostics = {
        "context_format_name": format_name,
        "selected_chunk_ids": [node.node_id for node in nodes],
        "selected_chunk_order": [node.node_id for node in nodes],
        "context_text_hash": context_text_hash(node.text for node in formatted),
        "context_tokens": sum(node.token_count for node in formatted),
        "uses_actual_title_text": format_name in TITLE_FORMATS,
        "uses_graph_grounding_entities": format_name in GROUNDING_FORMATS,
        "uses_query_specific_semantic_scoring": False,
        "uses_answer_or_gold": False,
        "grounding_entity_count_mean": float(sum(grounding_counts) / len(grounding_counts)) if grounding_counts else 0.0,
        "grounding_entity_truncated": bool(truncated_count),
        "grounding_entity_truncation_count": truncated_count,
        "grounding_missing_count": missing_count,
        "grounding_missing_rate": float(missing_count / len(nodes)) if nodes else 0.0,
        "grounding_only_title_leak_count": title_leak_count,
        "content_graph_title_metadata_used": bool(grounding_cache.content_graph_title_metadata_used),
        "max_grounding_entities_per_chunk": MAX_GROUNDING_ENTITIES_PER_CHUNK,
    }
    return FormattedContext(nodes=tuple(formatted), diagnostics=diagnostics)


def title_texts(nodes: Sequence[EvidenceNode]) -> list[str]:
    return [_title(node) for node in nodes if _title(node)]


def grounding_entity_texts(nodes: Sequence[EvidenceNode], *, grounding_cache: GraphGroundingCache) -> list[str]:
    values: list[str] = []
    for node in nodes:
        values.extend(grounding_cache.headers.get(node.node_id, GroundingHeader((), 0, False, "unknown", "none", None)).entities)
    return values


__all__ = [
    "B2_FLAT",
    "B2_GROUNDING_ENTITY_HEADER",
    "B2_GROUNDING_ENTITY_PLUS_SOURCE_ID",
    "B2_PATH_ROLE_GROUNDING_HEADER",
    "B2_TITLE_GROUPED",
    "B2_TITLE_MASKED",
    "B2_TITLE_PLUS_GROUNDING_ENTITY",
    "GRAPH_GROUNDED_FORMATS",
    "GROUNDING_ONLY_FORMATS",
    "MAX_GROUNDING_ENTITIES_PER_CHUNK",
    "GraphGroundingCache",
    "GroundingHeader",
    "build_graph_grounding_cache",
    "context_text_hash",
    "format_b2_graph_grounded_context_nodes",
    "grounding_entity_texts",
    "title_texts",
]
