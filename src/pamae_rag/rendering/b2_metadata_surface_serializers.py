from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.graph.content_graph import ContentGraphIndex, build_content_graph_index, normalize_content_text

B2_FLAT = "b2_flat"
B2_TITLE_GROUPED = "b2_title_grouped"
B2_TITLE_MASKED = "b2_title_masked"
B2_CHUNK_ENTITY_HEADER = "b2_chunk_entity_header"
B2_SOURCE_PATH_HEADER = "b2_source_path_header"
B2_ENTITY_PLUS_SOURCE_HEADER = "b2_entity_plus_source_header"
B2_TITLE_PLUS_ENTITY_HEADER = "b2_title_plus_entity_header"

METADATA_SURFACE_FORMATS = (
    B2_FLAT,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_CHUNK_ENTITY_HEADER,
    B2_SOURCE_PATH_HEADER,
    B2_ENTITY_PLUS_SOURCE_HEADER,
    B2_TITLE_PLUS_ENTITY_HEADER,
)

TITLE_FORMATS = {B2_TITLE_GROUPED, B2_TITLE_PLUS_ENTITY_HEADER}
ENTITY_FORMATS = {B2_CHUNK_ENTITY_HEADER, B2_ENTITY_PLUS_SOURCE_HEADER, B2_TITLE_PLUS_ENTITY_HEADER}
ENTITY_HEADER_LIMIT = 5

FORBIDDEN_FORMAT_LABELS = (
    "answer candidate",
    "gold evidence",
    "supporting fact",
    "correct evidence",
    "important evidence",
    "relevant evidence",
)


@dataclass(frozen=True)
class EntityHeader:
    entities: tuple[str, ...]
    available_entity_count: int
    truncated: bool


@dataclass(frozen=True)
class FormattedContext:
    nodes: tuple[EvidenceNode, ...]
    diagnostics: dict[str, object]


@dataclass(frozen=True)
class MetadataSurfaceCache:
    entity_headers: dict[str, EntityHeader]
    content_graph_title_metadata_used: bool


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


def _group_starts(nodes: Sequence[EvidenceNode]) -> list[int]:
    starts: list[int] = []
    previous: str | None = None
    for pos, node in enumerate(nodes):
        key = _source_key(node)
        if key != previous:
            starts.append(pos)
            previous = key
    return starts


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def context_text_hash(texts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\n\n")
    return digest.hexdigest()


def _normalized_equals(left: object, right: object) -> bool:
    return normalize_content_text(str(left)) == normalize_content_text(str(right)) and bool(normalize_content_text(str(left)))


def _source_path_value(node: EvidenceNode, source_id: str) -> tuple[str, bool]:
    title = _title(node)
    for key in ("source_path", "document_path", "section_path", "source_id", "document_id", "doc_id", "corpus_index"):
        value = node.metadata.get(key)
        if value is None or str(value).strip() == "":
            continue
        rendered = str(value).strip()
        return rendered, _normalized_equals(rendered, title)
    return source_id, False


def _entity_surface_index(nodes: Sequence[EvidenceNode]) -> tuple[dict[str, EntityHeader], ContentGraphIndex]:
    index = build_content_graph_index(tuple(nodes))
    by_entity_id = {entity.entity_id: entity for entity in index.entities}
    per_node: dict[str, dict[str, tuple[int, str, str]]] = defaultdict(dict)
    for mention in index.mentions:
        entity = by_entity_id.get(mention.entity_id)
        canonical = entity.canonical if entity else normalize_content_text(mention.surface)
        previous = per_node[mention.node_id].get(mention.entity_id)
        candidate = (int(mention.char_start), str(mention.surface), str(canonical))
        if previous is None or candidate < previous:
            per_node[mention.node_id][mention.entity_id] = candidate

    headers: dict[str, EntityHeader] = {}
    for node in nodes:
        ordered = sorted(per_node.get(node.node_id, {}).values(), key=lambda item: (item[0], item[2], item[1]))
        surfaces = tuple(surface for _start, surface, _canonical in ordered)
        limited = surfaces[:ENTITY_HEADER_LIMIT]
        headers[node.node_id] = EntityHeader(
            entities=limited,
            available_entity_count=len(surfaces),
            truncated=len(surfaces) > ENTITY_HEADER_LIMIT,
        )
    return headers, index


def build_metadata_surface_cache(nodes: Sequence[EvidenceNode]) -> MetadataSurfaceCache:
    entity_headers, content_index = _entity_surface_index(tuple(nodes))
    return MetadataSurfaceCache(
        entity_headers=entity_headers,
        content_graph_title_metadata_used=bool(content_index.diagnostics.get("content_graph_title_metadata_used", False)),
    )


def _entity_line(header: EntityHeader) -> str:
    entities = "; ".join(header.entities) if header.entities else "none"
    return f"Entities: {entities}"


def _format_text(
    *,
    node: EvidenceNode,
    pos: int,
    format_name: str,
    group_starts: set[int],
    source_id_map: dict[str, str],
    group_number_by_start: dict[int, int],
    entity_headers: dict[str, EntityHeader],
) -> tuple[str, bool]:
    text = node.text
    source_key = _source_key(node)
    title = _title(node) or node.node_id
    source_id = source_id_map[source_key]
    source_value, source_equals_title = _source_path_value(node, source_id)
    entity_header = entity_headers.get(node.node_id, EntityHeader(entities=(), available_entity_count=0, truncated=False))

    if format_name == B2_FLAT:
        return text, False
    if format_name == B2_TITLE_GROUPED:
        if pos in group_starts:
            return f"[Title] {title}\n{text}", False
        return text, False
    if format_name == B2_TITLE_MASKED:
        if pos in group_starts:
            return f"[Title] [TITLE_MASKED]\n{text}", False
        return text, False
    if format_name == B2_CHUNK_ENTITY_HEADER:
        return f"{_entity_line(entity_header)}\nText: {text}", False
    if format_name == B2_SOURCE_PATH_HEADER:
        return f"Source: {source_value}\nText: {text}", source_equals_title
    if format_name == B2_ENTITY_PLUS_SOURCE_HEADER:
        return f"Source: {source_value}\n{_entity_line(entity_header)}\nText: {text}", source_equals_title
    if format_name == B2_TITLE_PLUS_ENTITY_HEADER:
        return f"Title: {title}\n{_entity_line(entity_header)}\nText: {text}", False
    raise ValueError(f"Unknown B2 metadata surface format: {format_name}")


def format_b2_metadata_surface_context_nodes(
    nodes: Sequence[EvidenceNode],
    *,
    format_name: str,
    graph_nodes: Sequence[EvidenceNode] | None = None,
    surface_cache: MetadataSurfaceCache | None = None,
) -> FormattedContext:
    if format_name not in METADATA_SURFACE_FORMATS:
        raise ValueError(f"Unknown B2 metadata surface format: {format_name}")
    if surface_cache is None:
        index_nodes = tuple(graph_nodes) if graph_nodes is not None else tuple(nodes)
        surface_cache = build_metadata_surface_cache(index_nodes)
    entity_headers = surface_cache.entity_headers
    source_id_map = _source_ids(nodes)
    starts = _group_starts(nodes)
    start_set = set(starts)
    group_number_by_start = {start: idx + 1 for idx, start in enumerate(starts)}
    formatted: list[EvidenceNode] = []
    source_path_equals_title_count = 0
    truncated_count = 0
    entity_counts: list[int] = []

    for pos, node in enumerate(nodes):
        formatted_text, source_equals_title = _format_text(
            node=node,
            pos=pos,
            format_name=format_name,
            group_starts=start_set,
            source_id_map=source_id_map,
            group_number_by_start=group_number_by_start,
            entity_headers=entity_headers,
        )
        lower = formatted_text.lower()
        if any(label in lower for label in FORBIDDEN_FORMAT_LABELS):
            raise ValueError(f"Forbidden context label emitted by {format_name}")
        entity_header = entity_headers.get(node.node_id, EntityHeader(entities=(), available_entity_count=0, truncated=False))
        source_path_equals_title_count += int(source_equals_title)
        truncated_count += int(entity_header.truncated)
        entity_counts.append(len(entity_header.entities))
        metadata = dict(node.metadata)
        metadata["context_format_name"] = format_name
        metadata["source_key"] = _source_key(node)
        metadata["source_id"] = source_id_map[_source_key(node)]
        metadata["format_group_start"] = bool(pos in start_set)
        metadata["metadata_surface_entities"] = list(entity_header.entities)
        metadata["metadata_surface_entity_count"] = len(entity_header.entities)
        metadata["metadata_surface_entity_available_count"] = entity_header.available_entity_count
        metadata["metadata_surface_entity_truncated"] = entity_header.truncated
        metadata["source_path_equals_title"] = bool(source_equals_title)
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
        "group_count": len(starts),
        "source_count": len(source_id_map),
        "context_text_hash": context_text_hash(node.text for node in formatted),
        "context_tokens": sum(node.token_count for node in formatted),
        "uses_actual_title_text": format_name in TITLE_FORMATS,
        "uses_entity_header": format_name in ENTITY_FORMATS,
        "uses_query_specific_metadata_selection": False,
        "uses_answer_or_gold": False,
        "entity_count_mean": float(sum(entity_counts) / len(entity_counts)) if entity_counts else 0.0,
        "entity_header_truncated": bool(truncated_count),
        "entity_header_truncation_count": truncated_count,
        "source_path_equals_title_count": source_path_equals_title_count,
        "source_path_equals_title_rate": float(source_path_equals_title_count / len(nodes)) if nodes else 0.0,
        "content_graph_title_metadata_used": bool(surface_cache.content_graph_title_metadata_used),
    }
    return FormattedContext(nodes=tuple(formatted), diagnostics=diagnostics)


def title_texts(nodes: Sequence[EvidenceNode]) -> list[str]:
    return [_title(node) for node in nodes if _title(node)]


def entity_header_texts(nodes: Sequence[EvidenceNode], *, graph_nodes: Sequence[EvidenceNode] | None = None) -> list[str]:
    index_nodes = tuple(graph_nodes) if graph_nodes is not None else tuple(nodes)
    entity_headers, _index = _entity_surface_index(index_nodes)
    values: list[str] = []
    for node in nodes:
        values.extend(entity_headers.get(node.node_id, EntityHeader(entities=(), available_entity_count=0, truncated=False)).entities)
    return values
