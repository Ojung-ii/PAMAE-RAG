from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode

B2_FLAT = "b2_flat"
B2_DOC_BOUNDARY_GROUPED = "b2_doc_boundary_grouped"
B2_TITLE_GROUPED = "b2_title_grouped"
B2_TITLE_MASKED = "b2_title_masked"
B2_SOURCE_ID_GROUPED = "b2_source_id_grouped"
B2_TITLE_METADATA_SEPARATED = "b2_title_metadata_separated"

BOUNDARY_TITLE_FORMATS = (
    B2_FLAT,
    B2_DOC_BOUNDARY_GROUPED,
    B2_TITLE_GROUPED,
    B2_TITLE_MASKED,
    B2_SOURCE_ID_GROUPED,
    B2_TITLE_METADATA_SEPARATED,
)

FORBIDDEN_FORMAT_LABELS = (
    "answer candidate",
    "gold evidence",
    "supporting fact",
    "correct evidence",
    "important evidence",
    "relevant evidence",
)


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


def _group_starts(nodes: Sequence[EvidenceNode]) -> list[int]:
    starts: list[int] = []
    previous: str | None = None
    for pos, node in enumerate(nodes):
        key = _source_key(node)
        if key != previous:
            starts.append(pos)
            previous = key
    return starts


def _is_group_start(pos: int, starts: Iterable[int]) -> bool:
    return int(pos) in set(int(start) for start in starts)


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def context_text_hash(texts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\n\n")
    return digest.hexdigest()


def _formatted_text(
    *,
    node: EvidenceNode,
    pos: int,
    format_name: str,
    group_starts: set[int],
    source_id_map: dict[str, str],
    group_number_by_start: dict[int, int],
) -> str:
    text = node.text
    source_key = _source_key(node)
    title = _title(node) or node.node_id
    source_id = source_id_map[source_key]
    if format_name == B2_FLAT:
        return text
    if format_name == B2_DOC_BOUNDARY_GROUPED:
        if pos in group_starts:
            return f"[Document {group_number_by_start[pos]}]\n{text}"
        return text
    if format_name == B2_TITLE_GROUPED:
        if pos in group_starts:
            return f"[Title] {title}\n{text}"
        return text
    if format_name == B2_TITLE_MASKED:
        if pos in group_starts:
            return f"[Title] [{source_id}]\n{text}"
        return text
    if format_name == B2_SOURCE_ID_GROUPED:
        if pos in group_starts:
            return f"[Source {source_id}]\n{text}"
        return text
    if format_name == B2_TITLE_METADATA_SEPARATED:
        return f"Metadata: source_title={title}\nEvidence: {text}"
    raise ValueError(f"Unknown B2 context format: {format_name}")


def format_b2_context_nodes(nodes: Sequence[EvidenceNode], *, format_name: str) -> FormattedContext:
    if format_name not in BOUNDARY_TITLE_FORMATS:
        raise ValueError(f"Unknown B2 context format: {format_name}")
    source_id_map = _source_ids(nodes)
    starts = _group_starts(nodes)
    start_set = set(starts)
    group_number_by_start = {start: idx + 1 for idx, start in enumerate(starts)}
    formatted: list[EvidenceNode] = []
    for pos, node in enumerate(nodes):
        formatted_text = _formatted_text(
            node=node,
            pos=pos,
            format_name=format_name,
            group_starts=start_set,
            source_id_map=source_id_map,
            group_number_by_start=group_number_by_start,
        )
        lower = formatted_text.lower()
        if any(label in lower for label in FORBIDDEN_FORMAT_LABELS):
            raise ValueError(f"Forbidden context label emitted by {format_name}")
        metadata = dict(node.metadata)
        metadata["context_format_name"] = format_name
        metadata["source_key"] = _source_key(node)
        metadata["source_id"] = source_id_map[_source_key(node)]
        metadata["format_group_start"] = bool(pos in start_set)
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
        "uses_actual_title_text": format_name in {B2_TITLE_GROUPED, B2_TITLE_METADATA_SEPARATED},
        "uses_answer_or_gold": False,
    }
    return FormattedContext(nodes=tuple(formatted), diagnostics=diagnostics)


def title_texts(nodes: Sequence[EvidenceNode]) -> list[str]:
    return [_title(node) for node in nodes if _title(node)]
