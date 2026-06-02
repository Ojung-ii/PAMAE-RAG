from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from pamae_rag.data.schema import EvidenceNode

B2_FLAT_ORIGINAL = "b2_flat_original"
B2_TITLE_GROUPED = "b2_title_grouped"
B2_PATH_GROUPED = "b2_path_grouped"
B2_COMPACT_EVIDENCE_BLOCKS = "b2_compact_evidence_blocks"
B2_NUMBERED_EVIDENCE_BLOCKS = "b2_numbered_evidence_blocks"

B2_CONTEXT_FORMATS = {
    B2_FLAT_ORIGINAL,
    B2_TITLE_GROUPED,
    B2_PATH_GROUPED,
    B2_COMPACT_EVIDENCE_BLOCKS,
    B2_NUMBERED_EVIDENCE_BLOCKS,
}


@dataclass(frozen=True)
class FormattedContextNode:
    node_id: str
    text: str
    token_count: int
    node_type: str
    metadata: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "text": self.text,
            "token_count": self.token_count,
            "node_type": self.node_type,
            "metadata": dict(self.metadata),
        }


def context_text_hash(texts: Iterable[str]) -> str:
    payload = "\n\n".join(str(text) for text in texts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _title(node: EvidenceNode) -> str:
    title = node.metadata.get("title")
    return str(title) if title else str(node.node_id)


def _tokens(text: str) -> int:
    return max(1, len(str(text).split()))


def _role_for_node(node: EvidenceNode, diagnostics: dict[str, Any]) -> str:
    node_id = str(node.node_id)
    medoids = {str(value) for value in diagnostics.get("anchor_node_ids", [])}
    support_tree = {
        str(value)
        for key in ("support_tree_chunk_ids", "refined_support_tree_node_ids")
        for value in diagnostics.get(key, [])
    }
    shell1 = {
        str(value)
        for key in ("shell1_chunk_ids", "rendered_shell1_chunk_ids")
        for value in diagnostics.get(key, [])
    }
    if node_id in medoids:
        return "Medoid"
    if node_id in support_tree:
        return "Support path"
    if node_id in shell1:
        return "Nearby evidence"
    return "Nearby evidence"


def _format_text(
    *,
    node: EvidenceNode,
    rank: int,
    format_name: str,
    previous_title: str | None,
    previous_role: str | None,
    diagnostics: dict[str, Any],
) -> tuple[str, str | None]:
    title = _title(node)
    text = str(node.text)
    if format_name == B2_FLAT_ORIGINAL:
        return text, previous_role
    if format_name == B2_TITLE_GROUPED:
        prefix = f"[Title] {title}\n" if title != previous_title else ""
        return f"{prefix}{text}", previous_role
    if format_name == B2_PATH_GROUPED:
        role = _role_for_node(node, diagnostics)
        prefix = f"[{role}]\n" if role != previous_role else ""
        return f"{prefix}{title}\n{text}", role
    if format_name == B2_COMPACT_EVIDENCE_BLOCKS:
        return f"Document: {title}\nEvidence: {text}", previous_role
    if format_name == B2_NUMBERED_EVIDENCE_BLOCKS:
        return f"Evidence {rank}. ({title}) {text}", previous_role
    raise ValueError(f"Unknown B2 context format: {format_name}")


def serialize_b2_context_nodes(
    *,
    nodes: Sequence[EvidenceNode],
    context_node_ids: Sequence[str],
    format_name: str,
    diagnostics: dict[str, Any] | None = None,
) -> list[FormattedContextNode]:
    if format_name not in B2_CONTEXT_FORMATS:
        raise ValueError(f"Unknown B2 context format: {format_name}")
    by_id = {str(node.node_id): node for node in nodes}
    out: list[FormattedContextNode] = []
    previous_title: str | None = None
    previous_role: str | None = None
    diag = diagnostics or {}
    for rank, node_id in enumerate(context_node_ids, start=1):
        node = by_id.get(str(node_id))
        if node is None:
            continue
        text, previous_role = _format_text(
            node=node,
            rank=rank,
            format_name=format_name,
            previous_title=previous_title,
            previous_role=previous_role,
            diagnostics=diag,
        )
        previous_title = _title(node)
        metadata = dict(node.metadata)
        metadata["context_format_name"] = format_name
        metadata["source_node_id"] = str(node.node_id)
        out.append(
            FormattedContextNode(
                node_id=str(node.node_id),
                text=text,
                token_count=_tokens(text),
                node_type=str(node.node_type),
                metadata=metadata,
            )
        )
    return out


__all__ = [
    "B2_COMPACT_EVIDENCE_BLOCKS",
    "B2_CONTEXT_FORMATS",
    "B2_FLAT_ORIGINAL",
    "B2_NUMBERED_EVIDENCE_BLOCKS",
    "B2_PATH_GROUPED",
    "B2_TITLE_GROUPED",
    "FormattedContextNode",
    "context_text_hash",
    "serialize_b2_context_nodes",
]
