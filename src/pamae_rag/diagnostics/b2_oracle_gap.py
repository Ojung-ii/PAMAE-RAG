from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.eval.support_facts import resolve_support_facts, support_facts_from_metadata
from pamae_rag.qa.metrics import gold_answers, normalize_answer


ORACLE_VARIANTS = {
    "gold_support_oracle",
    "answer_containing_oracle",
    "answer_copy_oracle",
    "b2_candidate_pool_answer_oracle",
    "b2_candidate_pool_gold_oracle",
    "b2_rendered_answer_oracle",
}
NON_ORACLE_VARIANTS = {"current_renderer", "tree_shell1_semantic_query_order"}

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")


@dataclass(frozen=True)
class OracleContext:
    context_nodes: tuple[EvidenceNode, ...]
    available: bool
    diagnostics: dict[str, Any]


def is_oracle_variant(variant: str) -> bool:
    return variant in ORACLE_VARIANTS


def adoption_comparison_variants(variants: Iterable[str]) -> tuple[str, ...]:
    return tuple(variant for variant in variants if variant not in ORACLE_VARIANTS)


def same_query_order(variant_rows: dict[str, Sequence[dict[str, Any]]]) -> bool:
    expected: list[str] | None = None
    for rows in variant_rows.values():
        ids = [str(row.get("query_id")) for row in rows]
        if expected is None:
            expected = ids
        elif ids != expected:
            return False
    return True


def _sentences(text: str) -> list[str]:
    return [" ".join(match.group(0).split()) for match in _SENTENCE_RE.finditer(str(text)) if match.group(0).strip()]


def _contains_answer(text: str, answers: Iterable[str]) -> bool:
    norm = normalize_answer(text)
    if not norm:
        return False
    padded = f" {norm} "
    return any((ans_norm := normalize_answer(answer)) and f" {ans_norm} " in padded for answer in answers)


def answer_containing_node_ids(example: QueryExample, nodes: Sequence[EvidenceNode] | None = None) -> tuple[str, ...]:
    node_seq = tuple(nodes or example.nodes)
    answers = gold_answers(example)
    if not answers:
        return tuple()
    return tuple(
        sorted(
            str(node.node_id)
            for node in node_seq
            if _contains_answer(str(node.text), answers)
        )
    )


def _oracle_node(
    *,
    node_id: str,
    text: str,
    source_node: EvidenceNode | None = None,
    oracle_type: str,
) -> EvidenceNode:
    metadata = dict(source_node.metadata) if source_node is not None else {}
    metadata["oracle_type"] = oracle_type
    return EvidenceNode(
        node_id=node_id,
        text=text,
        embedding=source_node.embedding if source_node is not None else np.zeros(1, dtype=np.float64),
        relevance=source_node.relevance if source_node is not None else 1.0,
        token_count=max(1, len(text.split())),
        node_type=source_node.node_type if source_node is not None else "oracle_context",
        is_anchor_candidate=False,
        metadata=metadata,
    )


def answer_copy_oracle_context(example: QueryExample) -> OracleContext:
    answers = gold_answers(example)
    if not answers:
        return OracleContext(tuple(), False, {"oracle_type": "answer_copy_oracle", "uses_answer_string": True})
    text = f"The answer is: {answers[0]}"
    return OracleContext(
        (_oracle_node(node_id=f"oracle:{example.query_id}:answer_copy", text=text, oracle_type="answer_copy_oracle"),),
        True,
        {"oracle_type": "answer_copy_oracle", "uses_answer_string": True},
    )


def answer_containing_oracle_context(example: QueryExample) -> OracleContext:
    answers = gold_answers(example)
    if not answers:
        return OracleContext(tuple(), False, {"oracle_type": "answer_containing_oracle", "uses_answer_string": True})
    candidates: list[tuple[int, str, str, EvidenceNode]] = []
    for node in example.nodes:
        if not _contains_answer(node.text, answers):
            continue
        candidates.append((max(1, len(node.text.split())), str(node.node_id), node.text, node))
        for sentence in _sentences(node.text):
            if _contains_answer(sentence, answers):
                candidates.append((max(1, len(sentence.split())), str(node.node_id), sentence, node))
    if not candidates:
        return OracleContext(tuple(), False, {"oracle_type": "answer_containing_oracle", "uses_answer_string": True})
    _length, node_id, text, node = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    return OracleContext(
        (_oracle_node(node_id=node_id, text=text, source_node=node, oracle_type="answer_containing_oracle"),),
        True,
        {"oracle_type": "answer_containing_oracle", "uses_answer_string": True, "source_node_id": node_id},
    )


def gold_support_oracle_context(example: QueryExample) -> OracleContext:
    support_facts = support_facts_from_metadata(example.metadata)
    nodes: list[EvidenceNode] = []
    if support_facts:
        by_id = {node.node_id: node for node in example.nodes}
        for fact in resolve_support_facts(example.nodes, support_facts):
            source = by_id.get(fact.node_id)
            nodes.append(
                _oracle_node(
                    node_id=fact.node_id,
                    text=fact.sentence,
                    source_node=source,
                    oracle_type="gold_support_oracle",
                )
            )
    if not nodes:
        by_id = {node.node_id: node for node in example.nodes}
        nodes = [by_id[node_id] for node_id in sorted(example.gold_node_ids) if node_id in by_id]
    return OracleContext(
        tuple(nodes),
        bool(nodes),
        {
            "oracle_type": "gold_support_oracle",
            "uses_gold_label": True,
            "support_fact_count": len(support_facts),
            "oracle_context_unit": "support_sentence" if support_facts and nodes else "gold_node_fallback",
        },
    )


def _nodes_by_id(example: QueryExample) -> dict[str, EvidenceNode]:
    return {str(node.node_id): node for node in example.nodes}


def _candidate_pool_ids(b2_retrieval_row: dict[str, Any]) -> tuple[str, ...]:
    diagnostics = b2_retrieval_row.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return tuple()
    ids: set[str] = set()
    for key in ("support_tree_chunk_ids", "refined_support_tree_node_ids", "shell1_chunk_ids"):
        value = diagnostics.get(key)
        if isinstance(value, list):
            ids.update(str(node_id) for node_id in value)
    return tuple(sorted(ids))


def b2_candidate_pool_answer_oracle_context(example: QueryExample, b2_retrieval_row: dict[str, Any]) -> OracleContext:
    candidates = set(_candidate_pool_ids(b2_retrieval_row))
    answer_ids = set(answer_containing_node_ids(example))
    chosen = sorted(candidates & answer_ids)
    by_id = _nodes_by_id(example)
    nodes = tuple(by_id[node_id] for node_id in chosen if node_id in by_id)
    return OracleContext(
        nodes,
        bool(nodes),
        {
            "oracle_type": "b2_candidate_pool_answer_oracle",
            "uses_answer_string": True,
            "candidate_pool_size": len(candidates),
            "answer_candidate_count": len(nodes),
        },
    )


def b2_candidate_pool_gold_oracle_context(example: QueryExample, b2_retrieval_row: dict[str, Any]) -> OracleContext:
    candidates = set(_candidate_pool_ids(b2_retrieval_row))
    chosen = sorted(candidates & {str(node_id) for node_id in example.gold_node_ids})
    by_id = _nodes_by_id(example)
    nodes = tuple(by_id[node_id] for node_id in chosen if node_id in by_id)
    return OracleContext(
        nodes,
        bool(nodes),
        {
            "oracle_type": "b2_candidate_pool_gold_oracle",
            "uses_gold_label": True,
            "candidate_pool_size": len(candidates),
            "gold_candidate_count": len(nodes),
        },
    )


def b2_rendered_answer_oracle_context(example: QueryExample, b2_retrieval_row: dict[str, Any]) -> OracleContext:
    rendered = {str(node_id) for node_id in b2_retrieval_row.get("context_node_ids", [])}
    answer_ids = set(answer_containing_node_ids(example))
    chosen = sorted(rendered & answer_ids)
    by_id = _nodes_by_id(example)
    nodes = tuple(by_id[node_id] for node_id in chosen if node_id in by_id)
    return OracleContext(
        nodes,
        bool(nodes),
        {
            "oracle_type": "b2_rendered_answer_oracle",
            "uses_answer_string": True,
            "rendered_answer_count": len(nodes),
        },
    )


def oracle_context_for_variant(
    *,
    variant: str,
    example: QueryExample,
    b2_retrieval_row: dict[str, Any] | None = None,
) -> OracleContext:
    if variant == "gold_support_oracle":
        return gold_support_oracle_context(example)
    if variant == "answer_containing_oracle":
        return answer_containing_oracle_context(example)
    if variant == "answer_copy_oracle":
        return answer_copy_oracle_context(example)
    if b2_retrieval_row is None:
        raise ValueError(f"{variant} requires a B2 retrieval row")
    if variant == "b2_candidate_pool_answer_oracle":
        return b2_candidate_pool_answer_oracle_context(example, b2_retrieval_row)
    if variant == "b2_candidate_pool_gold_oracle":
        return b2_candidate_pool_gold_oracle_context(example, b2_retrieval_row)
    if variant == "b2_rendered_answer_oracle":
        return b2_rendered_answer_oracle_context(example, b2_retrieval_row)
    raise ValueError(f"Unknown oracle variant: {variant}")


def b2_candidate_pool_gap_metrics(examples: Sequence[QueryExample], b2_rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    by_query = {str(row.get("query_id")): row for row in b2_rows}
    total = len(examples)
    if not total:
        return {
            "answer_in_Tq_rate": 0.0,
            "answer_in_S1_rate": 0.0,
            "answer_in_Tq_union_S1_rate": 0.0,
            "answer_rendered_by_B2_rate": 0.0,
            "answer_in_candidate_but_not_rendered_rate": 0.0,
            "answer_rendered_but_qa_fail_rate": 0.0,
        }
    in_tq = in_s1 = in_pool = rendered = candidate_not_rendered = 0
    for example in examples:
        row = by_query.get(str(example.query_id), {})
        diagnostics = row.get("diagnostics") if isinstance(row.get("diagnostics"), dict) else {}
        answer_ids = set(answer_containing_node_ids(example))
        support_tree = {str(node_id) for node_id in diagnostics.get("support_tree_chunk_ids", [])}
        refined_tree = {str(node_id) for node_id in diagnostics.get("refined_support_tree_node_ids", [])}
        tree_ids = support_tree | refined_tree
        shell1 = {str(node_id) for node_id in diagnostics.get("shell1_chunk_ids", [])}
        context = {str(node_id) for node_id in row.get("context_node_ids", [])}
        pool = tree_ids | shell1
        if answer_ids & tree_ids:
            in_tq += 1
        if answer_ids & shell1:
            in_s1 += 1
        if answer_ids & pool:
            in_pool += 1
        if answer_ids & context:
            rendered += 1
        if (answer_ids & pool) and not (answer_ids & context):
            candidate_not_rendered += 1
    return {
        "answer_in_Tq_rate": in_tq / total,
        "answer_in_S1_rate": in_s1 / total,
        "answer_in_Tq_union_S1_rate": in_pool / total,
        "answer_rendered_by_B2_rate": rendered / total,
        "answer_in_candidate_but_not_rendered_rate": candidate_not_rendered / total,
        "answer_rendered_but_qa_fail_rate": 0.0,
    }

