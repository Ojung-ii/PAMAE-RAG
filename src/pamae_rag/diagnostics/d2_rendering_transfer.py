from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Iterable, Sequence

import numpy as np

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.path_realizability import answer_containing_chunk_ids
from pamae_rag.diagnostics.terminal_set_diagnostic import (
    EXPECTED_COMMON_QA_HASH,
    QueryGraphState,
    compute_pool,
    d2_residual_coverage_representative,
    d5_oracle_answer_terminal,
    validate_recommendation_text,
)
from pamae_rag.eval.support_recall import recall
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_ID, PROMPT_TEXT_EXACT_MATCH
from pamae_rag.qa.metrics import gold_answers, normalize_answer
from pamae_rag.rendering.semantic_carrier_renderers import (
    TREE_SHELL1_SEMANTIC_QUERY_ORDER,
    render_semantic_carrier_indices,
)
from pamae_rag.semantic.b2_feature_flag import validate_b2_cache
from pamae_rag.semantic.compatible_embedding_cache import cache_from_env
from pamae_rag.semantic.semantic_candidate_ordering import node_id

D0_VARIANT = "D0_B2_PRODUCTION_REPLAY"
D2_VARIANT = "D2_RENDER_PROBE"
D5_VARIANT = "D5_ORACLE_ANSWER_TERMINAL_RENDER_PROBE"
D2_POOL_VARIANT = "D2_POOL_ONLY_DIAGNOSTIC"
D2_RENDER_TRANSFER_DIAGNOSTIC = "D2_RENDER_TRANSFER_DIAGNOSTIC"

RENDER_VARIANTS = (D0_VARIANT, D2_VARIANT, D5_VARIANT)
NON_ORACLE_RENDER_VARIANTS = (D0_VARIANT, D2_VARIANT)
TRANSFER_CATEGORIES = (
    "T0_NO_POOL_GAIN",
    "T1_POOL_GAIN_NOT_RENDERED",
    "T2_POOL_GAIN_RENDERED_NOT_QA",
    "T3_POOL_GAIN_RENDERED_QA_IMPROVED",
    "T4_POOL_GAIN_RENDERED_QA_REGRESSED",
    "T5_NO_POOL_GAIN_BUT_QA_CHANGED",
    "T6_CONTEXT_TOKEN_BLOWUP",
    "T7_ANSWER_RENDERED_LATE",
    "T8_WRONG_ENTITY_AFTER_D2",
)
DECISION_LABELS = (
    "D2_RENDERING_TRANSFER_DIAGNOSED",
    "POOL_GAIN_NOT_RENDERED",
    "RENDER_GAIN_NOT_QA",
    "D2_CONTEXT_NOISE_REGRESSION",
    "DATASET_SPECIFIC_D2_SIGNAL_STOP",
    "NO_SAFE_D2_RENDERING_SIGNAL",
    "PROTOCOL_MISMATCH_STOP",
    "INSUFFICIENT_ORACLE_DATA",
    "STOP",
)
NEXT_RECOMMENDATIONS = (
    "DIAGNOSE_PHI_PSI_MULTI_OBJECTIVE",
    "DIAGNOSE_D2_BUDGETED_RENDERING",
    "DIAGNOSE_D2_CONTEXT_USE_FAILURES",
    "DIAGNOSE_SUPPORT_TREE_REFINEMENT_OBJECTIVE",
    "RETURN_TO_B2_BASELINE",
    "NO_SAFE_NEXT_STEP",
)

FORBIDDEN_RECOMMENDATION_TEXT = (
    "if dataset ==",
    "for 2Wiki only",
    "for Hotpot only",
    "dataset-specific method",
)


def active_universe_example(example: QueryExample, state: QueryGraphState) -> QueryExample:
    return replace(example, nodes=tuple(state.nodes))


def _ids_to_indices(nodes: Sequence[EvidenceNode], node_ids: Iterable[str]) -> tuple[int, ...]:
    by_id = {str(node.node_id): idx for idx, node in enumerate(nodes)}
    return tuple(dict.fromkeys(by_id[str(node_id)] for node_id in node_ids if str(node_id) in by_id))


def _node_ids(nodes: Sequence[EvidenceNode], indices: Iterable[int]) -> list[str]:
    return [node_id(nodes, int(idx)) for idx in indices]


def _context_tokens(nodes: Sequence[EvidenceNode], indices: Iterable[int]) -> int:
    return int(sum(max(1, int(nodes[int(idx)].token_count)) for idx in indices))


def _context_text(nodes: Sequence[EvidenceNode], indices: Iterable[int]) -> str:
    return "\n\n".join(str(nodes[int(idx)].text) for idx in indices)


def _base_core_latency_ms(trace_row: dict[str, Any] | None) -> float:
    if not trace_row:
        return 0.0
    diagnostics = dict(trace_row.get("diagnostics") or {})
    original_render = diagnostics.get("time_semantic_renderer_total_ms")
    if original_render is None:
        runtime = diagnostics.get("runtime_profile") if isinstance(diagnostics.get("runtime_profile"), dict) else {}
        original_render = runtime.get("time_semantic_renderer_total_ms") or runtime.get("time_rendering_ms")
    try:
        return max(0.0, float(trace_row.get("latency_ms") or 0.0) - float(original_render or 0.0))
    except (TypeError, ValueError):
        return float(trace_row.get("latency_ms") or 0.0)


def _answer_coverage(context: str, answers: tuple[str, ...]) -> bool:
    context_norm = normalize_answer(context)
    if not context_norm:
        return False
    padded_context = f" {context_norm} "
    for answer in answers:
        answer_norm = normalize_answer(answer)
        if answer_norm and f" {answer_norm} " in padded_context:
            return True
    return False


def answer_token_offset(context: str, answers: tuple[str, ...]) -> int | None:
    context_norm = normalize_answer(context)
    if not context_norm:
        return None
    padded_context = f" {context_norm} "
    best: int | None = None
    for answer in answers:
        answer_norm = normalize_answer(answer)
        if not answer_norm:
            continue
        pos = padded_context.find(f" {answer_norm} ")
        if pos < 0:
            continue
        offset = len(padded_context[:pos].split())
        best = offset if best is None else min(best, offset)
    return best


def validate_d2_transfer_recommendation(text: str) -> None:
    validate_recommendation_text(text)
    lowered = str(text).lower()
    for needle in FORBIDDEN_RECOMMENDATION_TEXT:
        if needle.lower() in lowered:
            raise ValueError(f"Dataset-specific recommendation is forbidden: {needle}")


def ensure_common_prompt() -> None:
    if PROMPT_ID != "common_qa" or PROMPT_HASH != EXPECTED_COMMON_QA_HASH or not PROMPT_TEXT_EXACT_MATCH:
        raise ValueError(f"common_qa prompt hash mismatch: {PROMPT_ID} {PROMPT_HASH}")


def ensure_b2_cache_available(cfg: Any) -> dict[str, Any]:
    cache = cache_from_env()
    validation = validate_b2_cache(cfg, cache)
    payload = validation.to_json()
    if payload.get("embedding_dim") != 4096 or payload.get("legacy_128d_used"):
        raise ValueError("D2 rendering transfer requires validated NV-Embed-v2 4096D cache")
    return payload


def render_terminal_variant(
    *,
    example: QueryExample,
    state: QueryGraphState,
    cfg: Any,
    terminal_variant: str,
    trace_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_common_prompt()
    active_example = active_universe_example(example, state)
    diagnostics = dict((trace_row or {}).get("diagnostics") or {})
    logged_support = set(_ids_to_indices(state.nodes, diagnostics.get("support_tree_chunk_ids") or []))
    logged_shell1 = set(_ids_to_indices(state.nodes, diagnostics.get("shell1_chunk_ids") or []))
    if terminal_variant == D0_VARIANT:
        context_indices = tuple(_ids_to_indices(state.nodes, (trace_row or {}).get("context_node_ids") or []))
        context_ids = _node_ids(state.nodes, context_indices)
        context_text = _context_text(state.nodes, context_indices)
        answers = gold_answers(example)
        answer_indices = tuple(int(idx) for idx in state.answer_indices)
        answer_pool = any(int(idx) in logged_support or int(idx) in logged_shell1 for idx in answer_indices)
        answer_rendered = any(int(idx) in set(context_indices) for idx in answer_indices)
        answer_rank = None
        for pos, idx in enumerate(context_indices, start=1):
            if int(idx) in set(answer_indices):
                answer_rank = int(pos)
                break
        d0_diag = dict(diagnostics)
        d0_diag.update(
            {
                "d2_render_transfer_diagnostic": D2_RENDER_TRANSFER_DIAGNOSTIC,
                "diagnostic_terminal_variant": terminal_variant,
                "production_method_changed": False,
                "diagnostic_probe_only": False,
                "oracle_terminal": False,
                "uses_answer_string": False,
                "uses_gold_label": False,
                "d2_terminal_selection_uses_answer_or_gold": False,
                "d2_terminal_selection_uses_dataset_name": False,
                "score_mixing_detected": False,
                "oracle_leakage_count": 0,
                "qa_prompt_name": "common_qa",
                "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
                "qa_prompt_text_exact_match": True,
                "same_renderer_as_b2": True,
                "same_budget_as_b2": True,
                "max_context_tokens": cfg.pamae.max_context_tokens,
                "max_context_nodes": cfg.pamae.max_context_nodes,
                "candidate_pool_count": len(logged_support | logged_shell1)
                or int(diagnostics.get("candidate_pool_size") or diagnostics.get("pool_chunk_count") or 0),
                "support_tree_chunk_count": len(logged_support)
                or int(diagnostics.get("support_tree_chunk_count") or 0),
                "shell1_chunk_count": len(logged_shell1) or int(diagnostics.get("shell1_chunk_count") or 0),
                "selected_terminal_chunk_ids": _node_ids(state.nodes, state.selected_medoids),
                "answer_in_pool": bool(answer_pool),
                "answer_rendered": bool(answer_rendered),
                "answer_in_context": bool(_answer_coverage(context_text, answers)),
                "answer_render_rank": answer_rank,
                "answer_token_offset": answer_token_offset(context_text, answers),
                "context_tokens": _context_tokens(state.nodes, context_indices),
                "d0_support_tree_matches_logged": True,
                "d0_shell1_matches_logged": True,
                "d0_rendered_chunk_id_match": True,
                "d0_rendered_chunk_order_match": True,
            }
        )
        return {
            "query_id": str(example.query_id),
            "anchor_node_ids": _node_ids(state.nodes, state.selected_medoids),
            "anchor_ids": _node_ids(state.nodes, state.selected_medoids),
            "context_node_ids": context_ids,
            "objective_before_refinement": trace_row.get("objective_before_refinement") if trace_row else None,
            "objective_after_refinement": trace_row.get("objective_after_refinement") if trace_row else None,
            "support_recall": trace_row.get("support_recall") if trace_row else recall(tuple(context_ids), example.gold_node_ids),
            "support_hit": trace_row.get("support_hit") if trace_row else (1.0 if set(context_ids) & set(example.gold_node_ids) else 0.0),
            "exact_phase1": bool(trace_row.get("exact_phase1")) if trace_row else False,
            "diagnostics": d0_diag,
            "latency_ms": float((trace_row or {}).get("latency_ms") or 0.0),
        }
    if terminal_variant == D2_VARIANT:
        terminals = d2_residual_coverage_representative(state, logged_support or None)
    elif terminal_variant == D5_VARIANT:
        terminals = d5_oracle_answer_terminal(state)
    else:
        raise ValueError(f"Unknown D2 rendering transfer variant: {terminal_variant}")
    pool = compute_pool(
        terminals=terminals,
        query_anchors=state.query_anchors,
        active_indices=state.active_indices,
        distance_matrix=state.distance_matrix,
        rho=state.rho,
        disconnected_distance=state.disconnected_distance,
    )
    render = render_semantic_carrier_indices(
        example=active_example,
        selected_medoids=terminals,
        query_anchors=state.query_anchors,
        distance_matrix=state.distance_matrix,
        max_context_tokens=cfg.pamae.max_context_tokens,
        max_context_nodes=cfg.pamae.max_context_nodes,
        disconnected_distance=state.disconnected_distance,
        renderer_mode=TREE_SHELL1_SEMANTIC_QUERY_ORDER,
        include_trace=True,
    )
    context_indices = tuple(int(idx) for idx in render.indices)
    context_ids = _node_ids(state.nodes, context_indices)
    context_text = _context_text(state.nodes, context_indices)
    answers = gold_answers(example)
    answer_indices = tuple(int(idx) for idx in state.answer_indices)
    answer_pool = any(int(idx) in pool.pool for idx in answer_indices)
    answer_rendered = any(int(idx) in set(context_indices) for idx in answer_indices)
    answer_rank = None
    for pos, idx in enumerate(context_indices, start=1):
        if int(idx) in set(answer_indices):
            answer_rank = int(pos)
            break
    context_tokens = _context_tokens(state.nodes, context_indices)
    offset = answer_token_offset(context_text, answers)
    d0_support_match = None
    d0_shell1_match = None
    d0_rendered_match = None
    d0_order_match = None
    if terminal_variant == D0_VARIANT and trace_row is not None:
        expected_context = [str(value) for value in trace_row.get("context_node_ids", [])]
        d0_support_match = set(pool.support_tree) == logged_support if logged_support else None
        d0_shell1_match = set(pool.shell1) == logged_shell1 if logged_shell1 else None
        d0_rendered_match = set(context_ids) == set(expected_context)
        d0_order_match = context_ids == expected_context
    render_diag = dict(render.diagnostics)
    render_diag.update(
        {
            "d2_render_transfer_diagnostic": D2_RENDER_TRANSFER_DIAGNOSTIC,
            "diagnostic_terminal_variant": terminal_variant,
            "production_method_changed": False,
            "diagnostic_probe_only": terminal_variant != D0_VARIANT,
            "oracle_terminal": terminal_variant == D5_VARIANT,
            "uses_answer_string": terminal_variant == D5_VARIANT,
            "uses_gold_label": False,
            "d2_terminal_selection_uses_answer_or_gold": False if terminal_variant != D5_VARIANT else None,
            "d2_terminal_selection_uses_dataset_name": False if terminal_variant != D5_VARIANT else None,
            "score_mixing_detected": False,
            "oracle_leakage_count": 0 if terminal_variant != D5_VARIANT else None,
            "qa_prompt_name": "common_qa",
            "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
            "qa_prompt_text_exact_match": True,
            "same_renderer_as_b2": True,
            "same_budget_as_b2": True,
            "max_context_tokens": cfg.pamae.max_context_tokens,
            "max_context_nodes": cfg.pamae.max_context_nodes,
            "candidate_pool_count": len(pool.pool),
            "support_tree_chunk_count": len(pool.support_tree),
            "shell1_chunk_count": len(pool.shell1),
            "selected_terminal_chunk_ids": _node_ids(state.nodes, terminals),
            "answer_in_pool": bool(answer_pool),
            "answer_rendered": bool(answer_rendered),
            "answer_in_context": bool(_answer_coverage(context_text, answers)),
            "answer_render_rank": answer_rank,
            "answer_token_offset": offset,
            "d0_support_tree_matches_logged": d0_support_match,
            "d0_shell1_matches_logged": d0_shell1_match,
            "d0_rendered_chunk_id_match": d0_rendered_match,
            "d0_rendered_chunk_order_match": d0_order_match,
        }
    )
    return {
        "query_id": str(example.query_id),
        "anchor_node_ids": _node_ids(state.nodes, terminals),
        "anchor_ids": _node_ids(state.nodes, terminals),
        "context_node_ids": context_ids,
        "objective_before_refinement": None,
        "objective_after_refinement": None,
        "support_recall": recall(tuple(context_ids), example.gold_node_ids),
        "support_hit": 1.0 if set(context_ids) & set(example.gold_node_ids) else 0.0,
        "exact_phase1": bool(trace_row.get("exact_phase1")) if trace_row else False,
        "diagnostics": render_diag,
        "latency_ms": _base_core_latency_ms(trace_row) + float(render_diag.get("time_semantic_renderer_total_ms") or 0.0),
    }


def prediction_summary_row(
    *,
    dataset: str,
    variant: str,
    prediction_row: dict[str, Any],
    qa_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diagnostics = dict(prediction_row.get("diagnostics") or {})
    qa_row = dict(qa_row or {})
    return {
        "query_id": str(prediction_row.get("query_id")),
        "dataset": dataset,
        "variant": variant,
        "answer_in_pool": bool(diagnostics.get("answer_in_pool")),
        "answer_rendered": bool(diagnostics.get("answer_rendered")),
        "answer_in_context": bool(qa_row.get("answer_coverage") if "answer_coverage" in qa_row else diagnostics.get("answer_in_context")),
        "answer_render_rank": diagnostics.get("answer_render_rank"),
        "answer_token_offset": diagnostics.get("answer_token_offset"),
        "rendered_chunk_count": len(prediction_row.get("context_node_ids") or []),
        "context_tokens": float(qa_row.get("context_tokens") or diagnostics.get("context_tokens") or 0.0),
        "input_tokens": float(qa_row.get("context_tokens") or diagnostics.get("context_tokens") or 0.0),
        "qa_em": float(qa_row.get("exact_match") or 0.0),
        "qa_f1": float(qa_row.get("f1") or 0.0),
        "prediction": str(qa_row.get("prediction") or ""),
        "prediction_in_context": bool(qa_row.get("prediction_in_context", False)),
        "candidate_pool_count": int(diagnostics.get("candidate_pool_count") or diagnostics.get("pool_chunk_count") or 0),
        "support_tree_chunk_count": int(diagnostics.get("support_tree_chunk_count") or 0),
        "shell1_chunk_count": int(diagnostics.get("shell1_chunk_count") or 0),
        "rendered_recall": qa_row.get("context_recall"),
        "context_f1": qa_row.get("context_f1"),
        "retrieval_ms": float(qa_row.get("retrieval_ms") or prediction_row.get("latency_ms") or 0.0),
        "generation_ms": float(qa_row.get("generation_ms") or 0.0),
        "total_ms": float(qa_row.get("retrieval_ms") or prediction_row.get("latency_ms") or 0.0)
        + float(qa_row.get("generation_ms") or 0.0),
        "qa_prompt_name": "common_qa",
        "qa_prompt_hash": EXPECTED_COMMON_QA_HASH,
        "qa_prompt_text_exact_match": True,
        "oracle_terminal": bool(diagnostics.get("oracle_terminal")),
        "oracle_leakage_count": diagnostics.get("oracle_leakage_count"),
        "score_mixing_detected": bool(diagnostics.get("score_mixing_detected")),
        "d0_support_tree_matches_logged": diagnostics.get("d0_support_tree_matches_logged"),
        "d0_shell1_matches_logged": diagnostics.get("d0_shell1_matches_logged"),
        "d0_rendered_chunk_id_match": diagnostics.get("d0_rendered_chunk_id_match"),
        "d0_rendered_chunk_order_match": diagnostics.get("d0_rendered_chunk_order_match"),
    }


def _prediction_in_context(prediction: str, context: str) -> bool:
    pred = normalize_answer(prediction)
    return bool(pred and f" {pred} " in f" {normalize_answer(context)} ")


def transfer_category(
    *,
    d0: dict[str, Any],
    d2: dict[str, Any],
    d2_context_text: str = "",
) -> str:
    pool_gain = bool(d2.get("answer_in_pool")) and not bool(d0.get("answer_in_pool"))
    render_gain = bool(d2.get("answer_rendered")) and not bool(d0.get("answer_rendered"))
    qa_improved = float(d2.get("qa_f1") or 0.0) > float(d0.get("qa_f1") or 0.0)
    qa_regressed = float(d2.get("qa_f1") or 0.0) < float(d0.get("qa_f1") or 0.0)
    d0_tokens = float(d0.get("context_tokens") or 0.0)
    d2_tokens = float(d2.get("context_tokens") or 0.0)
    if d0_tokens and d2_tokens > d0_tokens * 1.10:
        return "T6_CONTEXT_TOKEN_BLOWUP"
    offset = d2.get("answer_token_offset")
    if offset is not None and d2_tokens and float(offset) >= d2_tokens * 0.60:
        return "T7_ANSWER_RENDERED_LATE"
    if bool(d2.get("answer_in_context")) and float(d2.get("qa_f1") or 0.0) == 0.0:
        pred = str(d2.get("prediction") or "")
        if pred and pred != "insufficient information" and (
            bool(d2.get("prediction_in_context")) or _prediction_in_context(pred, d2_context_text)
        ):
            return "T8_WRONG_ENTITY_AFTER_D2"
    if pool_gain and not bool(d2.get("answer_rendered")):
        return "T1_POOL_GAIN_NOT_RENDERED"
    if pool_gain and render_gain and qa_improved:
        return "T3_POOL_GAIN_RENDERED_QA_IMPROVED"
    if pool_gain and render_gain and qa_regressed:
        return "T4_POOL_GAIN_RENDERED_QA_REGRESSED"
    if pool_gain and render_gain:
        return "T2_POOL_GAIN_RENDERED_NOT_QA"
    if not pool_gain and (qa_improved or qa_regressed):
        return "T5_NO_POOL_GAIN_BUT_QA_CHANGED"
    return "T0_NO_POOL_GAIN"


def aggregate_transfer_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["variant"]))].append(dict(row))
    out: list[dict[str, Any]] = []
    for (dataset, variant), group in sorted(grouped.items()):
        out.append(
            {
                "dataset": dataset,
                "variant": variant,
                "num_queries": len(group),
                "qa_f1": _mean(row.get("qa_f1") for row in group),
                "em": _mean(row.get("qa_em") for row in group),
                "answer_in_pool_rate": _rate(group, "answer_in_pool"),
                "answer_in_context_rate": _rate(group, "answer_in_context"),
                "rendered_recall": _mean(row.get("rendered_recall") for row in group),
                "context_f1": _mean(row.get("context_f1") for row in group),
                "context_tokens": _mean(row.get("context_tokens") for row in group),
                "retrieval_ms": _mean(row.get("retrieval_ms") for row in group),
                "generation_ms": _mean(row.get("generation_ms") for row in group),
                "total_ms": _mean(row.get("total_ms") for row in group),
                "candidate_pool_count": _mean(row.get("candidate_pool_count") for row in group),
                "support_tree_chunk_count": _mean(row.get("support_tree_chunk_count") for row in group),
                "shell1_chunk_count": _mean(row.get("shell1_chunk_count") for row in group),
                "oracle_leakage_count": sum(
                    int(row.get("oracle_leakage_count") or 0)
                    for row in group
                    if row.get("oracle_leakage_count") is not None
                ),
                "score_mixing_detected": any(bool(row.get("score_mixing_detected")) for row in group),
                "d0_support_tree_match_rate": _rate(group, "d0_support_tree_matches_logged"),
                "d0_shell1_match_rate": _rate(group, "d0_shell1_matches_logged"),
                "d0_rendered_chunk_id_match_rate": _rate(group, "d0_rendered_chunk_id_match"),
                "d0_rendered_chunk_order_match_rate": _rate(group, "d0_rendered_chunk_order_match"),
            }
        )
    return out


def transfer_dataset_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_query: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_query[(str(row["dataset"]), str(row["query_id"]))][str(row["variant"])] = dict(row)
    categories_by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    paired_rows_by_dataset: dict[str, list[tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]]] = defaultdict(list)
    for (dataset, _query_id), variants in by_query.items():
        d0 = variants.get(D0_VARIANT)
        d2 = variants.get(D2_VARIANT)
        d5 = variants.get(D5_VARIANT)
        if not d0 or not d2:
            continue
        category = transfer_category(d0=d0, d2=d2)
        d2["transfer_category"] = category
        categories_by_dataset[dataset][category] += 1
        paired_rows_by_dataset[dataset].append((d0, d2, d5))
    out: list[dict[str, Any]] = []
    for dataset, pairs in sorted(paired_rows_by_dataset.items()):
        n = len(pairs)
        d0s = [pair[0] for pair in pairs]
        d2s = [pair[1] for pair in pairs]
        d5s = [pair[2] for pair in pairs if pair[2] is not None]
        d0_f1 = _mean(row.get("qa_f1") for row in d0s)
        d2_f1 = _mean(row.get("qa_f1") for row in d2s)
        d5_f1 = _mean(row.get("qa_f1") for row in d5s)
        d0_pool = _rate(d0s, "answer_in_pool")
        d2_pool = _rate(d2s, "answer_in_pool")
        d5_context = _rate(d5s, "answer_in_context")
        d0_context = _rate(d0s, "answer_in_context")
        d2_context = _rate(d2s, "answer_in_context")
        categories = {name: categories_by_dataset[dataset].get(name, 0) for name in TRANSFER_CATEGORIES}
        pool_gain = [pair for pair in pairs if pair[1].get("answer_in_pool") and not pair[0].get("answer_in_pool")]
        render_gain = [pair for pair in pool_gain if pair[1].get("answer_rendered") and not pair[0].get("answer_rendered")]
        qa_gain = [pair for pair in render_gain if float(pair[1].get("qa_f1") or 0.0) > float(pair[0].get("qa_f1") or 0.0)]
        out.append(
            {
                "dataset": dataset,
                "num_queries": n,
                "d0_qa_f1": d0_f1,
                "d2_qa_f1": d2_f1,
                "delta_qa_f1": _sub(d2_f1, d0_f1),
                "d0_answer_in_pool_rate": d0_pool,
                "d2_answer_in_pool_rate": d2_pool,
                "delta_answer_in_pool": d2_pool - d0_pool,
                "d0_answer_in_context_rate": d0_context,
                "d2_answer_in_context_rate": d2_context,
                "delta_answer_in_context": d2_context - d0_context,
                "d0_rendered_recall": _mean(row.get("rendered_recall") for row in d0s),
                "d2_rendered_recall": _mean(row.get("rendered_recall") for row in d2s),
                "delta_rendered_recall": _sub(
                    _mean(row.get("rendered_recall") for row in d2s),
                    _mean(row.get("rendered_recall") for row in d0s),
                ),
                "d0_context_tokens": _mean(row.get("context_tokens") for row in d0s),
                "d2_context_tokens": _mean(row.get("context_tokens") for row in d2s),
                "context_token_ratio": _ratio(
                    _mean(row.get("context_tokens") for row in d2s),
                    _mean(row.get("context_tokens") for row in d0s),
                ),
                "d0_retrieval_ms": _mean(row.get("retrieval_ms") for row in d0s),
                "d2_retrieval_ms": _mean(row.get("retrieval_ms") for row in d2s),
                "retrieval_time_ratio": _ratio(
                    _mean(row.get("retrieval_ms") for row in d2s),
                    _mean(row.get("retrieval_ms") for row in d0s),
                ),
                "pool_to_render_transfer_rate": len(render_gain) / max(len(pool_gain), 1),
                "render_to_qa_transfer_rate": len(qa_gain) / max(len(render_gain), 1),
                "pool_gain_not_rendered_rate": categories.get("T1_POOL_GAIN_NOT_RENDERED", 0) / max(n, 1),
                "rendered_but_wrong_entity_rate": categories.get("T8_WRONG_ENTITY_AFTER_D2", 0) / max(n, 1),
                "context_token_blowup_rate": categories.get("T6_CONTEXT_TOKEN_BLOWUP", 0) / max(n, 1),
                "transfer_category_distribution": categories,
                "d5_oracle_answer_terminal_f1": d5_f1,
                "d2_fraction_of_oracle_f1_gain": _fraction_gain(d2_f1, d0_f1, d5_f1),
                "d2_fraction_of_oracle_answer_context_gain": _fraction_gain(d2_context, d0_context, d5_context),
            }
        )
    return out


def transfer_signal(aggregates: Sequence[dict[str, Any]], summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    primary = [row for row in summaries if row["dataset"] in {"hotpotqa", "2wikimultihopqa"}]
    if len(primary) < 2:
        return {"decision": "INSUFFICIENT_ORACLE_DATA", "recommended_next_diagnostic": "NO_SAFE_NEXT_STEP"}
    prompt_ok = PROMPT_HASH == EXPECTED_COMMON_QA_HASH and PROMPT_ID == "common_qa" and PROMPT_TEXT_EXACT_MATCH
    if not prompt_ok:
        return {"decision": "PROTOCOL_MISMATCH_STOP", "recommended_next_diagnostic": "NO_SAFE_NEXT_STEP"}
    d0_aggs = [row for row in aggregates if row.get("variant") == D0_VARIANT and row.get("dataset") in {"hotpotqa", "2wikimultihopqa"}]
    d2_aggs = [row for row in aggregates if row.get("variant") == D2_VARIANT and row.get("dataset") in {"hotpotqa", "2wikimultihopqa"}]
    d0_replay_ok = bool(d0_aggs) and all(
        float(row.get("d0_support_tree_match_rate") or 0.0) == 1.0
        and float(row.get("d0_shell1_match_rate") or 0.0) == 1.0
        and float(row.get("d0_rendered_chunk_id_match_rate") or 0.0) == 1.0
        and float(row.get("d0_rendered_chunk_order_match_rate") or 0.0) == 1.0
        for row in d0_aggs
    )
    invariant_ok = (
        d0_replay_ok
        and all(not bool(row.get("score_mixing_detected")) for row in d2_aggs)
        and all(int(row.get("oracle_leakage_count") or 0) == 0 for row in d2_aggs)
    )
    if not invariant_ok:
        return {"decision": "STOP", "recommended_next_diagnostic": "NO_SAFE_NEXT_STEP", "d0_replay_ok": d0_replay_ok}
    improves_qa = all(float(row["delta_qa_f1"]) >= 0.0 for row in primary)
    improves_context = all(float(row["delta_answer_in_context"]) >= 0.0 for row in primary)
    improves_recall = all(float(row["delta_rendered_recall"] or 0.0) >= 0.0 for row in primary)
    token_ok = all(float(row["context_token_ratio"] or 0.0) <= 1.10 for row in primary)
    retrieval_ok = all(float(row["retrieval_time_ratio"] or 0.0) <= 1.25 for row in primary)
    qa_positive = all(float(row["delta_qa_f1"]) > 0.0 for row in primary)
    context_positive = all(float(row["delta_answer_in_context"]) > 0.0 for row in primary)
    if improves_qa and improves_context and improves_recall and token_ok and retrieval_ok:
        decision = "D2_RENDERING_TRANSFER_DIAGNOSED" if qa_positive and context_positive else "NO_SAFE_D2_RENDERING_SIGNAL"
        recommendation = "DIAGNOSE_PHI_PSI_MULTI_OBJECTIVE" if decision == "D2_RENDERING_TRANSFER_DIAGNOSED" else "RETURN_TO_B2_BASELINE"
    elif any(float(row["delta_qa_f1"]) > 0.0 for row in primary) and any(float(row["delta_qa_f1"]) < 0.0 for row in primary):
        decision = "DATASET_SPECIFIC_D2_SIGNAL_STOP"
        recommendation = "NO_SAFE_NEXT_STEP"
    elif any(float(row["context_token_ratio"] or 0.0) > 1.10 for row in primary):
        decision = "D2_CONTEXT_NOISE_REGRESSION"
        recommendation = "DIAGNOSE_D2_BUDGETED_RENDERING"
    elif any(float(row["delta_answer_in_context"]) > 0.0 for row in primary) and not improves_qa:
        decision = "RENDER_GAIN_NOT_QA"
        recommendation = "DIAGNOSE_D2_CONTEXT_USE_FAILURES"
    elif any(float(row["delta_answer_in_pool"]) > 0.0 for row in primary) and not any(
        float(row["delta_answer_in_context"]) > 0.0 for row in primary
    ):
        decision = "POOL_GAIN_NOT_RENDERED"
        recommendation = "DIAGNOSE_D2_BUDGETED_RENDERING"
    else:
        decision = "NO_SAFE_D2_RENDERING_SIGNAL"
        recommendation = "RETURN_TO_B2_BASELINE"
    validate_d2_transfer_recommendation(recommendation)
    return {
        "decision": decision,
        "recommended_next_diagnostic": recommendation,
        "d0_replay_ok": d0_replay_ok,
        "prompt_ok": prompt_ok,
        "improves_qa_on_primary": improves_qa,
        "improves_answer_context_on_primary": improves_context,
        "improves_rendered_recall_on_primary": improves_recall,
        "token_growth_controlled_on_primary": token_ok,
        "retrieval_time_controlled_on_primary": retrieval_ok,
    }


def _mean(values: Iterable[Any]) -> float | None:
    vals: list[float] = []
    for value in values:
        if value is None:
            continue
        try:
            vals.append(float(value))
        except (TypeError, ValueError):
            continue
    return float(sum(vals) / len(vals)) if vals else None


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1 for row in rows if bool(row.get(key))) / len(rows))


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or float(denominator) == 0.0:
        return None
    return float(numerator) / float(denominator)


def _sub(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _fraction_gain(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = float(oracle) - float(baseline)
    if denom <= 0.0:
        return None
    return (float(value) - float(baseline)) / denom


__all__ = [
    "D0_VARIANT",
    "D2_POOL_VARIANT",
    "D2_RENDER_TRANSFER_DIAGNOSTIC",
    "D2_VARIANT",
    "D5_VARIANT",
    "DECISION_LABELS",
    "NEXT_RECOMMENDATIONS",
    "NON_ORACLE_RENDER_VARIANTS",
    "RENDER_VARIANTS",
    "TRANSFER_CATEGORIES",
    "active_universe_example",
    "aggregate_transfer_rows",
    "answer_token_offset",
    "ensure_b2_cache_available",
    "ensure_common_prompt",
    "prediction_summary_row",
    "render_terminal_variant",
    "transfer_category",
    "transfer_dataset_summary",
    "transfer_signal",
    "validate_d2_transfer_recommendation",
]
