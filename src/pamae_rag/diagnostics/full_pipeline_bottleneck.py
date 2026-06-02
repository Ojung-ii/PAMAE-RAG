from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.diagnostics.path_realizability import answer_containing_chunk_ids

STAGE_FLAGS = (
    "initial_candidate",
    "projected_or_active",
    "phase1_medoid",
    "phase2_refined_medoid",
    "selected_basin",
    "support_tree_Tq",
    "shell1_S1",
    "B2_candidate_pool_Tq_union_S1",
    "rendered_by_B2",
)

CONDITIONAL_TRANSITIONS = (
    ("initial_candidate", "projected_or_active", "loss_initial_to_projected"),
    ("projected_or_active", "phase1_medoid", "loss_projected_to_phase1"),
    ("phase1_medoid", "phase2_refined_medoid", "loss_phase1_to_phase2"),
    ("phase2_refined_medoid", "support_tree_Tq", "loss_phase2_to_support_tree"),
    ("B2_candidate_pool_Tq_union_S1", "rendered_by_B2", "loss_candidate_pool_to_rendered"),
    ("rendered_by_B2", "qa_success", "loss_rendered_to_QA"),
)


def _ids(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value is not None))


def _diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("diagnostics")
    return value if isinstance(value, dict) else {}


def _qa_f1(qa_row: dict[str, Any] | None) -> float:
    if not qa_row:
        return 0.0
    value = qa_row.get("f1")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _answer_coverage(qa_row: dict[str, Any] | None) -> bool:
    if not qa_row:
        return False
    value = qa_row.get("answer_coverage")
    return bool(isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0)


def _dataset_name(example: QueryExample, fallback: str = "") -> str:
    value = example.metadata.get("dataset")
    if value is not None:
        return str(value)
    nested = example.metadata.get("metadata")
    if isinstance(nested, dict) and nested.get("dataset") is not None:
        return str(nested["dataset"])
    return fallback


def _stage_sets(example: QueryExample, retrieval_row: dict[str, Any]) -> dict[str, set[str]]:
    diagnostics = _diagnostics(retrieval_row)
    active = set(_ids(diagnostics.get("active_universe_node_ids", [])))
    if not active:
        active = {str(node.node_id) for node in example.nodes}
    candidate = set(_ids(diagnostics.get("candidate_node_ids", []))) or active
    projected = set(_ids(diagnostics.get("projected_node_ids", []))) or active
    phase1 = set(_ids(diagnostics.get("pre_refinement_anchor_ids", [])))
    phase2 = set(_ids(retrieval_row.get("anchor_node_ids", [])))
    selected_basin = set(_ids(diagnostics.get("diagnostic_selected_basin_node_ids", [])))
    support_tree = set(_ids(diagnostics.get("support_tree_chunk_ids", [])))
    if not support_tree:
        path = diagnostics.get("path_realizability")
        if isinstance(path, dict):
            support_tree = set(_ids(path.get("support_tree_node_ids", [])))
    shell1 = set(_ids(diagnostics.get("shell1_chunk_ids", [])))
    rendered = set(_ids(retrieval_row.get("context_node_ids", [])))
    budget_cutoff = set(_ids(diagnostics.get("budget_cutoff_node_ids", [])))
    order_ids = _ids(
        diagnostics.get(
            "semantic_carrier_order_node_ids",
            diagnostics.get("renderer_budget_order_node_ids", []),
        )
    )
    return {
        "initial_candidate": candidate,
        "projected_or_active": projected | active,
        "phase1_medoid": phase1,
        "phase2_refined_medoid": phase2,
        "selected_basin": selected_basin,
        "support_tree_Tq": support_tree,
        "shell1_S1": shell1,
        "B2_candidate_pool_Tq_union_S1": support_tree | shell1,
        "rendered_by_B2": rendered,
        "budget_cutoff": budget_cutoff,
        "order": set(order_ids),
    }


def _any_in(ids: Sequence[str], values: set[str]) -> bool:
    return any(node_id in values for node_id in ids)


def _rank(ids: Sequence[str], retrieval_row: dict[str, Any]) -> int | None:
    diagnostics = _diagnostics(retrieval_row)
    order_ids = _ids(
        diagnostics.get(
            "semantic_carrier_order_node_ids",
            diagnostics.get("renderer_budget_order_node_ids", retrieval_row.get("context_node_ids", [])),
        )
    )
    context_ids = _ids(retrieval_row.get("context_node_ids", []))
    order = order_ids or context_ids
    rank_by_id = {node_id: idx for idx, node_id in enumerate(order, start=1)}
    ranks = [rank_by_id[node_id] for node_id in ids if node_id in rank_by_id]
    return min(ranks) if ranks else None


def full_pipeline_trace_row(
    *,
    example: QueryExample,
    retrieval_row: dict[str, Any],
    qa_row: dict[str, Any] | None = None,
    dataset: str = "",
) -> dict[str, Any]:
    stage = _stage_sets(example, retrieval_row)
    answer_ids = answer_containing_chunk_ids(example, example.nodes)
    gold_ids = [str(node_id) for node_id in example.gold_node_ids]
    qa_f1 = _qa_f1(qa_row)
    answer_final_context = _answer_coverage(qa_row)
    answer_rank = _rank(answer_ids, retrieval_row)
    answer_rendered = _any_in(answer_ids, stage["rendered_by_B2"])
    row: dict[str, Any] = {
        "query_id": example.query_id,
        "dataset": _dataset_name(example, dataset),
        "answer_chunk_found_in_corpus": bool(answer_ids),
        "gold_chunk_found_in_corpus": bool(gold_ids),
        "answer_render_rank": answer_rank,
        "answer_cut_by_budget": _any_in(answer_ids, stage["budget_cutoff"]),
        "answer_rendered_but_qa_failed": bool(answer_final_context and qa_f1 <= 0.0),
        "answer_in_final_context": bool(answer_final_context),
        "qa_f1": qa_f1,
    }
    for flag in STAGE_FLAGS:
        row[f"answer_in_{flag}"] = _any_in(answer_ids, stage[flag])
        row[f"gold_in_{flag}"] = _any_in(gold_ids, stage[flag])
    # Required legacy field names from the steering text.
    row["answer_in_B2_candidate_pool_Tq_union_S1"] = row["answer_in_B2_candidate_pool_Tq_union_S1"]
    row["answer_rendered_by_B2"] = row["answer_in_rendered_by_B2"]
    row["gold_in_B2_candidate_pool_Tq_union_S1"] = row["gold_in_B2_candidate_pool_Tq_union_S1"]
    row["gold_rendered_by_B2"] = row["gold_in_rendered_by_B2"]
    return row


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1.0 for row in rows if bool(row.get(key))) / len(rows))


def _conditional_loss(rows: Sequence[dict[str, Any]], source_key: str, target_key: str) -> float | None:
    source = [row for row in rows if bool(row.get(source_key))]
    if not source:
        return None
    survived = sum(1 for row in source if bool(row.get(target_key)))
    return float(1.0 - survived / len(source))


def aggregate_full_pipeline_trace(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    out: dict[str, Any] = {}
    aliases = {
        "initial_candidate": "initial_candidate",
        "projected_or_active": "projected_or_active",
        "phase1_medoid": "phase1_medoid",
        "phase2_refined_medoid": "phase2_refined_medoid",
        "selected_basin": "selected_basin",
        "support_tree": "support_tree_Tq",
        "shell1": "shell1_S1",
        "B2_candidate_pool": "B2_candidate_pool_Tq_union_S1",
        "B2_rendered": "rendered_by_B2",
    }
    for short_name, flag in aliases.items():
        out[f"answer_{short_name}_rate"] = _rate(rows, f"answer_in_{flag}")
        out[f"gold_{short_name}_rate"] = _rate(rows, f"gold_in_{flag}")
    out["answer_final_context_rate"] = _rate(rows, "answer_in_final_context")
    out["answer_rendered_but_qa_failed_rate"] = _rate(rows, "answer_rendered_but_qa_failed")
    out["answer_found_in_corpus_rate"] = _rate(rows, "answer_chunk_found_in_corpus")
    out["gold_found_in_corpus_rate"] = _rate(rows, "gold_chunk_found_in_corpus")
    out["mean_answer_render_rank"] = (
        float(sum(int(row["answer_render_rank"]) for row in rows if row.get("answer_render_rank") is not None))
        / max(1, sum(1 for row in rows if row.get("answer_render_rank") is not None))
    )
    for left, right, key in CONDITIONAL_TRANSITIONS:
        source_key = f"answer_in_{left}" if left != "qa_success" else "qa_success"
        target_key = f"answer_in_{right}" if right != "qa_success" else "qa_success"
        if right == "qa_success":
            for row in rows:
                row["qa_success"] = float(row.get("qa_f1", 0.0) or 0.0) > 0.0
        out[key] = _conditional_loss(rows, source_key, target_key)
    return out


__all__ = [
    "CONDITIONAL_TRANSITIONS",
    "STAGE_FLAGS",
    "aggregate_full_pipeline_trace",
    "full_pipeline_trace_row",
]
