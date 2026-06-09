from __future__ import annotations

import csv
import inspect
from pathlib import Path

import numpy as np
import pytest

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.diagnostics.support_tree_objective_alignment import (
    aggregate_objective_rows,
    classify_d2_terminal_role,
    objective_alignment_rows,
    objective_alignment_summary,
    support_tree_objective_signal,
    validate_support_tree_recommendation,
)
from pamae_rag.diagnostics.terminal_set_diagnostic import (
    EXPECTED_COMMON_QA_HASH,
    QueryGraphState,
    compute_pool,
    d2_residual_coverage_representative,
    support_tree_for_terminals,
)
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_ID


def _node(idx: int) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"n{idx}",
        text=f"Node {idx}",
        embedding=np.asarray([1.0, 0.0]),
        relevance=1.0,
        token_count=1,
    )


def _state_for_tie_break() -> QueryGraphState:
    # 0 anchor/medoid. Candidate 3 gives the largest residual support-tree
    # distance reduction, so D2 should pick it without inspecting answer/gold.
    matrix = np.asarray(
        [
            [0.0, 1.0, 1.0, 2.0],
            [1.0, 0.0, 2.0, 2.0],
            [1.0, 2.0, 0.0, 1.0],
            [2.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return QueryGraphState(
        nodes=tuple(_node(i) for i in range(4)),
        distance_matrix=matrix,
        phi_distance_matrix=matrix,
        disconnected_distance=9.0,
        rho=np.asarray([0.0, 0.7, 0.2, 0.5], dtype=np.float64),
        active_indices=(0, 1, 2, 3),
        projected_indices=(0, 1, 2, 3),
        selected_medoids=(0,),
        query_anchors=(0,),
        node_to_basin={0: 0, 1: 0, 2: 0, 3: 0},
        answer_indices=(3,),
        gold_indices=(),
    )


def _rows(dataset: str) -> list[dict[str, object]]:
    base = {
        "query_id": "q1",
        "dataset": dataset,
        "answer_in_active_or_projected": True,
        "gold_on_Tq": False,
        "gold_in_S1": False,
        "gold_in_Tq_union_S1": False,
        "b2_qa_f1": 0.0,
    }
    d0 = {
        **base,
        "terminal_variant": "D0",
        "terminal_count": 1,
        "terminal_count_delta_vs_D0": 0,
        "support_tree_chunk_count": 1,
        "shell1_chunk_count": 0,
        "candidate_pool_count": 2,
        "candidate_pool_delta_vs_D0": 0,
        "phi_value": 2.0,
        "phi_delta_vs_D0": 0.0,
        "psi_tree_distance": 3.0,
        "psi_delta_vs_D0": 0.0,
        "answer_on_Tq": False,
        "answer_in_S1": False,
        "answer_in_Tq_union_S1": False,
        "answer_distance_to_Tq": 2.0,
    }
    d2 = {
        **base,
        "terminal_variant": "D2",
        "terminal_count": 2,
        "terminal_count_delta_vs_D0": 1,
        "support_tree_chunk_count": 2,
        "shell1_chunk_count": 0,
        "candidate_pool_count": 3,
        "candidate_pool_delta_vs_D0": 1,
        "phi_value": 1.5,
        "phi_delta_vs_D0": -0.5,
        "psi_tree_distance": 1.0,
        "psi_delta_vs_D0": -2.0,
        "answer_on_Tq": True,
        "answer_in_S1": False,
        "answer_in_Tq_union_S1": True,
        "answer_distance_to_Tq": 0.0,
        "selected_terminal_on_path_to_answer": True,
        "selected_terminal_same_source_as_answer": False,
        "selected_terminal_rho_rank_in_basin": 2,
        "selected_terminal_distance_to_current_Tq": 2.0,
    }
    d5 = {
        **d2,
        "terminal_variant": "D5_ORACLE",
        "oracle_terminal": True,
        "psi_tree_distance": 0.5,
        "psi_delta_vs_D0": -2.5,
    }
    return [d0, d2, d5]


def test_prompt_hash_is_fixed_common_qa() -> None:
    assert PROMPT_ID == "common_qa"
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_d2_selection_minimizes_psi_without_answer_or_gold() -> None:
    state = _state_for_tie_break()
    d0_tree = support_tree_for_terminals(
        query_anchors=state.query_anchors,
        terminals=state.selected_medoids,
        distance_matrix=state.distance_matrix,
        disconnected_distance=state.disconnected_distance,
    )
    assert d2_residual_coverage_representative(state, d0_tree) == (0, 3)
    source = inspect.getsource(d2_residual_coverage_representative)
    assert "answer_indices" not in source
    assert "gold_indices" not in source


def test_candidate_pool_recompute_still_uses_tq_union_s1() -> None:
    state = _state_for_tie_break()
    pool = compute_pool(
        terminals=(0,),
        query_anchors=(0,),
        active_indices=state.active_indices,
        distance_matrix=state.distance_matrix,
        rho=state.rho,
        disconnected_distance=state.disconnected_distance,
    )
    assert pool.support_tree == frozenset({0})
    assert pool.shell1 == frozenset({1, 2})
    assert pool.pool == frozenset({0, 1, 2})


def test_objective_alignment_rows_classify_d2_role() -> None:
    rows = objective_alignment_rows(_rows("hotpotqa"))
    d2 = next(row for row in rows if row["terminal_variant"] == "D2")
    assert d2["answer_pool_gain_vs_D0"] is True
    assert d2["d2_terminal_role"] == "D2_ROLE_BRIDGE_TO_MISSED_CARRIER"
    assert classify_d2_terminal_role(d2) == "D2_ROLE_BRIDGE_TO_MISSED_CARRIER"


def test_objective_signal_requires_shared_non_oracle_gain() -> None:
    rows = objective_alignment_rows([*_rows("hotpotqa"), *_rows("2wikimultihopqa")])
    aggregates = aggregate_objective_rows(rows)
    alignment = objective_alignment_summary(rows)
    signal = support_tree_objective_signal(aggregates, alignment)
    assert signal["decision"] == "SUPPORT_TREE_OBJECTIVE_SIGNAL_DIAGNOSED"
    assert signal["d2_improves_answer_pool_on_primary"] is True
    assert signal["d2_reduces_psi_on_primary"] is True


def test_report_rejects_dataset_specific_method_recommendation() -> None:
    with pytest.raises(ValueError):
        validate_support_tree_recommendation("Use D2 for Hotpot only.")


def test_common_prompt_native_baseline_reference_loads() -> None:
    path = Path("outputs/baseline_references/common_prompt_native_reference.csv")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {row["dataset"] for row in rows} == {"hotpotqa", "2wikimultihopqa", "musique", "popqa"}
    assert all("ACE-RAG" in {row["method"] for row in rows if row["dataset"] == dataset} for dataset in {row["dataset"] for row in rows})
