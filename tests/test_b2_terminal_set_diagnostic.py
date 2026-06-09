from __future__ import annotations

import csv
import inspect
from pathlib import Path

import numpy as np
import pytest

from pamae_rag.data.schema import EvidenceNode
from pamae_rag.diagnostics.terminal_set_diagnostic import (
    EXPECTED_COMMON_QA_HASH,
    NON_ORACLE_TERMINAL_VARIANTS,
    QueryGraphState,
    aggregate_terminal_rows,
    compute_pool,
    d1_basin_high_mass_representatives,
    d2_residual_coverage_representative,
    d3_basin_boundary_representatives,
    d4_active_high_mass_uncovered_representative,
    d5_oracle_answer_terminal,
    phi_terminal_coverage,
    psi_tree_distance,
    support_tree_for_terminals,
    validate_recommendation_text,
)
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_ID


def _node(idx: int) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"n{idx}",
        text=f"Node {idx} text",
        embedding=np.asarray([1.0, 0.0]),
        relevance=1.0,
        token_count=1,
    )


def _matrix() -> np.ndarray:
    # 0 -- 1 -- 2 -- 3, with n4 disconnected under the large diagnostic cap.
    return np.asarray(
        [
            [0.0, 1.0, 2.0, 3.0, 9.0],
            [1.0, 0.0, 1.0, 2.0, 9.0],
            [2.0, 1.0, 0.0, 1.0, 9.0],
            [3.0, 2.0, 1.0, 0.0, 9.0],
            [9.0, 9.0, 9.0, 9.0, 0.0],
        ],
        dtype=np.float64,
    )


def _state() -> QueryGraphState:
    return QueryGraphState(
        nodes=tuple(_node(i) for i in range(5)),
        distance_matrix=_matrix(),
        phi_distance_matrix=_matrix(),
        disconnected_distance=9.0,
        rho=np.asarray([0.05, 0.10, 0.20, 0.50, 0.15], dtype=np.float64),
        active_indices=(0, 1, 2, 3, 4),
        projected_indices=(0, 1, 2, 3),
        selected_medoids=(2,),
        query_anchors=(0,),
        node_to_basin={0: 0, 1: 0, 2: 0, 3: 0, 4: 1},
        answer_indices=(3,),
        gold_indices=(1,),
    )


def test_prompt_hash_is_common_qa() -> None:
    assert PROMPT_ID == "common_qa"
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_support_tree_shell_and_pool_recompute_on_toy_graph() -> None:
    state = _state()
    pool = compute_pool(
        terminals=state.selected_medoids,
        query_anchors=state.query_anchors,
        active_indices=state.active_indices,
        distance_matrix=state.distance_matrix,
        rho=state.rho,
        disconnected_distance=state.disconnected_distance,
    )
    assert pool.support_tree == frozenset({0, 1, 2})
    assert pool.shell1 == frozenset({3})
    assert pool.pool == frozenset({0, 1, 2, 3})


def test_psi_objective_on_toy_graph() -> None:
    state = _state()
    psi = psi_tree_distance(
        active_indices=(0, 1, 2),
        support_tree={0},
        distance_matrix=state.distance_matrix,
        rho=np.asarray([0.50, 0.25, 0.25, 0.0, 0.0]),
        disconnected_distance=state.disconnected_distance,
    )
    assert psi == pytest.approx(0.75)


def test_phi_terminal_coverage_uses_phi_distance_matrix() -> None:
    state = _state()
    phi = phi_terminal_coverage(
        terminal_indices=(2,),
        active_indices=(0, 1, 2, 3),
        phi_distance_matrix=state.phi_distance_matrix,
        rho=state.rho,
    )
    assert phi == pytest.approx(0.05 * 2.0 + 0.10 * 1.0 + 0.50 * 1.0)


def test_terminal_variants_are_deterministic_and_non_gold_except_oracle() -> None:
    state = _state()
    d0_tree = support_tree_for_terminals(
        query_anchors=state.query_anchors,
        terminals=state.selected_medoids,
        distance_matrix=state.distance_matrix,
        disconnected_distance=state.disconnected_distance,
    )
    assert d1_basin_high_mass_representatives(state) == (2, 3)
    assert d2_residual_coverage_representative(state) == (2, 4)
    assert d3_basin_boundary_representatives(state, d0_tree) == (2, 3)
    assert d4_active_high_mass_uncovered_representative(state, d0_tree) == (2, 4)
    assert d5_oracle_answer_terminal(state) == (2, 3)


def test_non_oracle_terminal_constructors_do_not_reference_answer_or_gold_fields() -> None:
    funcs = [
        d1_basin_high_mass_representatives,
        d2_residual_coverage_representative,
        d3_basin_boundary_representatives,
        d4_active_high_mass_uncovered_representative,
    ]
    for func in funcs:
        source = inspect.getsource(func)
        assert "answer_indices" not in source
        assert "gold_indices" not in source
    assert "D5_ORACLE" not in NON_ORACLE_TERMINAL_VARIANTS


def test_aggregate_terminal_rows_computes_deltas() -> None:
    rows = [
        {
            "query_id": "q1",
            "dataset": "hotpotqa",
            "terminal_variant": "D0",
            "answer_in_active_or_projected": True,
            "answer_on_Tq": False,
            "answer_in_S1": False,
            "answer_in_Tq_union_S1": False,
            "gold_on_Tq": True,
            "gold_in_S1": False,
            "gold_in_Tq_union_S1": True,
            "terminal_count_delta_vs_D0": 0,
            "support_tree_chunk_count": 2,
            "shell1_chunk_count": 1,
            "candidate_pool_count": 3,
            "candidate_pool_delta_vs_D0": 0,
            "psi_delta_vs_D0": 0.0,
            "d0_support_tree_matches_logged": True,
            "d0_shell1_matches_logged": True,
        },
        {
            "query_id": "q1",
            "dataset": "hotpotqa",
            "terminal_variant": "D1",
            "answer_in_active_or_projected": True,
            "answer_on_Tq": True,
            "answer_in_S1": False,
            "answer_in_Tq_union_S1": True,
            "gold_on_Tq": True,
            "gold_in_S1": False,
            "gold_in_Tq_union_S1": True,
            "terminal_count_delta_vs_D0": 1,
            "support_tree_chunk_count": 3,
            "shell1_chunk_count": 1,
            "candidate_pool_count": 4,
            "candidate_pool_delta_vs_D0": 1,
            "psi_delta_vs_D0": -0.5,
            "d0_support_tree_matches_logged": None,
            "d0_shell1_matches_logged": None,
        },
    ]
    aggs = aggregate_terminal_rows(rows)
    d1 = next(row for row in aggs if row["terminal_variant"] == "D1")
    assert d1["answer_pool_rate_delta_vs_D0"] == pytest.approx(1.0)
    assert d1["mean_candidate_pool_delta"] == pytest.approx(1.0)


def test_report_rejects_dataset_specific_method_recommendation() -> None:
    with pytest.raises(ValueError):
        validate_recommendation_text("Use this for 2Wiki only.")


def test_common_prompt_native_baseline_reference_loads() -> None:
    path = Path("outputs/baseline_references/common_prompt_native_reference.csv")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {row["dataset"] for row in rows} == {"hotpotqa", "2wikimultihopqa", "musique", "popqa"}
    methods_by_dataset: dict[str, set[str]] = {}
    for row in rows:
        methods_by_dataset.setdefault(row["dataset"], set()).add(row["method"])
        for key, value in row.items():
            if key not in {"dataset", "method"}:
                float(value)
    assert all(len(methods) == 6 for methods in methods_by_dataset.values())
    assert all("ACE-RAG" in methods for methods in methods_by_dataset.values())
