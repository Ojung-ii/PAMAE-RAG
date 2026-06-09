from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence


OBJECTIVE_TERMINAL_VARIANTS = ("D0", "D2", "D5_ORACLE")
SUPPORT_TREE_OBJECTIVE_DECISIONS = (
    "SUPPORT_TREE_OBJECTIVE_SIGNAL_DIAGNOSED",
    "NO_SAFE_SUPPORT_TREE_OBJECTIVE_SIGNAL",
    "ORACLE_ONLY_SUPPORT_TREE_SIGNAL",
    "PROTOCOL_MISMATCH_STOP",
    "INSUFFICIENT_ORACLE_DATA",
    "STOP",
)
SUPPORT_TREE_OBJECTIVE_RECOMMENDATIONS = (
    "DIAGNOSE_D2_RENDERING_AS_FEATURE",
    "DIAGNOSE_PHI_PSI_MULTI_OBJECTIVE",
    "DIAGNOSE_SUPPORT_TREE_REFINEMENT_OBJECTIVE",
    "NO_SAFE_SUPPORT_TREE_OBJECTIVE_SIGNAL",
    "RETURN_TO_CANDIDATE_COVERAGE",
)
D2_ROLE_LABELS = (
    "D2_ROLE_BASIN_HIGH_MASS",
    "D2_ROLE_UNCOVERED_ACTIVE_MASS",
    "D2_ROLE_BRIDGE_TO_MISSED_CARRIER",
    "D2_ROLE_SAME_SOURCE_AS_MISSED_CARRIER",
    "D2_ROLE_SEMANTICALLY_NEAR_MISSED_CARRIER",
    "D2_ROLE_NO_CLEAR_ROLE",
)
FORBIDDEN_RECOMMENDATION_TEXT = (
    "if dataset ==",
    "for 2wiki only",
    "for hotpot only",
    "dataset-specific method",
)


def _mean(values: Iterable[float | int | None]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1 for row in rows if bool(row.get(key))) / len(rows))


def _corr(values: Sequence[float | int | None], labels: Sequence[float | int | bool | None]) -> float | None:
    pairs = [
        (float(value), float(label))
        for value, label in zip(values, labels)
        if value is not None and label is not None
    ]
    if len(pairs) < 3:
        return None
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 1e-15 or var_y <= 1e-15:
        return None
    cov = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    return float(cov / ((var_x * var_y) ** 0.5))


def validate_support_tree_recommendation(text: str) -> None:
    lowered = text.lower()
    for forbidden in FORBIDDEN_RECOMMENDATION_TEXT:
        if forbidden in lowered:
            raise ValueError(f"Report contains forbidden dataset-specific recommendation text: {forbidden}")


def classify_d2_terminal_role(row: dict[str, Any]) -> str:
    if str(row.get("terminal_variant")) != "D2":
        return "D2_ROLE_NO_CLEAR_ROLE"
    if bool(row.get("selected_terminal_on_path_to_answer")) and bool(row.get("d2_terminal_moves_answer_into_Tq_or_S1")):
        return "D2_ROLE_BRIDGE_TO_MISSED_CARRIER"
    if bool(row.get("selected_terminal_same_source_as_answer")) and bool(row.get("d2_terminal_moves_answer_into_Tq_or_S1")):
        return "D2_ROLE_SAME_SOURCE_AS_MISSED_CARRIER"
    if bool(row.get("selected_terminal_semantic_answer_top10pct")) and bool(row.get("d2_terminal_moves_answer_into_Tq_or_S1")):
        return "D2_ROLE_SEMANTICALLY_NEAR_MISSED_CARRIER"
    rank = row.get("selected_terminal_rho_rank_in_basin")
    if rank is not None and int(rank) == 1:
        return "D2_ROLE_BASIN_HIGH_MASS"
    distance = row.get("selected_terminal_distance_to_current_Tq")
    if distance is not None and float(distance) > 1.0 + 1e-7:
        return "D2_ROLE_UNCOVERED_ACTIVE_MASS"
    return "D2_ROLE_NO_CLEAR_ROLE"


def d2_role_distribution(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("d2_terminal_role", "D2_ROLE_NO_CLEAR_ROLE")) for row in rows if row.get("terminal_variant") == "D2"))


def objective_alignment_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_query: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        variant = str(row.get("terminal_variant"))
        if variant not in OBJECTIVE_TERMINAL_VARIANTS:
            continue
        by_query[(str(row.get("dataset")), str(row.get("query_id")))][variant] = dict(row)

    out: list[dict[str, Any]] = []
    for (_dataset, _query_id), variants in sorted(by_query.items()):
        d0 = variants.get("D0", {})
        d0_answer_pool = bool(d0.get("answer_in_Tq_union_S1"))
        d0_answer_distance = d0.get("answer_distance_to_Tq")
        for variant in OBJECTIVE_TERMINAL_VARIANTS:
            row = variants.get(variant)
            if not row:
                continue
            item = dict(row)
            answer_pool = bool(item.get("answer_in_Tq_union_S1"))
            item["answer_pool_gain_vs_D0"] = bool(answer_pool and not d0_answer_pool)
            item["d2_terminal_reduces_answer_distance_to_Tq"] = False
            item["d2_terminal_moves_answer_into_Tq_or_S1"] = False
            if variant == "D2":
                d2_distance = item.get("answer_distance_to_Tq")
                if d0_answer_distance is not None and d2_distance is not None:
                    item["d2_terminal_reduces_answer_distance_to_Tq"] = float(d2_distance) < float(d0_answer_distance) - 1e-7
                item["d2_terminal_moves_answer_into_Tq_or_S1"] = bool(answer_pool and not d0_answer_pool)
                item["d2_terminal_role"] = classify_d2_terminal_role(item)
                item["d2_terminal_in_selected_basin"] = item.get("selected_terminal_basin_id") is not None
                item["d2_terminal_rho_rank_in_basin"] = item.get("selected_terminal_rho_rank_in_basin")
                item["d2_terminal_rho_percentile_in_active"] = item.get("selected_terminal_rho_percentile_in_active")
                item["d2_terminal_distance_to_answer_chunk"] = item.get("selected_terminal_distance_to_answer_chunk")
                item["d2_terminal_distance_to_current_Tq"] = item.get("selected_terminal_distance_to_current_Tq")
            out.append(item)
    return out


def aggregate_objective_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["dataset"]), str(row["terminal_variant"]))].append(dict(row))
    d0_by_dataset: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for (dataset, variant), group in sorted(groups.items()):
        d0_counts = [float(row["candidate_pool_count"] - row["candidate_pool_delta_vs_D0"]) for row in group]
        growth = _mean(
            float(row["candidate_pool_count"]) / max(float(d0_count), 1.0)
            for row, d0_count in zip(group, d0_counts)
        )
        pool_delta = _mean(row.get("candidate_pool_delta_vs_D0") for row in group) or 0.0
        answer_delta_placeholder = 0.0
        item = {
            "dataset": dataset,
            "terminal_variant": variant,
            "num_queries": len(group),
            "answer_active_or_projected_rate": _rate(group, "answer_in_active_or_projected"),
            "answer_on_Tq_rate": _rate(group, "answer_on_Tq"),
            "answer_in_S1_rate": _rate(group, "answer_in_S1"),
            "answer_in_Tq_union_S1_rate": _rate(group, "answer_in_Tq_union_S1"),
            "gold_on_Tq_rate": _rate(group, "gold_on_Tq"),
            "gold_in_S1_rate": _rate(group, "gold_in_S1"),
            "gold_in_Tq_union_S1_rate": _rate(group, "gold_in_Tq_union_S1"),
            "mean_phi": _mean(row.get("phi_value") for row in group),
            "mean_psi": _mean(row.get("psi_tree_distance") for row in group),
            "mean_psi_delta_vs_D0": _mean(row.get("psi_delta_vs_D0") for row in group),
            "mean_phi_delta_vs_D0": _mean(row.get("phi_delta_vs_D0") for row in group),
            "mean_terminal_count_delta": _mean(row.get("terminal_count_delta_vs_D0") for row in group),
            "mean_support_tree_chunk_delta": _mean(
                row["support_tree_chunk_count"]
                - next(
                    other["support_tree_chunk_count"]
                    for other in rows
                    if other["query_id"] == row["query_id"]
                    and other["dataset"] == row["dataset"]
                    and other["terminal_variant"] == "D0"
                )
                for row in group
            ),
            "mean_shell1_chunk_delta": _mean(
                row["shell1_chunk_count"]
                - next(
                    other["shell1_chunk_count"]
                    for other in rows
                    if other["query_id"] == row["query_id"]
                    and other["dataset"] == row["dataset"]
                    and other["terminal_variant"] == "D0"
                )
                for row in group
            ),
            "mean_candidate_pool_delta": pool_delta,
            "candidate_pool_growth_ratio": growth,
            "answer_pool_gain_per_added_candidate": answer_delta_placeholder,
        }
        if variant == "D0":
            d0_by_dataset[dataset] = item
        if variant == "D2":
            item["d2_role_distribution"] = d2_role_distribution(group)
        out.append(item)
    for item in out:
        d0 = d0_by_dataset.get(item["dataset"], {})
        answer_delta = float(item["answer_in_Tq_union_S1_rate"] - d0.get("answer_in_Tq_union_S1_rate", 0.0))
        item["answer_pool_rate_delta_vs_D0"] = answer_delta
        item["gold_pool_rate_delta_vs_D0"] = float(item["gold_in_Tq_union_S1_rate"] - d0.get("gold_in_Tq_union_S1_rate", 0.0))
        pool_delta = float(item.get("mean_candidate_pool_delta") or 0.0)
        item["answer_pool_gain_per_added_candidate"] = answer_delta / pool_delta if pool_delta > 0 else None
    return out


def psi_bins(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted((row for row in rows if row.get("psi_tree_distance") is not None), key=lambda row: float(row["psi_tree_distance"]))
    if not ordered:
        return []
    labels = ("low", "medium", "high")
    bins: list[dict[str, Any]] = []
    n = len(ordered)
    for pos, label in enumerate(labels):
        start = int(round(pos * n / 3))
        end = int(round((pos + 1) * n / 3))
        group = ordered[start:end]
        bins.append(
            {
                "bin": label,
                "num_queries": len(group),
                "mean_psi": _mean(row.get("psi_tree_distance") for row in group),
                "answer_pool_rate": _rate(group, "answer_in_Tq_union_S1"),
                "mean_b2_f1": _mean(row.get("b2_qa_f1") for row in group),
            }
        )
    return bins


def objective_alignment_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["dataset"])].append(dict(row))
    out: list[dict[str, Any]] = []
    for dataset, dataset_rows in sorted(by_dataset.items()):
        d0_rows = [row for row in dataset_rows if row["terminal_variant"] == "D0"]
        d2_rows = [row for row in dataset_rows if row["terminal_variant"] == "D2"]
        pool_flags = [bool(row.get("answer_in_Tq_union_S1")) for row in d0_rows]
        gain_flags = [bool(row.get("answer_pool_gain_vs_D0")) for row in d2_rows]
        corr_phi = _corr([-float(row["phi_value"]) for row in d0_rows], pool_flags)
        corr_psi = _corr([-float(row["psi_tree_distance"]) for row in d0_rows], pool_flags)
        corr_psi_gain = _corr([-float(row.get("psi_delta_vs_D0") or 0.0) for row in d2_rows], gain_flags)
        corr_psi_growth = _corr([-float(row.get("psi_delta_vs_D0") or 0.0) for row in d2_rows], [row.get("candidate_pool_delta_vs_D0") for row in d2_rows])
        out.append(
            {
                "dataset": dataset,
                "corr_phi_with_answer_pool": corr_phi,
                "corr_psi_with_answer_pool": corr_psi,
                "corr_psi_delta_with_answer_pool_gain": corr_psi_gain,
                "corr_psi_delta_with_candidate_pool_growth": corr_psi_growth,
                "psi_better_aligned_than_phi": (
                    bool(corr_phi is not None and corr_psi is not None and corr_psi > corr_phi)
                    or bool(corr_phi is None and corr_psi is not None and corr_psi > 0.0)
                ),
                "psi_bins": psi_bins(d0_rows),
            }
        )
    return out


def support_tree_objective_signal(
    aggregates: Sequence[dict[str, Any]],
    alignment: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    primary = ("hotpotqa", "2wikimultihopqa")
    d2_rows = {
        row["dataset"]: row
        for row in aggregates
        if row.get("terminal_variant") == "D2"
    }
    d5_rows = {
        row["dataset"]: row
        for row in aggregates
        if row.get("terminal_variant") == "D5_ORACLE"
    }
    d0_rows = {
        row["dataset"]: row
        for row in aggregates
        if row.get("terminal_variant") == "D0"
    }
    if any(dataset not in d2_rows or dataset not in d0_rows for dataset in primary):
        return {
            "decision": "INSUFFICIENT_ORACLE_DATA",
            "recommended_next_diagnostic": "RETURN_TO_CANDIDATE_COVERAGE",
        }
    d2_gains = [float(d2_rows[dataset].get("answer_pool_rate_delta_vs_D0") or 0.0) for dataset in primary]
    d2_psi = [float(d2_rows[dataset].get("mean_psi_delta_vs_D0") or 0.0) for dataset in primary]
    d2_growth = [float(d2_rows[dataset].get("candidate_pool_growth_ratio") or 0.0) for dataset in primary]
    oracle_gains = [
        float(d5_rows.get(dataset, {}).get("answer_in_Tq_union_S1_rate", 0.0))
        - float(d0_rows[dataset].get("answer_in_Tq_union_S1_rate", 0.0))
        for dataset in primary
    ]
    fractions = [
        (gain / oracle_gain) if oracle_gain > 0 else None
        for gain, oracle_gain in zip(d2_gains, oracle_gains)
    ]
    alignment_by_dataset = {row["dataset"]: row for row in alignment}
    psi_better = [bool(alignment_by_dataset.get(dataset, {}).get("psi_better_aligned_than_phi")) for dataset in primary]
    shared_signal = (
        all(gain > 0.0 for gain in d2_gains)
        and all(delta < 0.0 for delta in d2_psi)
        and all(growth <= 1.50 for growth in d2_growth)
        and any((fraction or 0.0) > 0.0 for fraction in fractions)
    )
    oracle_only = any(oracle_gain > 0.0 for oracle_gain in oracle_gains) and not any(gain > 0.0 for gain in d2_gains)
    if shared_signal:
        recommendation = "DIAGNOSE_D2_RENDERING_AS_FEATURE" if all(psi_better) else "DIAGNOSE_PHI_PSI_MULTI_OBJECTIVE"
        decision = "SUPPORT_TREE_OBJECTIVE_SIGNAL_DIAGNOSED"
    elif oracle_only:
        recommendation = "DIAGNOSE_SUPPORT_TREE_REFINEMENT_OBJECTIVE"
        decision = "ORACLE_ONLY_SUPPORT_TREE_SIGNAL"
    else:
        recommendation = "RETURN_TO_CANDIDATE_COVERAGE"
        decision = "NO_SAFE_SUPPORT_TREE_OBJECTIVE_SIGNAL"
    return {
        "decision": decision,
        "recommended_next_diagnostic": recommendation,
        "best_non_oracle_terminal_variant": "D2",
        "d2_answer_pool_gain": _mean(d2_gains) or 0.0,
        "d2_candidate_pool_growth_ratio": _mean(d2_growth) or 0.0,
        "oracle_terminal_upper_bound_gain": _mean(oracle_gains) or 0.0,
        "d2_fraction_of_oracle_gain_recovered": _mean(fractions) or 0.0,
        "d2_reduces_psi_on_primary": all(delta < 0.0 for delta in d2_psi),
        "d2_improves_answer_pool_on_primary": all(gain > 0.0 for gain in d2_gains),
        "d2_pool_growth_controlled_on_primary": all(growth <= 1.50 for growth in d2_growth),
        "psi_better_aligned_than_phi_on_primary": all(psi_better),
    }


__all__ = [
    "D2_ROLE_LABELS",
    "OBJECTIVE_TERMINAL_VARIANTS",
    "SUPPORT_TREE_OBJECTIVE_DECISIONS",
    "SUPPORT_TREE_OBJECTIVE_RECOMMENDATIONS",
    "aggregate_objective_rows",
    "classify_d2_terminal_role",
    "d2_role_distribution",
    "objective_alignment_rows",
    "objective_alignment_summary",
    "support_tree_objective_signal",
    "validate_support_tree_recommendation",
]
