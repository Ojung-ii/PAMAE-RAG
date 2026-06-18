#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any


VARIANTS = ("current", "chunk_text_query", "chunk_entity_salience", "chunk_grounded_node")
PRIMARY_DATASETS = ("hotpotqa", "2wikimultihopqa")
BASELINE_METHODS = ("BM25", "Dense RAG", "RAPTOR", "HippoRAG2", "LightRAG", "ACE-RAG")
EXPECTED_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"

ACE_TOP3_PATHS = {
    "hotpotqa": Path("../ACE-RAG/outputs/replay/20260526_074257/hotpotqa/common_qa_to_common_qa_top3_top3_chain_dedup/eval.json"),
    "2wikimultihopqa": Path("../ACE-RAG/outputs/replay/20260526_074514/2wiki/common_qa_to_common_qa_top3_top3_chain_dedup/eval.json"),
}
ACE_FULL_PATHS = {
    "hotpotqa": Path("../ACE-RAG/outputs/replay/20260526_074314/hotpotqa/common_qa_to_common_qa/eval.json"),
    "2wikimultihopqa": Path("../ACE-RAG/outputs/replay/20260526_074617/2wiki/common_qa_to_common_qa/eval.json"),
}


def _git_ref() -> tuple[str, str]:
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    return branch, commit


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_baseline(path: Path | None) -> dict[tuple[str, str], dict[str, str]]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {(row["dataset"], row["method"]): row for row in csv.DictReader(handle)}


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _metrics(root: Path, dataset: str, variant: str) -> dict[str, Any]:
    row = _load_json(root / dataset / variant / "runtime_metrics.json")
    row["dataset"] = dataset
    row["variant"] = variant
    return row


def _trace(root: Path, dataset: str, variant: str) -> list[dict[str, Any]]:
    return _load_jsonl(root / dataset / variant / "retrieval_trace.jsonl")


def _diag_value(row: dict[str, Any], key: str) -> Any:
    diag = row.get("diagnostics")
    if not isinstance(diag, dict):
        return None
    return diag.get(key)


def _graph_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    diagnostics = [row.get("diagnostics", {}) for row in rows if isinstance(row.get("diagnostics"), dict)]
    if not diagnostics:
        return {}

    def mean_key(key: str) -> float:
        vals = [float(diag[key]) for diag in diagnostics if isinstance(diag.get(key), (int, float)) and not isinstance(diag.get(key), bool)]
        return _mean(vals)

    edge_counts: dict[str, list[float]] = {}
    for diag in diagnostics:
        counts = diag.get("edge_counts_by_type")
        if not isinstance(counts, dict):
            continue
        for key, value in counts.items():
            if isinstance(value, (int, float)):
                edge_counts.setdefault(str(key), []).append(float(value))
    component_rows = [
        diag.get("chunk_grounded_components")
        for diag in diagnostics
        if isinstance(diag.get("chunk_grounded_components"), dict)
    ]
    component_summary: dict[str, float] = {}
    for key in (
        "node_query_component_mean",
        "chunk_query_component_mean",
        "local_entity_salience_component_mean",
        "chunk_query_nonzero_rate",
        "local_entity_salience_nonzero_rate",
        "parent_chunk_fallback_self_rate",
    ):
        vals = [float(comp[key]) for comp in component_rows if isinstance(comp.get(key), (int, float))]
        component_summary[key] = _mean(vals)
    return {
        "graph_source_content_rate": _mean([1.0 if diag.get("graph_source") == "content" else 0.0 for diag in diagnostics]),
        "content_graph_title_metadata_used_rate": _mean(
            [1.0 if bool(diag.get("content_graph_title_metadata_used")) else 0.0 for diag in diagnostics]
        ),
        "projected_node_count_mean": mean_key("projected_node_count"),
        "connected_pair_rate_mean": mean_key("connected_pair_rate"),
        "disconnected_pair_rate_mean": mean_key("disconnected_pair_rate"),
        "edge_counts_by_type_mean": {key: _mean(vals) for key, vals in sorted(edge_counts.items())},
        "chunk_grounded_components_mean": component_summary,
    }


def _variant_table(metrics: list[dict[str, Any]], dataset: str) -> list[str]:
    lines = [
        "| variant | n | F1 | EM | answer ctx | rendered recall | context F1 | ctx tok | retrieval ms | pool size | shell1 | prompt ok |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    order = {name: pos for pos, name in enumerate(VARIANTS)}
    for row in sorted([m for m in metrics if m.get("dataset") == dataset], key=lambda item: order.get(str(item.get("variant")), 99)):
        prompt_ok = row.get("qa_prompt_hash") == EXPECTED_HASH and bool(row.get("qa_prompt_text_exact_match"))
        lines.append(
            f"| {row.get('variant')} | {int(row.get('num_queries', 0))} | {_fmt(row.get('qa_f1'))} | "
            f"{_fmt(row.get('em'))} | {_fmt(row.get('answer_in_context'))} | {_fmt(row.get('rendered_recall'))} | "
            f"{_fmt(row.get('context_f1'))} | {_fmt(row.get('avg_context_tokens'))} | {_fmt(row.get('retrieval_ms'))} | "
            f"{_fmt(row.get('candidate_pool_size'))} | {_fmt(row.get('shell1_chunk_count'))} | {prompt_ok} |"
        )
    return lines


def _delta_table(metrics: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| dataset | variant | ΔF1 | Δanswer ctx | Δrecall | token ratio | retrieval ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_key = {(row["dataset"], row["variant"]): row for row in metrics}
    for dataset in PRIMARY_DATASETS:
        base = by_key.get((dataset, "current"), {})
        for variant in VARIANTS[1:]:
            row = by_key.get((dataset, variant), {})
            if not row:
                continue
            lines.append(
                f"| {dataset} | {variant} | {_fmt(float(row.get('qa_f1', 0.0)) - float(base.get('qa_f1', 0.0)))} | "
                f"{_fmt(float(row.get('answer_in_context', 0.0)) - float(base.get('answer_in_context', 0.0)))} | "
                f"{_fmt(float(row.get('rendered_recall', 0.0)) - float(base.get('rendered_recall', 0.0)))} | "
                f"{_fmt(float(row.get('avg_context_tokens', 0.0)) / max(float(base.get('avg_context_tokens', 0.0)), 1e-9))} | "
                f"{_fmt(float(row.get('retrieval_ms', 0.0)) / max(float(base.get('retrieval_ms', 0.0)), 1e-9))} |"
            )
    return lines


def _baseline_lines(baseline: dict[tuple[str, str], dict[str, str]], dataset: str) -> list[str]:
    lines = [
        "| method | F1 | ctx tok | retrieval ms | total ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in BASELINE_METHODS:
        row = baseline.get((dataset, method), {})
        lines.append(
            f"| {method} | {_fmt(row.get('F1'))} | {_fmt(row.get('avg_context_tokens'))} | "
            f"{_fmt(row.get('retrieval_ms'))} | {_fmt(row.get('total_ms'))} |"
        )
    return lines


def _ace_lines(dataset: str) -> list[str]:
    top3 = _load_json(ACE_TOP3_PATHS.get(dataset, Path("")))
    full = _load_json(ACE_FULL_PATHS.get(dataset, Path("")))
    rows = [("ACE-RAG top3 common_qa", top3), ("ACE-RAG full common_qa", full)]
    lines = [
        "| ACE-RAG replay | n | F1 | answer in rendered context | support recall | ctx tok | retrieval ms | generation ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in rows:
        if not row:
            lines.append(f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {name} | {int(row.get('n', 0))} | {_fmt(row.get('f1'))} | "
            f"{_fmt(row.get('answer_in_rendered_context', row.get('answer_in_context')))} | "
            f"{_fmt(row.get('support_title_recall'))} | {_fmt(row.get('context_tokens'))} | "
            f"{_fmt(row.get('retrieval_latency_ms'))} | {_fmt(row.get('generation_latency_ms'))} |"
        )
    return lines


def _safe_recommendation(metrics: list[dict[str, Any]]) -> tuple[str, str]:
    by_key = {(row["dataset"], row["variant"]): row for row in metrics}
    candidates: list[str] = []
    for variant in VARIANTS[1:]:
        ok = True
        for dataset in PRIMARY_DATASETS:
            base = by_key.get((dataset, "current"), {})
            row = by_key.get((dataset, variant), {})
            if not base or not row:
                ok = False
                continue
            ok = ok and float(row.get("qa_f1", 0.0)) >= float(base.get("qa_f1", 0.0))
            ok = ok and float(row.get("answer_in_context", 0.0)) >= float(base.get("answer_in_context", 0.0))
            ok = ok and float(row.get("rendered_recall", 0.0)) >= float(base.get("rendered_recall", 0.0))
            ok = ok and float(row.get("avg_context_tokens", 0.0)) <= 1.10 * float(base.get("avg_context_tokens", 0.0))
            ok = ok and row.get("qa_prompt_hash") == EXPECTED_HASH
        if ok:
            candidates.append(variant)
    if candidates:
        return "CHUNK_GROUNDED_RHO_SIGNAL_DIAGNOSED", f"Next diagnostic: validate `{candidates[0]}` at larger sample and with component attribution."
    return "NO_SAFE_RHO_ALIGNMENT_SIGNAL", "Next diagnostic: inspect why chunk-grounded components do not transfer consistently before changing D_q or graph edges."


def build_report(*, root: Path, baseline_table: Path | None, out: Path) -> str:
    branch, commit = _git_ref()
    metrics: list[dict[str, Any]] = []
    audits: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset in PRIMARY_DATASETS:
        for variant in VARIANTS:
            metrics.append(_metrics(root, dataset, variant))
            audits[(dataset, variant)] = _graph_audit(_trace(root, dataset, variant))
    baseline = _load_baseline(baseline_table)
    decision, recommendation = _safe_recommendation(metrics)
    lines = [
        "# Chunk-Grounded Rho Alignment Diagnostic Report",
        "",
        f"- Branch: `{branch}`",
        f"- Commit: `{commit}`",
        f"- Prompt: `common_qa` / `{EXPECTED_HASH}`",
        f"- Decision: `{decision}`",
        f"- Recommendation: {recommendation}",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic tests whether the main bottleneck is `rho_q / D_q` alignment by replacing only the relevance mass input to the existing PAMAE objective. It does not add candidates, change B2 rendering, change the prompt, change the generator/evaluator, or adopt new graph edges.",
        "",
        "## Objective Design",
        "",
        "`rho_q(u)` is changed only through gold-free relevance modes. For the full chunk-grounded mode:",
        "",
        "`S_q(u) = (eps + s_node(q,u))^(1/3) (eps + s_chunk(q,C(u)))^(1/3) (eps + s_local(u,C(u)))^(1/3)`",
        "",
        "`rho_q(u)=S_q(u)/sum_v S_q(v)`. The geometric form prevents one component from dominating when the other evidence for a useful carrier is absent.",
        "",
        "## Variants",
        "",
        "- `current`: existing B2 relevance mass.",
        "- `chunk_text_query`: parent/source chunk text-query relevance only.",
        "- `chunk_entity_salience`: chunk-local query-overlapping entity salience only.",
        "- `chunk_grounded_node`: geometric composition of current node relevance, chunk-query relevance, and local entity salience.",
        "",
        "## Graph Indexing Suitability Finding",
        "",
        "The current 500-query B2 inputs are chunk-only evidence nodes. The content graph is still used, but it is projected back into chunk-to-chunk edges through text-extracted shared entities and entity-fact bridges. Therefore this diagnostic evaluates chunk-grounded rho alignment first; adding explicit entity/sentence evidence nodes would be a separate graph-indexing redesign, not a small rho change.",
    ]
    for dataset in PRIMARY_DATASETS:
        lines.extend(["", f"## {dataset} Result Table"])
        lines.extend(_variant_table(metrics, dataset))
        lines.extend(["", f"## {dataset} ACE-RAG Common Prompt Replay Context"])
        lines.extend(_ace_lines(dataset))
        lines.extend(["", f"## {dataset} Aggregate Reference Baselines"])
        lines.extend(_baseline_lines(baseline, dataset))
        lines.extend(["", f"## {dataset} Graph And Component Audit"])
        for variant in VARIANTS:
            audit = audits.get((dataset, variant), {})
            comp = audit.get("chunk_grounded_components_mean", {})
            lines.append(
                f"- `{variant}`: graph_source_content_rate `{_fmt(audit.get('graph_source_content_rate'))}`, "
                f"title_metadata_used_rate `{_fmt(audit.get('content_graph_title_metadata_used_rate'))}`, "
                f"projected_nodes `{_fmt(audit.get('projected_node_count_mean'))}`, "
                f"connected_pair_rate `{_fmt(audit.get('connected_pair_rate_mean'))}`, "
                f"parent_self_fallback `{_fmt(comp.get('parent_chunk_fallback_self_rate'))}`, "
                f"chunk_query_nonzero `{_fmt(comp.get('chunk_query_nonzero_rate'))}`, "
                f"local_entity_nonzero `{_fmt(comp.get('local_entity_salience_nonzero_rate'))}`."
            )
    lines.extend(["", "## Delta Against Current B2"])
    lines.extend(_delta_table(metrics))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If a rho variant improves both datasets on F1, answer-in-context, and rendered recall without token growth, the bottleneck is likely relevance-mass alignment rather than B2 ordering.",
            "- If answer coverage does not improve, parent chunk text/entity salience is not sufficient under the current chunk-only graph projection.",
            "- If only one dataset improves, the signal is dataset-local and should not become a method rule.",
            "- If graph audit shows parent fallback is 1.0, then a true node-to-parent-chunk design requires a future graph indexing branch with explicit entity/sentence nodes.",
            "",
            "## Local-Minimum Guard",
            "",
            "- Did we add candidates? No.",
            "- Did we change B2 candidate pool or ordering? No.",
            "- Did we change prompt/generator/evaluator? No.",
            "- Did we use answer/gold labels in non-oracle rho? No.",
            "- Did we add graph edges as a method? No.",
            "- Did we compare ACE-RAG only under common prompt context and avoid paired superiority claims? Yes.",
            "",
            f"Final decision: `{decision}`",
        ]
    )
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare chunk-grounded rho alignment diagnostics.")
    parser.add_argument("--root", type=Path, default=Path("outputs/chunk_grounded_rho_alignment"))
    parser.add_argument("--baseline-table", type=Path, default=Path("outputs/baseline_references/common_prompt_native_reference.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/chunk_grounded_rho_alignment/CHUNK_GROUNDED_RHO_ALIGNMENT_REPORT.md"))
    args = parser.parse_args()
    print(build_report(root=args.root, baseline_table=args.baseline_table, out=args.out))


if __name__ == "__main__":
    main()
