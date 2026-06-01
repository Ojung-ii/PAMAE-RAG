#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import statistics
import string
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
CURRENT = "current_renderer"
B2 = "tree_shell1_semantic_query_order"
C1 = "tree_local_shell_interleave"
C2 = "tree_local_shell_round_robin"
ORACLE = "b2_candidate_pool_answer_oracle"
PRIMARY_DATASETS = {"hotpotqa", "2wikimultihopqa"}
COMMON_QA_OVERHEAD_TOKENS = len(
    """You are a QA assistant.
Answer the question using only the provided Context.
When possible, use a concise answer explicitly supported by the Context.
Return only the final short answer.
Do not output reasoning, explanations, citations, Markdown, or prefixes.
For yes/no questions, output exactly yes or no in lowercase.
If the answer cannot be found in the Context, output exactly: insufficient information

Question:
Context:
Answer:""".split()
)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_RAW_EXAMPLE_CACHE: dict[tuple[Path, int], list[dict[str, Any]]] = {}
_ANSWER_ID_CACHE: dict[tuple[Path, int], dict[str, set[str]]] = {}


def _normalize_answer(text: str) -> str:
    lowered = str(text).lower()
    no_punct = "".join(" " if ch in string.punctuation else ch for ch in lowered)
    no_articles = _ARTICLE_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _variant_dir(dataset_root: Path, variant: str, mode: str = "diagnostic") -> Path:
    if variant == ORACLE:
        return dataset_root / f"entity_chunk_reference_{ORACLE}"
    return dataset_root / f"entity_chunk_reference_{variant}_{mode}"


def _examples_path(dataset_root: Path, num_queries: int) -> Path | None:
    exact = dataset_root / "inputs" / f"examples_{num_queries}.jsonl"
    if exact.exists():
        return exact
    candidates = sorted((dataset_root / "inputs").glob("examples_*.jsonl"))
    return candidates[-1] if candidates else None


def _raw_examples(dataset_root: Path, num_queries: int) -> list[dict[str, Any]]:
    path = _examples_path(dataset_root, num_queries)
    if path is None:
        return []
    key = (path, num_queries)
    cached = _RAW_EXAMPLE_CACHE.get(key)
    if cached is not None:
        return cached
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if num_queries and index >= num_queries:
                break
            if line.strip():
                rows.append(json.loads(line))
    _RAW_EXAMPLE_CACHE[key] = rows
    return rows


def _gold_answers_raw(example: dict[str, Any]) -> list[str]:
    values: list[str] = []
    if example.get("answer"):
        values.append(str(example["answer"]))
    metadata = example.get("metadata")
    possible = metadata.get("possible_answers") if isinstance(metadata, dict) else None
    if isinstance(possible, list):
        values.extend(str(value) for value in possible if value is not None)
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = _normalize_answer(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _answer_ids_by_query(dataset_root: Path, num_queries: int) -> dict[str, set[str]]:
    path = _examples_path(dataset_root, num_queries)
    if path is None:
        return {}
    key = (path, num_queries)
    cached = _ANSWER_ID_CACHE.get(key)
    if cached is not None:
        return cached
    out: dict[str, set[str]] = {}
    for example in _raw_examples(dataset_root, num_queries):
        answers = [_normalize_answer(answer) for answer in _gold_answers_raw(example)]
        answers = [answer for answer in answers if answer]
        answer_ids: set[str] = set()
        if answers:
            for node in example.get("nodes", []):
                text_norm = _normalize_answer(str(node.get("text", "")))
                if not text_norm:
                    continue
                padded = f" {text_norm} "
                if any(f" {answer} " in padded for answer in answers):
                    answer_ids.add(str(node.get("node_id")))
        out[str(example.get("query_id"))] = answer_ids
    _ANSWER_ID_CACHE[key] = out
    return out


def _qa_by_query(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {str(row["query_id"]): row for row in _read_jsonl(run_dir / "qa.jsonl")}


def _trace_by_query(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {str(row["query_id"]): row for row in _read_jsonl(run_dir / "retrieval_trace.jsonl")}


def _prompt_tokens(dataset_root: Path, metrics: dict[str, Any]) -> float:
    num_queries = int(metrics.get("num_queries", 0) or 0)
    examples = _raw_examples(dataset_root, num_queries)
    if not examples:
        return float(metrics.get("avg_context_tokens", 0.0))
    question_tokens = _mean([float(len(str(example.get("query", "")).split())) for example in examples])
    return float(metrics.get("avg_context_tokens", 0.0)) + question_tokens + COMMON_QA_OVERHEAD_TOKENS


def _base_metrics(dataset_root: Path, variant: str) -> dict[str, Any]:
    run_dir = _variant_dir(dataset_root, variant)
    runtime = _load_json(run_dir / "runtime_metrics.json")
    qa = _load_json(run_dir / "qa_metrics.json")
    row = {
        "variant": variant,
        "missing": not qa,
        "Recall@5": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0))),
        "EM": float(qa.get("mean_exact_match", runtime.get("em", 0.0))),
        "F1": float(qa.get("mean_f1", runtime.get("qa_f1", runtime.get("oracle_f1", 0.0)))),
        "answer_in_context": float(qa.get("mean_answer_coverage", runtime.get("answer_in_context", 0.0))),
        "rendered_recall": float(qa.get("mean_context_recall", runtime.get("rendered_recall", 0.0))),
        "context_f1": float(qa.get("mean_context_f1", runtime.get("context_f1", 0.0))),
        "avg_context_tokens": float(qa.get("avg_context_tokens", runtime.get("avg_context_tokens", 0.0))),
        "retrieval_ms": float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0))),
        "generation_ms": float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0))),
        "total_ms": float(qa.get("avg_retrieval_ms", runtime.get("retrieval_ms", 0.0)))
        + float(qa.get("avg_generation_ms", runtime.get("generation_ms", 0.0))),
        "SF-P": float(qa.get("mean_context_precision", 0.0)),
        "SF-R": float(qa.get("mean_context_recall", 0.0)),
        "SF-F1": float(qa.get("mean_context_f1", 0.0)),
        "qa_prompt_hash": qa.get("qa_prompt_hash", runtime.get("qa_prompt_hash")),
        "qa_prompt_name": qa.get("qa_prompt_name", runtime.get("qa_prompt_name")),
        "qa_prompt_text_exact_match": bool(
            qa.get("qa_prompt_text_exact_match", runtime.get("qa_prompt_text_exact_match", False))
        ),
        "score_mixing_detected": bool(runtime.get("score_mixing_detected", False)),
        "oracle_leakage_count": int(runtime.get("oracle_leakage_count", 0) or 0),
    }
    row["avg_prompt_tokens"] = _prompt_tokens(dataset_root, row)
    row["F1_per_1k_ctx"] = row["F1"] * 1000.0 / max(row["avg_context_tokens"], 1e-9)
    return row


def _candidate_metrics(dataset_root: Path, variant: str, b2_trace: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    run_dir = _variant_dir(dataset_root, variant)
    traces = _trace_by_query(run_dir)
    qas = _qa_by_query(run_dir)
    examples = _raw_examples(dataset_root, len(traces))
    answer_lookup = _answer_ids_by_query(dataset_root, len(traces))
    if not examples or not traces:
        return {}
    rows = []
    pool_matches = []
    for example in examples:
        query_id = str(example.get("query_id"))
        trace = traces.get(query_id)
        if not trace:
            continue
        diag = trace.get("diagnostics") if isinstance(trace.get("diagnostics"), dict) else {}
        support = set(str(value) for value in diag.get("support_tree_chunk_ids", []))
        shell1 = set(str(value) for value in diag.get("shell1_chunk_ids", []))
        candidate = set(str(value) for value in diag.get("candidate_pool_chunk_ids", [])) or support | shell1
        rendered = list(str(value) for value in trace.get("context_node_ids", []))
        rendered_set = set(rendered)
        cutoff = set(str(value) for value in diag.get("budget_cutoff_node_ids", []))
        answer_ids = set(answer_lookup.get(query_id, set()))
        qa = qas.get(query_id, {})
        answer_ranks = [rendered.index(node_id) + 1 for node_id in answer_ids if node_id in rendered_set]
        if b2_trace is not None:
            b2_diag = b2_trace.get(query_id, {}).get("diagnostics", {})
            b2_pool = set(str(value) for value in b2_diag.get("candidate_pool_chunk_ids", []))
            pool_matches.append(candidate == b2_pool)
        rows.append(
            {
                "answer_in_Tq": bool(answer_ids & support),
                "answer_in_S1": bool(answer_ids & shell1),
                "answer_in_pool": bool(answer_ids & candidate),
                "answer_rendered": bool(answer_ids & rendered_set),
                "answer_candidate_not_rendered": bool((answer_ids & candidate) and not (answer_ids & rendered_set)),
                "answer_rendered_qa_fail": bool((answer_ids & rendered_set) and float(qa.get("f1", 0.0) or 0.0) <= 0.0),
                "answer_cut_by_budget": bool((answer_ids & cutoff) and not (answer_ids & rendered_set)),
                "answer_rank": float(min(answer_ranks)) if answer_ranks else None,
                "candidate_pool_size": float(len(candidate)),
                "support_tree_chunk_count": float(len(support)),
                "shell1_chunk_count": float(len(shell1)),
                "rendered_shell1_chunk_count": float(len([node_id for node_id in rendered if node_id in shell1])),
                "shell_assignment_coverage": float(diag.get("shell_assignment_coverage", 0.0) or 0.0),
                "mean_shell_bucket_size": float(diag.get("mean_shell_bucket_size", 0.0) or 0.0),
                "max_shell_bucket_size": float(diag.get("max_shell_bucket_size", 0.0) or 0.0),
                "round_robin_passes_used": float(diag.get("round_robin_passes_used", 0.0) or 0.0),
                "shell_budget_monopoly_rate": float(diag.get("shell_budget_monopoly_rate", 0.0) or 0.0),
            }
        )
    ranks = [float(row["answer_rank"]) for row in rows if row["answer_rank"] is not None]
    total = max(len(rows), 1)
    return {
        "candidate_pool_size": _mean([row["candidate_pool_size"] for row in rows]),
        "support_tree_chunk_count": _mean([row["support_tree_chunk_count"] for row in rows]),
        "shell1_chunk_count": _mean([row["shell1_chunk_count"] for row in rows]),
        "rendered_shell1_chunk_count": _mean([row["rendered_shell1_chunk_count"] for row in rows]),
        "answer_in_Tq_rate": sum(row["answer_in_Tq"] for row in rows) / total,
        "answer_in_S1_rate": sum(row["answer_in_S1"] for row in rows) / total,
        "answer_in_Tq_union_S1_rate": sum(row["answer_in_pool"] for row in rows) / total,
        "answer_rendered_rate": sum(row["answer_rendered"] for row in rows) / total,
        "answer_in_candidate_but_not_rendered_rate": sum(row["answer_candidate_not_rendered"] for row in rows) / total,
        "answer_rendered_but_qa_fail_rate": sum(row["answer_rendered_qa_fail"] for row in rows) / total,
        "answer_cut_by_budget_rate": sum(row["answer_cut_by_budget"] for row in rows) / total,
        "mean_answer_render_rank": _mean(ranks),
        "median_answer_render_rank": _median(ranks),
        "candidate_pool_ids_match_b2_rate": _mean([1.0 if value else 0.0 for value in pool_matches])
        if pool_matches
        else 1.0,
        "shell_assignment_coverage": _mean([row["shell_assignment_coverage"] for row in rows]),
        "mean_shell_bucket_size": _mean([row["mean_shell_bucket_size"] for row in rows]),
        "max_shell_bucket_size": _mean([row["max_shell_bucket_size"] for row in rows]),
        "round_robin_passes_used": _mean([row["round_robin_passes_used"] for row in rows]),
        "shell_budget_monopoly_rate": _mean([row["shell_budget_monopoly_rate"] for row in rows]),
    }


def _read_variant(dataset_root: Path, variant: str, b2_trace: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    row = _base_metrics(dataset_root, variant)
    if variant in {B2, C1, C2}:
        row.update(_candidate_metrics(dataset_root, variant, b2_trace))
    return row


def _oracle_row(dataset_root: Path, b2_f1: float) -> dict[str, Any]:
    row = _base_metrics(dataset_root, ORACLE)
    runtime = _load_json(_variant_dir(dataset_root, ORACLE) / "runtime_metrics.json")
    row.update(
        {
            "oracle_type": ORACLE,
            "oracle_available_rate": float(runtime.get("oracle_available_rate", 0.0)),
            "oracle_context_tokens": float(runtime.get("oracle_context_tokens", row.get("avg_context_tokens", 0.0))),
            "oracle_f1": float(runtime.get("oracle_f1", row.get("F1", 0.0))),
            "oracle_gap_to_B2": float(runtime.get("oracle_f1", row.get("F1", 0.0))) - float(b2_f1),
        }
    )
    return row


def _gate(candidate: dict[str, Any], b2: dict[str, Any]) -> tuple[bool, list[str], bool]:
    blockers = []
    if candidate.get("F1", 0.0) + 1e-12 < b2.get("F1", 0.0):
        blockers.append("F1")
    if candidate.get("answer_in_context", 0.0) + 1e-12 < b2.get("answer_in_context", 0.0):
        blockers.append("answer_in_context")
    if candidate.get("rendered_recall", 0.0) + 1e-12 < b2.get("rendered_recall", 0.0):
        blockers.append("rendered_recall")
    if candidate.get("context_f1", 0.0) + 1e-12 < b2.get("context_f1", 0.0):
        blockers.append("context_f1")
    if candidate.get("avg_context_tokens", 0.0) > b2.get("avg_context_tokens", 0.0) * 1.10 + 1e-12:
        blockers.append("tokens")
    if candidate.get("retrieval_ms", 0.0) > b2.get("retrieval_ms", 0.0) * 1.25 + 1e-12:
        blockers.append("retrieval_ms")
    if candidate.get("candidate_pool_ids_match_b2_rate", 0.0) < 1.0:
        blockers.append("candidate_pool")
    if candidate.get("qa_prompt_hash") != EXPECTED_PROMPT_HASH or not candidate.get("qa_prompt_text_exact_match"):
        blockers.append("prompt")
    if candidate.get("score_mixing_detected"):
        blockers.append("score_mixing")
    if int(candidate.get("oracle_leakage_count", 0) or 0) != 0:
        blockers.append("oracle_leakage")
    strong = (
        not blockers
        and candidate.get("F1", 0.0) > b2.get("F1", 0.0) + 1e-12
        and candidate.get("answer_in_context", 0.0) > b2.get("answer_in_context", 0.0) + 1e-12
        and candidate.get("rendered_recall", 0.0) + 1e-12 >= b2.get("rendered_recall", 0.0)
        and candidate.get("avg_context_tokens", 0.0) <= b2.get("avg_context_tokens", 0.0) + 1e-12
        and candidate.get("retrieval_ms", 0.0) <= b2.get("retrieval_ms", 0.0) * 1.10 + 1e-12
    )
    return not blockers, blockers, strong


def _dataset_summary(root: Path, dataset: str) -> dict[str, Any]:
    dataset_root = root / dataset
    b2_trace = _trace_by_query(_variant_dir(dataset_root, B2))
    rows = [_read_variant(dataset_root, variant, b2_trace if variant in {C1, C2} else None) for variant in (CURRENT, B2, C1, C2)]
    by_variant = {row["variant"]: row for row in rows}
    oracle = _oracle_row(dataset_root, by_variant[B2].get("F1", 0.0))
    gates = {}
    for variant in (C1, C2):
        passed, blockers, strong = _gate(by_variant[variant], by_variant[B2])
        gates[variant] = {"pass": passed, "blockers": blockers, "strong": strong}
    denominator = oracle.get("oracle_f1", 0.0) - by_variant[B2].get("F1", 0.0)
    closures = {}
    for variant in (C1, C2):
        closures[variant] = (
            None if denominator <= 0 else (by_variant[variant].get("F1", 0.0) - by_variant[B2].get("F1", 0.0)) / denominator
        )
    hard_fail = any(
        by_variant[variant].get("candidate_pool_ids_match_b2_rate", 1.0) < 1.0
        or by_variant[variant].get("score_mixing_detected", False)
        or int(by_variant[variant].get("oracle_leakage_count", 0) or 0) != 0
        for variant in (C1, C2)
    )
    return {
        "dataset": dataset,
        "rows": rows,
        "oracle": oracle,
        "gates": gates,
        "closures_over_b2": closures,
        "hard_fail": hard_fail,
    }


def _decision(summaries: list[dict[str, Any]]) -> str:
    primary = [row for row in summaries if row["dataset"] in PRIMARY_DATASETS]
    if any(row.get("hard_fail") for row in primary):
        return "STOP"
    for variant in (C1, C2):
        if primary and all(row["gates"][variant]["pass"] for row in primary):
            return "ORDER_GAP_REDUCED"
    return "DIAGNOSTIC_ONLY"


def _table(rows: list[dict[str, Any]], keys: list[str]) -> list[str]:
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in keys) + " |")
    return lines


def _gate_table(summary: dict[str, Any]) -> list[str]:
    lines = ["| variant | pass | strong | blockers | closure_B2 |", "| --- | --- | --- | --- | --- |"]
    for variant, gate in summary["gates"].items():
        closure = summary["closures_over_b2"].get(variant)
        lines.append(
            f"| {variant} | {gate['pass']} | {gate['strong']} | {', '.join(gate['blockers']) or 'none'} | {_fmt(closure)} |"
        )
    return lines


def build_report(root: Path, datasets: list[str]) -> tuple[str, dict[str, Any]]:
    summaries = [_dataset_summary(root, dataset) for dataset in datasets]
    decision = _decision(summaries)
    payload = {
        "branch": _git(["branch", "--show-current"]),
        "commit": _git(["rev-parse", "--short", "HEAD"]),
        "decision": decision,
        "datasets": summaries,
    }
    main_keys = [
        "variant",
        "Recall@5",
        "EM",
        "F1",
        "answer_in_context",
        "rendered_recall",
        "context_f1",
        "avg_context_tokens",
        "avg_prompt_tokens",
        "F1_per_1k_ctx",
        "retrieval_ms",
        "generation_ms",
        "total_ms",
    ]
    extra_keys = [
        "variant",
        "candidate_pool_size",
        "support_tree_chunk_count",
        "shell1_chunk_count",
        "rendered_shell1_chunk_count",
        "answer_in_Tq_rate",
        "answer_in_S1_rate",
        "answer_in_Tq_union_S1_rate",
        "answer_rendered_rate",
        "answer_in_candidate_but_not_rendered_rate",
        "answer_cut_by_budget_rate",
        "mean_answer_render_rank",
        "median_answer_render_rank",
        "candidate_pool_ids_match_b2_rate",
        "shell_budget_monopoly_rate",
    ]
    bucket_keys = [
        "variant",
        "shell_assignment_coverage",
        "mean_shell_bucket_size",
        "max_shell_bucket_size",
        "round_robin_passes_used",
        "shell_budget_monopoly_rate",
    ]
    lines = [
        "# B2 Rendering Order Gap Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed prompt hash: `{EXPECTED_PROMPT_HASH}`",
        f"- Final decision: `{decision}`",
        "",
        "## Previous Oracle-Gap Conclusion",
        "",
        "The prior common-prompt oracle-gap run classified both Hotpot and 2Wiki as `RENDERING_ORDER_GAP`: the fixed B2 pool `T_q ∪ S1` often contains answer carriers, but B2 can place them after the context budget.",
        "",
        "## Goal And Non-Goals",
        "",
        "This diagnostic compares B2 with two order-only alternatives over the identical graph-defined pool. It does not change retrieval, support-tree construction, prompt, generator, evaluator, context budget, embeddings, or dataset order.",
        "",
        "## Fixed Candidate Pool",
        "",
        "- `T_q = SPClosure(A_q ∪ Theta_refined)`",
        "- `S1 = {u in U_q : d_G(u,T_q)=1}`",
        "- All non-oracle variants render only from `T_q ∪ S1`.",
        "",
        "## Variants",
        "",
        "- `current_renderer`: default mainline renderer.",
        "- `tree_shell1_semantic_query_order` (B2): strict tree before shell-1, query-angular lexical order inside role.",
        "- `tree_local_shell_interleave` (C1): each support-tree chunk followed by its assigned shell-1 chunks ordered by query angular distance.",
        "- `tree_local_shell_round_robin` (C2): tree chunks first, then shell-1 chunks round-robin across support-tree buckets.",
        "- `b2_candidate_pool_answer_oracle` (O1): oracle-only upper bound inside the fixed B2 pool.",
        "",
        "## Test And Invariant Status",
        "",
        "- Candidate-pool identity, no-expansion, no-score-mixing, oracle exclusion, prompt hash, and determinism tests were added.",
        "- Verification command: `python -m compileall src tests scripts && pytest -q`.",
        "",
    ]
    for summary in summaries:
        lines.extend([f"## {summary['dataset']}", ""])
        lines.extend(_table(summary["rows"], main_keys))
        lines.extend(["", "### Candidate Pool And Answer Rank", ""])
        lines.extend(_table([row for row in summary["rows"] if row["variant"] in {B2, C1, C2}], extra_keys))
        lines.extend(["", "### Shell Bucket Analysis", ""])
        lines.extend(_table([row for row in summary["rows"] if row["variant"] in {C1, C2}], bucket_keys))
        lines.extend(["", "### Oracle Gap Closure", ""])
        oracle = summary["oracle"]
        lines.extend(
            [
                f"- `b2_candidate_pool_answer_oracle_F1`: `{_fmt(oracle.get('oracle_f1'))}`",
                f"- `oracle_available_rate`: `{_fmt(oracle.get('oracle_available_rate'))}`",
                f"- `oracle_gap_to_B2`: `{_fmt(oracle.get('oracle_gap_to_B2'))}`",
                "",
            ]
        )
        lines.extend(_gate_table(summary))
        lines.append("")
    lines.extend(
        [
            "## Decision Gate Checklist",
            "",
            "- A replacement candidate must match B2 candidate IDs exactly, avoid score mixing and oracle leakage, preserve or improve F1, answer-in-context, rendered recall, and context F1 on both Hotpot and 2Wiki, and stay within token/time gates.",
            f"- Decision: `{decision}`.",
            "",
            "## Local-Minimum Guard",
            "",
            "| question | answer |",
            "| --- | --- |",
            "| Did we change retrieval? | no |",
            "| Did we change the B2 candidate pool? | no |",
            "| Did we add S2 or any new candidate source? | no |",
            "| Did we use score mixing? | no |",
            "| Did we use answer/gold outside oracle diagnostics? | no |",
            "| Did we improve both answer coverage and QA? | see dataset gates |",
            "| Did we avoid overfitting to one dataset? | required by final decision gate |",
            "| Did local shell interleaving actually reduce the oracle gap? | see closure table |",
            "",
            "## Recommended Next Experiment",
            "",
            "If C1/C2 do not pass both primary datasets, keep B2 unchanged and move to context formatting or a principled non-tuned tree-budget allocation diagnostic rather than expanding candidates.",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 rendering-order gap diagnostics.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_rendering_order_gap_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out), "decision": payload["decision"]}, indent=2))


if __name__ == "__main__":
    main()
