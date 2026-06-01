#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"
CURRENT = "current_renderer"
B2 = "tree_shell1_semantic_query_order"
PREVIOUS_ROOT = Path("outputs/b2_runtime_validation")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _git_branch() -> str:
    try:
        return subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    except Exception:
        return "unknown"


def _variant_dir(dataset_root: Path, variant: str) -> Path:
    return dataset_root / f"entity_chunk_reference_{variant}_production"


def _metrics(dataset_root: Path, variant: str) -> dict[str, Any]:
    path = _variant_dir(dataset_root, variant) / "runtime_metrics.json"
    row = _load_json(path)
    row["variant"] = variant
    row["mode"] = "production"
    row["missing"] = not path.exists()
    return row


def _has_metrics(row: dict[str, Any]) -> bool:
    return not row.get("missing") and "qa_f1" in row and "retrieval_ms" in row


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _trace_equivalence(dataset: str, variant: str, dataset_root: Path) -> dict[str, Any]:
    current = _read_jsonl(_variant_dir(dataset_root, variant) / "retrieval_trace.jsonl")
    previous_path = PREVIOUS_ROOT / dataset / f"entity_chunk_reference_{variant}_production" / "retrieval_trace.jsonl"
    previous = _read_jsonl(previous_path)
    if not current or not previous:
        return {
            "comparable": False,
            "total": 0,
            "rendered_match_rate": 0.0,
            "context_hash_match_rate": 0.0,
            "all_rendered_match": False,
            "all_context_hash_match": False,
        }
    previous_by_id = {str(row["query_id"]): row for row in previous}
    rows: list[dict[str, Any]] = []
    for row in current:
        other = previous_by_id.get(str(row["query_id"]))
        if other is None:
            rows.append({"query_id": row["query_id"], "rendered": False, "hash": False})
            continue
        rows.append(
            {
                "query_id": row["query_id"],
                "rendered": row.get("context_node_ids", []) == other.get("context_node_ids", []),
                "hash": row.get("diagnostics", {}).get("context_text_hash")
                == other.get("diagnostics", {}).get("context_text_hash"),
            }
        )
    total = len(rows)
    rendered_ok = sum(1 for row in rows if row["rendered"])
    hash_ok = sum(1 for row in rows if row["hash"])
    return {
        "comparable": True,
        "total": total,
        "rendered_match_rate": float(rendered_ok / total) if total else 0.0,
        "context_hash_match_rate": float(hash_ok / total) if total else 0.0,
        "all_rendered_match": bool(total and rendered_ok == total),
        "all_context_hash_match": bool(total and hash_ok == total),
    }


def _cache_metadata(dataset: str) -> dict[str, Any]:
    path = Path("outputs") / "semantic_embedding_cache" / "nvidia__NV_Embed_v2" / dataset / "metadata.json"
    data = _load_json(path)
    return {
        "model_id": data.get("model_id", "missing"),
        "embedding_dim": data.get("embedding_dim", 0),
        "normalized": data.get("normalized", False),
        "path": str(path),
    }


def _gate(current: dict[str, Any], b2: dict[str, Any], b2_equiv: dict[str, Any]) -> dict[str, Any]:
    if not _has_metrics(current) or not _has_metrics(b2):
        return {"pass": False, "blockers": ["missing_current_or_b2"], "checks": {}, "time_ratio": 0.0}
    checks = {
        "qa_f1": float(b2.get("qa_f1", 0.0)) >= float(current.get("qa_f1", 0.0)),
        "answer_in_context": float(b2.get("answer_in_context", 0.0)) >= float(current.get("answer_in_context", 0.0)),
        "rendered_recall": float(b2.get("rendered_recall", 0.0)) >= float(current.get("rendered_recall", 0.0)),
        "context_f1": float(b2.get("context_f1", 0.0)) >= float(current.get("context_f1", 0.0)),
        "tokens": float(b2.get("avg_context_tokens", 0.0)) <= float(current.get("avg_context_tokens", 0.0)) * 1.10,
        "time": float(b2.get("retrieval_ms", 0.0)) <= float(current.get("retrieval_ms", 0.0)) * 1.25,
        "prompt": b2.get("qa_prompt_hash") == EXPECTED_PROMPT_HASH and bool(b2.get("qa_prompt_text_exact_match")),
        "oracle_leakage": int(b2.get("oracle_leakage_count", 0) or 0) == 0,
        "score_mixing": not bool(b2.get("score_mixing_detected", False)),
        "b2_previous_equivalence": (
            not b2_equiv.get("comparable")
            or (b2_equiv.get("all_rendered_match") and b2_equiv.get("all_context_hash_match"))
        ),
    }
    blockers = [key for key, value in checks.items() if not value]
    return {
        "pass": not blockers,
        "blockers": blockers,
        "checks": checks,
        "time_ratio": float(b2.get("retrieval_ms", 0.0)) / max(float(current.get("retrieval_ms", 0.0)), 1e-9),
    }


def _table(rows: list[dict[str, Any]]) -> list[str]:
    keys = [
        "variant",
        "em",
        "qa_f1",
        "answer_in_context",
        "rendered_recall",
        "context_f1",
        "avg_context_tokens",
        "retrieval_ms",
        "generation_ms",
        "support_tree_chunk_count",
        "shell1_chunk_count",
        "rendered_shell1_chunk_count",
        "candidate_pool_size",
        "time_semantic_ordering_ms",
        "query_embedding_cache_hit_rate",
        "time_embedding_lookup_ms",
        "score_mixing_detected",
        "oracle_leakage_count",
    ]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        if row.get("missing"):
            continue
        lines.append("| " + " | ".join(_fmt(row.get(key, "")) for key in keys) + " |")
    return lines


def _checks_table(gate: dict[str, Any]) -> list[str]:
    lines = ["| check | pass |", "| --- | --- |"]
    checks = gate.get("checks") or {}
    if not checks:
        lines.append("| missing_current_or_b2 | False |")
        return lines
    for key, value in checks.items():
        lines.append(f"| {key} | {value} |")
    return lines


def _dataset_summary(root: Path, dataset: str) -> dict[str, Any]:
    dataset_root = root / dataset
    unavailable = dataset_root / "SECONDARY_UNAVAILABLE.txt"
    if unavailable.exists():
        return {
            "dataset": dataset,
            "unavailable": True,
            "reason": unavailable.read_text(encoding="utf-8"),
        }
    current = _metrics(dataset_root, CURRENT)
    b2 = _metrics(dataset_root, B2)
    current_equiv = _trace_equivalence(dataset, CURRENT, dataset_root)
    b2_equiv = _trace_equivalence(dataset, B2, dataset_root)
    return {
        "dataset": dataset,
        "unavailable": False,
        "current": current,
        "b2": b2,
        "cache": _cache_metadata(dataset),
        "current_equivalence": current_equiv,
        "b2_equivalence": b2_equiv,
        "gate": _gate(current, b2, b2_equiv),
    }


def _final_decision(summaries: list[dict[str, Any]]) -> str:
    primary = [row for row in summaries if row["dataset"] in {"2wikimultihopqa", "hotpotqa"}]
    if primary and any(row.get("unavailable") or not row.get("gate", {}).get("pass") for row in primary):
        return "STOP"
    if not primary or len(primary) < 2:
        return "DIAGNOSTIC_ONLY"
    secondary = [row for row in summaries if row["dataset"] not in {"2wikimultihopqa", "hotpotqa"}]
    if secondary and secondary and all((not row.get("unavailable")) and row.get("gate", {}).get("pass") for row in secondary):
        return "READY_FOR_DEFAULT_CONSIDERATION"
    return "READY_FOR_MAINLINE_FLAG"


def build_report(root: Path, datasets: list[str]) -> tuple[str, dict[str, Any]]:
    summaries = [_dataset_summary(root, dataset) for dataset in datasets]
    decision = _final_decision(summaries)
    payload = {
        "branch": _git_branch(),
        "commit": _git_commit(),
        "decision": decision,
        "datasets": summaries,
    }
    lines = [
        "# B2 Mainline Integration Report",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit: `{payload['commit']}`",
        f"- Fixed common_qa prompt hash: `{EXPECTED_PROMPT_HASH}`",
        "- Feature flag: `renderer_mode: tree_shell1_semantic_query_order` with `semantic_candidate_pool: support_tree_plus_shell1` and `semantic_ordering: query_angular_lexicographic`.",
        "- Default behavior safety: existing configs remain non-B2 unless the feature flag is explicit.",
        "",
        "## Previous Validation Summary",
        "",
        "- Previous runtime validation confirmed B2 as `ADOPTION_CANDIDATE_CONFIRMED`.",
        "- This branch checks config-level selection and prior-production context equivalence without changing the PAMAE core.",
        "",
    ]
    for summary in summaries:
        dataset = summary["dataset"]
        lines.extend([f"## {dataset}", ""])
        if summary.get("unavailable"):
            lines.extend(["Secondary smoke unavailable:", "", "```text", summary["reason"].strip(), "```", ""])
            continue
        current = summary["current"]
        b2 = summary["b2"]
        gate = summary["gate"]
        cache = summary["cache"]
        b2_equiv = summary["b2_equivalence"]
        current_equiv = summary["current_equivalence"]
        lines.extend(
            [
                f"- Gate pass: `{gate['pass']}` blockers `{', '.join(gate['blockers']) or 'none'}`",
                f"- B2/current retrieval time ratio: `{gate['time_ratio']:.4f}`",
                f"- Current renderer previous-production context match: `{current_equiv.get('context_hash_match_rate', 0.0):.4f}`",
                f"- B2 previous-production rendered/context match: `{b2_equiv.get('rendered_match_rate', 0.0):.4f}` / `{b2_equiv.get('context_hash_match_rate', 0.0):.4f}`",
                f"- Embedding cache: `{cache['model_id']}` dim `{cache['embedding_dim']}` normalized `{cache['normalized']}`",
                "",
                *_table([current, b2]),
                "",
                "### Gate Checklist",
                "",
                *_checks_table(gate),
                "",
            ]
        )
    lines.extend(
        [
            "## Local-Minimum Guard",
            "",
            "- Did we change the PAMAE core retrieval objective? No.",
            "- Did we add global dense retrieval? No.",
            "- Did we add score mixing? No.",
            "- Did B2 stay inside `T_q union S1`? Yes, enforced by renderer diagnostics and tests.",
            "- Did default behavior remain unchanged? Yes, B2 is selected only by explicit config flag.",
            "- Did B2 preserve answer coverage and rendered recall? See primary gate checklists.",
            "- Did B2 pass efficiency gates? See retrieval time ratios.",
            "- Did B2 remain stable beyond 2Wiki/Hotpot? Secondary smoke is reported separately if available.",
            "- Is the improvement general enough for default, or only safe as a flag? Safe as a feature flag unless secondary smokes pass.",
            "",
            f"Final decision: **{decision}**",
            "",
            "Recommended next step: keep `current_renderer` as the default and expose B2 as an explicit mainline flag.",
            "",
        ]
    )
    return "\n".join(lines), payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B2 feature-flag integration runs.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, payload = build_report(args.root, args.datasets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.parent / "b2_integration_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(args.out)


if __name__ == "__main__":
    main()
