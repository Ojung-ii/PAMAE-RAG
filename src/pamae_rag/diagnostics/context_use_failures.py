from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from pamae_rag.data.io import read_jsonl
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.qa.generator import PROMPT_HASH, PROMPT_TEXT_EXACT_MATCH
from pamae_rag.qa.metrics import gold_answers, normalize_answer, qa_f1_score


EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"

FAILURE_CATEGORIES = (
    "A_ANSWER_NOT_IN_CONTEXT",
    "B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT",
    "C_ANSWER_IN_CONTEXT_INSUFFICIENT_OUTPUT",
    "D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY",
    "E_BRIDGE_PRESENT_BUT_ANSWER_LINK_WEAK",
    "F_MULTIPLE_PLAUSIBLE_ANSWERS",
    "G_CONTEXT_TOO_LONG_OR_ANSWER_LATE",
    "H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY",
    "I_EVALUATOR_NORMALIZATION_SUSPECT",
    "J_ORACLE_CONTEXT_SUCCEEDS_BUT_B2_FORMAT_FAILS",
    "K_NO_CLEAR_FAILURE_MODE",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAPITALIZED_SPAN_RE = re.compile(r"\b[A-Z][A-Za-z0-9'\-]*(?:\s+[A-Z][A-Za-z0-9'\-]*){0,4}\b")


@dataclass(frozen=True)
class ContextUseAnalysisResult:
    rows: list[dict[str, Any]]
    aggregate: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {"rows": self.rows, "aggregate": self.aggregate}


def _read_jsonl_rows(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["query_id"])] = row
    return rows


def _f(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _b(value: Any) -> bool:
    return bool(value) if value is not None else False


def _node_title(node: EvidenceNode | None) -> str:
    if node is None:
        return ""
    title = node.metadata.get("title") or node.metadata.get("source_title") or ""
    return str(title)


def _source_key(node: EvidenceNode | None) -> str:
    if node is None:
        return ""
    title = _node_title(node)
    if title:
        return f"title:{normalize_answer(title)}"
    for key in ("source_id", "document_id", "corpus_index"):
        value = node.metadata.get(key)
        if value is not None:
            return f"{key}:{value}"
    return str(node.node_id)


def _context_nodes(example: QueryExample, context_node_ids: Sequence[str]) -> list[EvidenceNode]:
    by_id = {node.node_id: node for node in example.nodes}
    return [by_id[node_id] for node_id in context_node_ids if node_id in by_id]


def _context_text(nodes: Sequence[EvidenceNode]) -> str:
    return "\n\n".join(node.text for node in nodes)


def _token_count(text: str) -> int:
    return len(str(text).split())


def _normalized_tokens(text: str) -> list[str]:
    normalized = normalize_answer(text)
    return normalized.split() if normalized else []


def _contains_answer(text: str, answers: Sequence[str]) -> bool:
    text_norm = normalize_answer(text)
    if not text_norm:
        return False
    padded = f" {text_norm} "
    for answer in answers:
        answer_norm = normalize_answer(answer)
        if answer_norm and f" {answer_norm} " in padded:
            return True
    return False


def _find_answer_offsets(context: str, answers: Sequence[str]) -> tuple[int | None, int | None, str | None]:
    context_tokens = _normalized_tokens(context)
    for answer in answers:
        answer_tokens = _normalized_tokens(answer)
        if not answer_tokens:
            continue
        width = len(answer_tokens)
        for pos in range(0, max(0, len(context_tokens) - width + 1)):
            if context_tokens[pos : pos + width] == answer_tokens:
                return pos, pos + width, answer
    return None, None, None


def _sentences_with_offsets(nodes: Sequence[EvidenceNode]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sentence_index = 0
    token_offset = 0
    for chunk_rank, node in enumerate(nodes):
        for sentence in _SENTENCE_SPLIT_RE.split(str(node.text)):
            text = " ".join(sentence.split())
            if not text:
                continue
            rows.append(
                {
                    "sentence_index": sentence_index,
                    "chunk_rank": chunk_rank,
                    "chunk_id": node.node_id,
                    "text": text,
                    "token_start": token_offset,
                    "token_end": token_offset + _token_count(text),
                }
            )
            sentence_index += 1
            token_offset += _token_count(text)
    return rows


def _answer_sentence(nodes: Sequence[EvidenceNode], answers: Sequence[str]) -> dict[str, Any] | None:
    for row in _sentences_with_offsets(nodes):
        if _contains_answer(str(row["text"]), answers):
            return row
    return None


def _answer_chunk(nodes: Sequence[EvidenceNode], answers: Sequence[str]) -> tuple[EvidenceNode | None, int | None]:
    for rank, node in enumerate(nodes):
        if _contains_answer(node.text, answers):
            return node, rank
    return None, None


def _query_overlap(question: str, text: str) -> float:
    q_tokens = set(_TOKEN_RE.findall(normalize_answer(question)))
    t_tokens = set(_TOKEN_RE.findall(normalize_answer(text)))
    if not q_tokens:
        return 0.0
    return float(len(q_tokens & t_tokens) / len(q_tokens))


def _sentence_contains_query_entity(question: str, sentence: str) -> bool:
    return _query_overlap(question, sentence) >= 0.15


def _num_answer_occurrences(context: str, answers: Sequence[str]) -> int:
    context_tokens = _normalized_tokens(context)
    count = 0
    for answer in answers:
        answer_tokens = _normalized_tokens(answer)
        if not answer_tokens:
            continue
        width = len(answer_tokens)
        for pos in range(0, max(0, len(context_tokens) - width + 1)):
            if context_tokens[pos : pos + width] == answer_tokens:
                count += 1
    return count


def _distinct_candidate_answers(context: str, answers: Sequence[str]) -> int:
    gold_norm = {normalize_answer(answer) for answer in answers if normalize_answer(answer)}
    values: set[str] = set()
    for match in _CAPITALIZED_SPAN_RE.finditer(context):
        normalized = normalize_answer(match.group(0))
        if normalized and normalized not in gold_norm and len(normalized.split()) <= 5:
            values.add(normalized)
    return len(values)


def _stage_extra(retrieval_row: Mapping[str, Any], stage: str) -> dict[str, Any]:
    diagnostics = retrieval_row.get("diagnostics")
    if isinstance(diagnostics, dict):
        stages = diagnostics.get("stage_diagnostics")
        if isinstance(stages, dict) and isinstance(stages.get(stage), dict):
            return dict(stages[stage])
    return {}


def _context_rendering_extra(retrieval_row: Mapping[str, Any]) -> dict[str, Any]:
    return _stage_extra(retrieval_row, "context_rendering")


def _prompt_ok(qa_row: Mapping[str, Any]) -> bool:
    diagnostics = qa_row.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return False
    return (
        diagnostics.get("qa_prompt_name") == "common_qa"
        and diagnostics.get("qa_prompt_hash") == EXPECTED_COMMON_QA_HASH
        and bool(diagnostics.get("qa_prompt_text_exact_match"))
    )


def _title_contains_query_entity(question: str, nodes: Sequence[EvidenceNode]) -> bool:
    titles = " ".join(_node_title(node) for node in nodes)
    return _query_overlap(question, titles) >= 0.15


def _title_contains_answer(answers: Sequence[str], nodes: Sequence[EvidenceNode]) -> bool:
    titles = " ".join(_node_title(node) for node in nodes)
    return _contains_answer(titles, answers)


def _support_or_bridge_rendered(retrieval_row: Mapping[str, Any]) -> bool:
    rendering = _context_rendering_extra(retrieval_row)
    value = rendering.get("support_fact_surviving_count")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) > 0.0
    value = rendering.get("gold_support_surviving_count")
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0


def classify_context_use_failure(row: Mapping[str, Any]) -> str:
    if not _b(row.get("answer_in_context")):
        return "A_ANSWER_NOT_IN_CONTEXT"
    if _f(row.get("qa_f1")) > 0.0 or _f(row.get("qa_em")) > 0.0:
        return "K_NO_CLEAR_FAILURE_MODE"
    prediction_norm = normalize_answer(str(row.get("prediction", "")))
    if prediction_norm == "insufficient information":
        return "C_ANSWER_IN_CONTEXT_INSUFFICIENT_OUTPUT"
    if _b(row.get("title_grouped_success_prior")):
        return "H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY"
    if _b(row.get("answer_late_in_context")):
        return "G_CONTEXT_TOO_LONG_OR_ANSWER_LATE"
    if _b(row.get("has_multiple_plausible_answers")):
        return "F_MULTIPLE_PLAUSIBLE_ANSWERS"
    if _b(row.get("evaluator_normalization_suspect")):
        return "I_EVALUATOR_NORMALIZATION_SUSPECT"
    if _b(row.get("answer_containing_oracle_succeeded")):
        return "J_ORACLE_CONTEXT_SUCCEEDS_BUT_B2_FORMAT_FAILS"
    if _b(row.get("support_or_bridge_rendered")) and not _b(row.get("answer_sentence_contains_query_entity")):
        return "E_BRIDGE_PRESENT_BUT_ANSWER_LINK_WEAK"
    if not _b(row.get("answer_sentence_contains_query_entity")):
        return "D_ANSWER_SENTENCE_ISOLATED_FROM_QUERY_ENTITY"
    if prediction_norm and _b(row.get("prediction_span_in_context")):
        return "B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT"
    return "K_NO_CLEAR_FAILURE_MODE"


def context_use_row(
    *,
    example: QueryExample,
    b2_retrieval_row: Mapping[str, Any],
    b2_qa_row: Mapping[str, Any],
    answer_oracle_row: Mapping[str, Any] | None = None,
    copy_oracle_row: Mapping[str, Any] | None = None,
    rendered_answer_oracle_row: Mapping[str, Any] | None = None,
    title_grouped_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    answers = gold_answers(example)
    answer = answers[0] if answers else ""
    context_ids = [str(node_id) for node_id in b2_qa_row.get("context_node_ids", []) if isinstance(node_id, str)]
    if not context_ids:
        context_ids = [str(node_id) for node_id in b2_retrieval_row.get("context_node_ids", [])]
    nodes = _context_nodes(example, context_ids)
    context = _context_text(nodes)
    answer_chunk, answer_chunk_rank = _answer_chunk(nodes, answers)
    sentence = _answer_sentence(nodes, answers)
    offset_start, offset_end, _matched_answer = _find_answer_offsets(context, answers)
    prediction = str(b2_qa_row.get("prediction", ""))
    qa_f1 = _f(b2_qa_row.get("f1"))
    qa_em = _f(b2_qa_row.get("exact_match"))
    answer_in_context = _contains_answer(context, answers)
    answer_sentence_text = str(sentence["text"]) if sentence is not None else ""
    context_tokens = max(1, _token_count(context))
    answer_late = bool(
        answer_chunk_rank is not None
        and (
            answer_chunk_rank >= max(6, int(len(nodes) * 0.75))
            or (offset_start is not None and offset_start / context_tokens >= 0.75)
        )
    )
    answer_oracle_f1 = _f(answer_oracle_row.get("f1")) if answer_oracle_row else 0.0
    copy_oracle_f1 = _f(copy_oracle_row.get("f1")) if copy_oracle_row else 0.0
    rendered_answer_oracle_f1 = _f(rendered_answer_oracle_row.get("f1")) if rendered_answer_oracle_row else 0.0
    title_f1 = _f(title_grouped_row.get("f1")) if title_grouped_row else 0.0
    title_success = bool(qa_f1 <= 0.0 and title_f1 > 0.0)
    num_answer_occurrences = _num_answer_occurrences(context, answers)
    num_candidate_answers = _distinct_candidate_answers(context, answers)
    prediction_span_in_context = bool(prediction and normalize_answer(prediction) and normalize_answer(prediction) in normalize_answer(context))
    selected_answer_coverage = _f(b2_qa_row.get("selected_answer_coverage"))
    evaluator_suspect = bool(qa_f1 < 1.0 and selected_answer_coverage > 0.0)
    rendering = _context_rendering_extra(b2_retrieval_row)
    query_anchor_ids = set(str(value) for value in b2_retrieval_row.get("diagnostics", {}).get("diagnostic_query_anchor_node_ids", []) if isinstance(value, str))
    medoid_ids = set(str(value) for value in b2_retrieval_row.get("anchor_node_ids", []) if isinstance(value, str))
    answer_source = _source_key(answer_chunk)
    medoid_sources = {_source_key(node) for node in nodes if node.node_id in medoid_ids}
    query_anchor_sources = {_source_key(node) for node in nodes if node.node_id in query_anchor_ids}
    row: dict[str, Any] = {
        "query_id": example.query_id,
        "dataset": str(example.metadata.get("dataset", "") or str(example.query_id).split(":")[0]),
        "question": example.query,
        "answer": answer,
        "prediction": prediction,
        "qa_em": qa_em,
        "qa_f1": qa_f1,
        "answer_in_context": answer_in_context,
        "answer_in_rendered_chunk": answer_chunk is not None,
        "answer_in_rendered_sentence": sentence is not None,
        "answer_chunk_id": answer_chunk.node_id if answer_chunk is not None else None,
        "answer_sentence_text": answer_sentence_text,
        "answer_sentence_index_in_context": sentence.get("sentence_index") if sentence is not None else None,
        "answer_chunk_rank": answer_chunk_rank,
        "answer_token_offset_start": offset_start,
        "answer_token_offset_end": offset_end,
        "answer_near_question_entity": _sentence_contains_query_entity(example.query, answer_sentence_text),
        "answer_near_query_anchor": bool(answer_source and answer_source in query_anchor_sources),
        "answer_sentence_contains_query_entity": _sentence_contains_query_entity(example.query, answer_sentence_text),
        "answer_sentence_contains_bridge_entity": bool(_support_or_bridge_rendered(b2_retrieval_row) and sentence is not None),
        "num_answer_occurrences_in_context": num_answer_occurrences,
        "num_distinct_candidate_answers_in_context": num_candidate_answers,
        "has_multiple_plausible_answers": bool(num_answer_occurrences > 1 or num_candidate_answers >= 8),
        "support_tree_distance_to_answer_chunk": 0 if answer_chunk is not None and answer_chunk.node_id in context_ids else None,
        "same_document_as_medoid": bool(answer_source and answer_source in medoid_sources),
        "same_document_as_query_anchor_chunk": bool(answer_source and answer_source in query_anchor_sources),
        "title_grouped_success_prior": title_success,
        "title_contains_answer": _title_contains_answer(answers, nodes),
        "title_contains_query_entity": _title_contains_query_entity(example.query, nodes),
        "answer_late_in_context": answer_late,
        "prediction_span_in_context": prediction_span_in_context,
        "evaluator_normalization_suspect": evaluator_suspect,
        "support_or_bridge_rendered": _support_or_bridge_rendered(b2_retrieval_row),
        "answer_containing_oracle_f1": answer_oracle_f1,
        "answer_copy_oracle_f1": copy_oracle_f1,
        "b2_rendered_answer_oracle_f1": rendered_answer_oracle_f1,
        "answer_containing_oracle_succeeded": answer_oracle_f1 > qa_f1,
        "answer_copy_oracle_succeeded": copy_oracle_f1 > qa_f1,
        "b2_rendered_answer_oracle_succeeded": rendered_answer_oracle_f1 > qa_f1,
        "qa_prompt_hash": b2_qa_row.get("diagnostics", {}).get("qa_prompt_hash") if isinstance(b2_qa_row.get("diagnostics"), dict) else None,
        "qa_prompt_text_exact_match": bool(
            b2_qa_row.get("diagnostics", {}).get("qa_prompt_text_exact_match")
            if isinstance(b2_qa_row.get("diagnostics"), dict)
            else False
        ),
        "prompt_hash_match": _prompt_ok(b2_qa_row),
        "b2_context_node_ids": context_ids,
        "b2_selected_chunk_order_preserved": context_ids == [str(node_id) for node_id in b2_retrieval_row.get("context_node_ids", [])],
        "context_tokens": _f(b2_qa_row.get("context_tokens")),
        "rendered_recall": _f(b2_qa_row.get("context_recall")),
        "context_f1": _f(b2_qa_row.get("context_f1")),
        "oracle_renderer": False,
        "oracle_leakage_count": int(rendering.get("oracle_leakage_count", 0) or 0),
        "score_mixing_detected": bool(rendering.get("score_mixing_detected", False)),
    }
    row["failure_category"] = classify_context_use_failure(row)
    return row


def analyze_context_use_failures(
    *,
    input_path: str | Path,
    b2_retrieval_path: str | Path,
    b2_qa_path: str | Path,
    answer_oracle_qa_path: str | Path | None = None,
    answer_copy_oracle_qa_path: str | Path | None = None,
    b2_rendered_answer_oracle_qa_path: str | Path | None = None,
    title_grouped_qa_path: str | Path | None = None,
    limit: int | None = None,
) -> ContextUseAnalysisResult:
    examples = read_jsonl(input_path, limit=limit)
    b2_retrieval_rows = _read_jsonl_rows(b2_retrieval_path)
    b2_qa_rows = _read_jsonl_rows(b2_qa_path)
    answer_oracle_rows = _read_jsonl_rows(answer_oracle_qa_path)
    copy_oracle_rows = _read_jsonl_rows(answer_copy_oracle_qa_path)
    rendered_answer_oracle_rows = _read_jsonl_rows(b2_rendered_answer_oracle_qa_path)
    title_grouped_rows = _read_jsonl_rows(title_grouped_qa_path)

    rows = [
        context_use_row(
            example=example,
            b2_retrieval_row=b2_retrieval_rows.get(example.query_id, {}),
            b2_qa_row=b2_qa_rows.get(example.query_id, {"query_id": example.query_id}),
            answer_oracle_row=answer_oracle_rows.get(example.query_id),
            copy_oracle_row=copy_oracle_rows.get(example.query_id),
            rendered_answer_oracle_row=rendered_answer_oracle_rows.get(example.query_id),
            title_grouped_row=title_grouped_rows.get(example.query_id),
        )
        for example in examples
    ]
    return ContextUseAnalysisResult(rows=rows, aggregate=summarize_context_use_failures(rows))


def _mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return float(sum(values) / len(values)) if values else 0.0


def _rate(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return _mean(1.0 if _b(row.get(key)) else 0.0 for row in rows)


def _category_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("failure_category")) for row in rows)
    return {category: int(counts.get(category, 0)) for category in FAILURE_CATEGORIES}


def summarize_context_use_failures(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failed_answer_rows = [
        row
        for row in rows
        if _b(row.get("answer_in_context")) and _f(row.get("qa_f1")) <= 0.0
    ]
    ranks = [_f(row.get("answer_chunk_rank")) for row in failed_answer_rows if row.get("answer_chunk_rank") is not None]
    offsets = [
        _f(row.get("answer_token_offset_start"))
        for row in failed_answer_rows
        if row.get("answer_token_offset_start") is not None
    ]
    return {
        "num_queries": len(rows),
        "b2_f1": _mean(_f(row.get("qa_f1")) for row in rows),
        "b2_answer_in_context_rate": _rate(rows, "answer_in_context"),
        "b2_rendered_recall": _mean(_f(row.get("rendered_recall")) for row in rows),
        "answer_in_context_but_f1_zero_rate": _mean(
            1.0 if _b(row.get("answer_in_context")) and _f(row.get("qa_f1")) <= 0.0 else 0.0
            for row in rows
        ),
        "answer_in_context_but_insufficient_rate": _mean(
            1.0
            if _b(row.get("answer_in_context"))
            and normalize_answer(str(row.get("prediction", ""))) == "insufficient information"
            else 0.0
            for row in rows
        ),
        "answer_in_context_wrong_entity_rate": _mean(
            1.0 if str(row.get("failure_category")) == "B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT" else 0.0
            for row in rows
        ),
        "multiple_plausible_answers_rate": _rate(rows, "has_multiple_plausible_answers"),
        "answer_late_in_context_rate": _rate(rows, "answer_late_in_context"),
        "mean_answer_chunk_rank_when_failed": _mean(ranks),
        "median_answer_chunk_rank_when_failed": float(median(ranks)) if ranks else 0.0,
        "mean_answer_token_offset_when_failed": _mean(offsets),
        "title_needed_prior_success_rate": _rate(rows, "title_grouped_success_prior"),
        "answer_containing_oracle_success_rate": _rate(rows, "answer_containing_oracle_succeeded"),
        "answer_copy_oracle_success_rate": _rate(rows, "answer_copy_oracle_succeeded"),
        "prompt_hash_match_rate": _rate(rows, "prompt_hash_match"),
        "oracle_leakage_count": int(sum(int(row.get("oracle_leakage_count", 0) or 0) for row in rows)),
        "score_mixing_detected": any(bool(row.get("score_mixing_detected")) for row in rows),
        "failure_taxonomy_distribution": _category_counts(rows),
    }


def choose_context_use_decision(aggregate_by_dataset: Mapping[str, Mapping[str, Any]]) -> str:
    """Choose a report-level diagnostic label from already-computed aggregates."""
    if not aggregate_by_dataset:
        return "NO_CLEAR_CONCLUSION"
    if any(float(row.get("prompt_hash_match_rate", 0.0) or 0.0) < 1.0 for row in aggregate_by_dataset.values()):
        return "STOP"
    if any(int(row.get("oracle_leakage_count", 0) or 0) for row in aggregate_by_dataset.values()):
        return "STOP"
    if any(bool(row.get("score_mixing_detected", False)) for row in aggregate_by_dataset.values()):
        return "STOP"

    distributions = {
        dataset: dict(row.get("failure_taxonomy_distribution", {}))
        for dataset, row in aggregate_by_dataset.items()
    }
    primary = {
        dataset: max(distribution.items(), key=lambda item: int(item[1]))[0] if distribution else "K_NO_CLEAR_FAILURE_MODE"
        for dataset, distribution in distributions.items()
    }
    if any(category == "A_ANSWER_NOT_IN_CONTEXT" for category in primary.values()):
        return "RETRIEVAL_STILL_PRIMARY"
    if any(category == "I_EVALUATOR_NORMALIZATION_SUSPECT" for category in primary.values()):
        return "EVALUATOR_NORMALIZATION_GAP"
    if all(category == "H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY" for category in primary.values()):
        return "TITLE_SUBJECT_RECOVERY_REQUIRED"
    answer_present_fail_rates = [
        float(row.get("answer_in_context_but_f1_zero_rate", 0.0) or 0.0)
        for row in aggregate_by_dataset.values()
    ]
    if answer_present_fail_rates and min(answer_present_fail_rates) >= 0.10:
        return "GENERATOR_CONTEXT_USE_GAP"
    if all(category != "K_NO_CLEAR_FAILURE_MODE" for category in primary.values()):
        return "CONTEXT_USE_FAILURE_DIAGNOSED"
    return "NO_CLEAR_CONCLUSION"


def top_failure_categories(aggregate: Mapping[str, Any], *, limit: int = 3) -> list[tuple[str, int]]:
    distribution = aggregate.get("failure_taxonomy_distribution", {})
    if not isinstance(distribution, Mapping):
        return []
    return sorted(
        ((str(category), int(count)) for category, count in distribution.items()),
        key=lambda item: (-item[1], item[0]),
    )[:limit]


def compact_failure_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_per_category: int = 10,
    excerpt_chars: int = 600,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        category = str(row.get("failure_category"))
        if len(grouped[category]) >= max_per_category:
            continue
        sentence = str(row.get("answer_sentence_text") or "")
        excerpt = sentence[:excerpt_chars]
        grouped[category].append(
            {
                "query_id": row.get("query_id"),
                "question": row.get("question"),
                "gold_answer": row.get("answer"),
                "prediction": row.get("prediction"),
                "failure_category": category,
                "b2_context_excerpt_around_answer": excerpt,
                "answer_sentence": sentence,
                "answer_chunk_rank": row.get("answer_chunk_rank"),
                "answer_containing_oracle_succeeded": row.get("answer_containing_oracle_succeeded"),
                "title_grouped_success_prior": row.get("title_grouped_success_prior"),
            }
        )
    return dict(grouped)


def export_compact_examples(path: str | Path, rows: Sequence[Mapping[str, Any]], *, max_per_category: int = 10) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    examples = compact_failure_examples(rows, max_per_category=max_per_category)
    lines: list[str] = ["# B2 Context-Use Failure Examples", ""]
    for category in FAILURE_CATEGORIES:
        values = examples.get(category, [])
        if not values:
            continue
        lines.extend([f"## {category}", ""])
        for item in values:
            lines.extend(
                [
                    f"- query_id: `{item['query_id']}`",
                    f"  question: {item['question']}",
                    f"  gold answer: {item['gold_answer']}",
                    f"  prediction: {item['prediction']}",
                    f"  answer chunk rank: {item['answer_chunk_rank']}",
                    f"  answer oracle succeeded: {item['answer_containing_oracle_succeeded']}",
                    f"  title prior succeeded: {item['title_grouped_success_prior']}",
                    f"  answer sentence: {item['answer_sentence']}",
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")


__all__ = [
    "EXPECTED_COMMON_QA_HASH",
    "FAILURE_CATEGORIES",
    "ContextUseAnalysisResult",
    "analyze_context_use_failures",
    "classify_context_use_failure",
    "compact_failure_examples",
    "context_use_row",
    "choose_context_use_decision",
    "export_compact_examples",
    "summarize_context_use_failures",
    "top_failure_categories",
]
