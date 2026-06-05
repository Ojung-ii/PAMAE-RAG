from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pamae_rag.qa.metrics import normalize_answer


EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"

AXIS_A_LABELS = (
    "A0_ANSWER_NOT_IN_CORPUS_MAPPING",
    "A1_ANSWER_NOT_IN_INITIAL_CANDIDATE",
    "A2_ANSWER_NOT_IN_ACTIVE_OR_PROJECTED",
    "A3_ANSWER_NOT_IN_B2_CANDIDATE_POOL",
    "A4_ANSWER_IN_POOL_NOT_RENDERED",
    "A5_ANSWER_RENDERED",
)
AXIS_B_LABELS = (
    "B0_NOT_IN_PHASE1_MEDOID_REGION",
    "B1_LOST_AFTER_PHASE1",
    "B2_LOST_AFTER_PHASE2_REFINEMENT",
    "B3_NOT_ON_SUPPORT_TREE",
    "B4_RECOVERED_BY_SHELL1",
    "B5_STABLY_CARRIED_TO_B2",
)
AXIS_C_LABELS = (
    "C0_IN_POOL_NOT_RENDERED",
    "C1_RENDERED_BUT_LATE",
    "C2_RENDERED_BUT_LOW_RANK",
    "C3_BUDGET_CUTOFF",
    "C4_RENDERED_EARLY_ENOUGH",
)
AXIS_D_LABELS = (
    "D0_ANSWER_NOT_IN_CONTEXT",
    "D1_ANSWER_IN_CONTEXT_CORRECT",
    "D2_ANSWER_IN_CONTEXT_WRONG_ENTITY",
    "D3_ANSWER_IN_CONTEXT_INSUFFICIENT",
    "D4_MULTIPLE_PLAUSIBLE_ANSWERS",
    "D5_BRIDGE_AND_ANSWER_DISCONNECTED",
    "D6_EVALUATOR_NORMALIZATION_SUSPECT",
)
AXIS_E_LABELS = (
    "E0_TITLE_NOT_RELEVANT",
    "E1_TITLE_CONTAINS_ANSWER",
    "E2_TITLE_CONTAINS_QUERY_ENTITY",
    "E3_TITLE_GROUPED_FIXES_B2_FAILURE",
    "E4_GRAPH_GROUNDING_FAILED_TO_REPLACE_TITLE",
    "E5_TITLE_EFFECT_BENCHMARK_SPECIFIC",
)
AXIS_F_LABELS = (
    "F0_ANSWER_CONTAINING_ORACLE_FAILS",
    "F1_ANSWER_CONTAINING_ORACLE_SUCCEEDS",
    "F2_ANSWER_COPY_ORACLE_FAILS",
    "F3_ANSWER_COPY_ORACLE_SUCCEEDS",
)

PRIMARY_LABELS = (
    "PRIMARY_CANDIDATE_COVERAGE",
    "PRIMARY_PHASE_PRESERVATION",
    "PRIMARY_RENDERING_ORDER",
    "PRIMARY_CONTEXT_USE",
    "PRIMARY_TITLE_SUBJECT_DEPENDENCY",
    "PRIMARY_GENERATOR_OR_EVALUATOR",
    "PRIMARY_NO_CLEAR_FAILURE",
)

ORACLE_VARIANTS = frozenset(
    {
        "answer_containing_oracle",
        "answer_copy_oracle",
        "b2_candidate_pool_answer_oracle",
        "b2_rendered_answer_oracle",
        "gold_support_oracle",
    }
)

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_CAPITALIZED_SPAN_RE = re.compile(r"\b[A-Z][A-Za-z0-9'.-]*(?:\s+[A-Z][A-Za-z0-9'.-]*){0,3}")
_QUESTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "why",
    "with",
}


@dataclass(frozen=True)
class UnifiedFailurePaths:
    dataset: str
    examples: Path
    current_qa: Path
    b2_qa: Path
    b2_diagnostic_qa: Path | None = None
    b2_diagnostic_trace: Path | None = None
    answer_containing_oracle_qa: Path | None = None
    answer_copy_oracle_qa: Path | None = None
    b2_candidate_pool_answer_oracle_qa: Path | None = None
    b2_rendered_answer_oracle_qa: Path | None = None
    title_grouped_qa: Path | None = None
    graph_grounding_attribution: Path | None = None


def read_jsonl_index(path: str | Path | None, *, key: str = "query_id", limit: int | None = None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = str(row.get(key) or "")
            if query_id:
                out[query_id] = row
    return out


def read_manifest(path: str | Path) -> UnifiedFailurePaths:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(raw.get("base_dir") or ".")

    def resolve(value: str | None) -> Path | None:
        if not value:
            return None
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (base / candidate)

    required = {
        "dataset": str(raw["dataset"]),
        "examples": resolve(raw["examples"]),
        "current_qa": resolve(raw["current_qa"]),
        "b2_qa": resolve(raw["b2_qa"]),
    }
    return UnifiedFailurePaths(
        dataset=required["dataset"],
        examples=required["examples"],  # type: ignore[arg-type]
        current_qa=required["current_qa"],  # type: ignore[arg-type]
        b2_qa=required["b2_qa"],  # type: ignore[arg-type]
        b2_diagnostic_qa=resolve(raw.get("b2_diagnostic_qa")),
        b2_diagnostic_trace=resolve(raw.get("b2_diagnostic_trace")),
        answer_containing_oracle_qa=resolve(raw.get("answer_containing_oracle_qa")),
        answer_copy_oracle_qa=resolve(raw.get("answer_copy_oracle_qa")),
        b2_candidate_pool_answer_oracle_qa=resolve(raw.get("b2_candidate_pool_answer_oracle_qa")),
        b2_rendered_answer_oracle_qa=resolve(raw.get("b2_rendered_answer_oracle_qa")),
        title_grouped_qa=resolve(raw.get("title_grouped_qa")),
        graph_grounding_attribution=resolve(raw.get("graph_grounding_attribution")),
    )


def validate_prompt_hash(rows: Iterable[Mapping[str, Any]], *, expected_hash: str = EXPECTED_COMMON_QA_HASH) -> bool:
    checked = 0
    for row in rows:
        diagnostics = row.get("diagnostics")
        if not isinstance(diagnostics, Mapping):
            return False
        checked += 1
        if diagnostics.get("qa_prompt_name") != "common_qa":
            return False
        if diagnostics.get("qa_prompt_hash") != expected_hash:
            return False
        if diagnostics.get("qa_prompt_text_exact_match") is not True:
            return False
    return checked > 0


def is_oracle_variant(variant: str) -> bool:
    return variant in ORACLE_VARIANTS or variant.endswith("_oracle")


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _as_str_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if item is not None]


def _answers(example: Mapping[str, Any], qa_row: Mapping[str, Any] | None = None) -> list[str]:
    values: list[str] = []
    if qa_row:
        values.extend(str(item) for item in _as_list(qa_row.get("gold_answers")) if item is not None)
    if example.get("answer") is not None:
        values.append(str(example.get("answer")))
    metadata = example.get("metadata")
    if isinstance(metadata, Mapping):
        values.extend(str(item) for item in _as_list(metadata.get("possible_answers")) if item is not None)
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        normalized = normalize_answer(value)
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(value)
    return out


def _contains_any_answer(text: str, answers: Iterable[str]) -> bool:
    text_norm = normalize_answer(text)
    if not text_norm:
        return False
    padded = f" {text_norm} "
    for answer in answers:
        answer_norm = normalize_answer(answer)
        if answer_norm and f" {answer_norm} " in padded:
            return True
    return False


def _nodes_by_id(example: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    nodes: dict[str, Mapping[str, Any]] = {}
    for node in _as_list(example.get("nodes")):
        if isinstance(node, Mapping):
            node_id = str(node.get("node_id") or "")
            if node_id:
                nodes[node_id] = node
    return nodes


def _node_text(node: Mapping[str, Any] | None) -> str:
    if not node:
        return ""
    return str(node.get("text") or "")


def _node_title(node: Mapping[str, Any] | None) -> str:
    metadata = node.get("metadata") if node else None
    if isinstance(metadata, Mapping):
        return str(metadata.get("title") or metadata.get("source_title") or "")
    return ""


def _context_text(example: Mapping[str, Any], context_node_ids: Iterable[str]) -> str:
    nodes = _nodes_by_id(example)
    return "\n\n".join(_node_text(nodes.get(node_id)) for node_id in context_node_ids if _node_text(nodes.get(node_id)))


def _answer_chunk_ids(example: Mapping[str, Any], answers: Iterable[str]) -> list[str]:
    out: list[str] = []
    for node_id, node in _nodes_by_id(example).items():
        if _contains_any_answer(_node_text(node), answers):
            out.append(node_id)
    return out


def _find_subsequence_offset(tokens: list[str], target: list[str]) -> int | None:
    if not tokens or not target or len(target) > len(tokens):
        return None
    for idx in range(0, len(tokens) - len(target) + 1):
        if tokens[idx : idx + len(target)] == target:
            return idx
    return None


def _answer_token_offset(text: str, answers: Iterable[str]) -> int | None:
    context_tokens = normalize_answer(text).split()
    for answer in answers:
        answer_tokens = normalize_answer(answer).split()
        offset = _find_subsequence_offset(context_tokens, answer_tokens)
        if offset is not None:
            return offset
    return None


def _answer_sentence(text: str, answers: Iterable[str]) -> tuple[str, int | None]:
    for index, match in enumerate(_SENTENCE_RE.finditer(text)):
        sentence = " ".join(match.group(0).split())
        if sentence and _contains_any_answer(sentence, answers):
            return sentence, index
    return "", None


def _question_terms(question: str) -> set[str]:
    terms = set()
    for token in normalize_answer(question).split():
        if len(token) > 2 and token not in _QUESTION_STOPWORDS:
            terms.add(token)
    return terms


def _token_overlap(a: str, b: str) -> float:
    a_terms = set(normalize_answer(a).split())
    b_terms = set(normalize_answer(b).split())
    if not a_terms or not b_terms:
        return 0.0
    return len(a_terms & b_terms) / max(1, len(a_terms | b_terms))


def _query_entity_like_title_hit(title: str, question: str) -> bool:
    title_terms = set(normalize_answer(title).split())
    return bool(title_terms & _question_terms(question))


def _nested_first(mapping: Mapping[str, Any], key: str) -> Any:
    if key in mapping:
        return mapping[key]
    for value in mapping.values():
        if isinstance(value, Mapping):
            found = _nested_first(value, key)
            if found is not None:
                return found
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, Mapping):
                    found = _nested_first(item, key)
                    if found is not None:
                        return found
    return None


def _diagnostics_from_rows(b2_row: Mapping[str, Any], diagnostic_qa: Mapping[str, Any] | None, trace_row: Mapping[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for row in (trace_row, diagnostic_qa, b2_row):
        if not row:
            continue
        diagnostics = row.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            merged.update(diagnostics)
            stage = diagnostics.get("stage_diagnostics")
            if isinstance(stage, Mapping):
                rendering = stage.get("context_rendering")
                if isinstance(rendering, Mapping):
                    merged.update(rendering)
        stage_diag = row.get("stage_diagnostics")
        if isinstance(stage_diag, Mapping):
            rendering = stage_diag.get("context_rendering")
            if isinstance(rendering, Mapping):
                merged.update(rendering)
            for key, value in stage_diag.items():
                if isinstance(value, Mapping):
                    merged[f"stage::{key}"] = value
        for key in (
            "candidate_node_ids",
            "active_universe_node_ids",
            "anchor_node_ids",
            "anchor_ids",
            "context_node_ids",
            "support_tree_node_ids",
            "support_tree_chunk_ids",
            "shell1_chunk_ids",
            "semantic_carrier_order_node_ids",
            "budget_cutoff_node_ids",
        ):
            if key in row and key not in merged:
                merged[key] = row[key]
    return merged


def _stage_ids(diag: Mapping[str, Any], stage: str, key: str) -> list[str]:
    value = diag.get(f"stage::{stage}")
    if isinstance(value, Mapping):
        return _as_str_list(value.get(key))
    return []


def _oracle_f1(row: Mapping[str, Any] | None) -> float | None:
    if not row:
        return None
    value = row.get("f1")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _oracle_succeeds(row: Mapping[str, Any] | None) -> bool:
    f1 = _oracle_f1(row)
    return f1 is not None and f1 > 0.0


def _num_plausible_spans(context: str, answer: str) -> int:
    answer_len = max(1, len(normalize_answer(answer).split()))
    candidates: set[str] = set()
    for span in _CAPITALIZED_SPAN_RE.findall(context):
        normalized = normalize_answer(span)
        length = len(normalized.split())
        if normalized and 1 <= length <= max(3, answer_len + 2):
            candidates.add(normalized)
    return len(candidates)


def _stage_bool_from_answer_ids(candidate_ids: Iterable[str], answer_ids: set[str], fallback: bool | None = None) -> bool:
    ids = set(candidate_ids)
    if ids:
        return bool(ids & answer_ids)
    return bool(fallback) if fallback is not None else False


def classify_unified_failure_axis(
    *,
    dataset: str,
    example: Mapping[str, Any],
    current_row: Mapping[str, Any],
    b2_row: Mapping[str, Any],
    diagnostic_qa_row: Mapping[str, Any] | None = None,
    diagnostic_trace_row: Mapping[str, Any] | None = None,
    answer_containing_oracle_row: Mapping[str, Any] | None = None,
    answer_copy_oracle_row: Mapping[str, Any] | None = None,
    b2_candidate_pool_answer_oracle_row: Mapping[str, Any] | None = None,
    b2_rendered_answer_oracle_row: Mapping[str, Any] | None = None,
    title_grouped_row: Mapping[str, Any] | None = None,
    graph_grounding_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    query_id = str(example.get("query_id") or b2_row.get("query_id") or "")
    question = str(example.get("query") or "")
    answers = _answers(example, b2_row)
    answer = answers[0] if answers else ""
    nodes = _nodes_by_id(example)
    answer_ids = set(_answer_chunk_ids(example, answers))
    diag = _diagnostics_from_rows(b2_row, diagnostic_qa_row, diagnostic_trace_row)

    b2_context_ids = _as_str_list(b2_row.get("context_node_ids"))
    b2_context = _context_text(example, b2_context_ids)
    answer_in_context = _contains_any_answer(b2_context, answers)
    answer_sentence_text, answer_sentence_index = _answer_sentence(b2_context, answers)
    answer_offset = _answer_token_offset(b2_context, answers)
    rendered_answer_ids = [node_id for node_id in b2_context_ids if node_id in answer_ids]
    answer_chunk_rank = b2_context_ids.index(rendered_answer_ids[0]) + 1 if rendered_answer_ids else None

    support_tree_ids = set(_as_str_list(diag.get("support_tree_chunk_ids") or diag.get("support_tree_node_ids")))
    shell1_ids = set(_as_str_list(diag.get("shell1_chunk_ids")))
    semantic_order_ids = _as_str_list(diag.get("semantic_carrier_order_node_ids"))
    budget_cutoff_ids = set(_as_str_list(diag.get("budget_cutoff_node_ids")))
    b2_pool_ids = support_tree_ids | shell1_ids

    initial_ids = _as_str_list(diag.get("candidate_node_ids"))
    if not initial_ids:
        initial_ids = _stage_ids(diag, "query_anchor_construction", "gold_supporting_node_ids")
    active_ids = set(_as_str_list(diag.get("active_universe_node_ids")))
    active_ids.update(_as_str_list(diag.get("projected_node_ids")))
    active_ids.update(_stage_ids(diag, "content_graph_projection", "gold_supporting_node_ids"))
    phase1_ids = set(_as_str_list(diag.get("pre_refinement_anchor_ids")))
    phase1_ids.update(_as_str_list(diag.get("refined_anchor_medoid_path_node_ids")))
    phase2_ids = set(_as_str_list(diag.get("anchor_node_ids") or diag.get("anchor_ids")))
    selected_basin_ids = set(_as_str_list(_nested_first(diag, "selected_basin_answer_chunk_ids")))
    selected_basin_ids.update(_as_str_list(_nested_first(diag, "selected_basin_gold_chunk_ids")))

    direct_answer_projected = _nested_first(diag, "answer_chunk_in_projected")
    direct_answer_basin = _nested_first(diag, "answer_chunk_in_selected_basin")
    direct_answer_tree = _nested_first(diag, "answer_chunk_on_support_tree")
    direct_answer_rendered = _nested_first(diag, "answer_chunk_rendered")

    answer_chunk_found = bool(answer_ids)
    answer_initial = _stage_bool_from_answer_ids(initial_ids, answer_ids, fallback=answer_chunk_found)
    answer_active = _stage_bool_from_answer_ids(active_ids, answer_ids, fallback=bool(direct_answer_projected))
    answer_phase1 = _stage_bool_from_answer_ids(phase1_ids, answer_ids)
    answer_phase2 = _stage_bool_from_answer_ids(phase2_ids, answer_ids)
    answer_selected_basin = _stage_bool_from_answer_ids(selected_basin_ids, answer_ids, fallback=bool(direct_answer_basin))
    answer_support_tree = _stage_bool_from_answer_ids(support_tree_ids, answer_ids, fallback=bool(direct_answer_tree))
    answer_shell1 = _stage_bool_from_answer_ids(shell1_ids, answer_ids)
    answer_in_pool = bool((answer_ids & b2_pool_ids) or _oracle_succeeds(b2_candidate_pool_answer_oracle_row))
    answer_rendered = bool(answer_in_context or direct_answer_rendered or (answer_ids & set(b2_context_ids)))
    answer_cut_by_budget = bool((answer_ids & budget_cutoff_ids) or (answer_ids & set(semantic_order_ids) and not answer_rendered))

    prediction = str(b2_row.get("prediction") or "")
    prediction_norm = normalize_answer(prediction)
    prediction_in_context = bool(prediction_norm and f" {prediction_norm} " in f" {normalize_answer(b2_context)} ")
    b2_f1 = float(b2_row.get("f1") or 0.0)
    b2_em = float(b2_row.get("exact_match") or 0.0)
    answer_correct = b2_f1 > 0.0
    prediction_is_insufficient = prediction_norm == "insufficient information"
    prediction_wrong_entity = bool(answer_in_context and not answer_correct and prediction_in_context and not prediction_is_insufficient)
    num_plausible = _num_plausible_spans(b2_context, answer) if b2_context else 0

    question_terms = _question_terms(question)
    sentence_terms = set(normalize_answer(answer_sentence_text).split())
    answer_sentence_contains_query_entity = bool(question_terms & sentence_terms)
    answer_sentence_contains_bridge_entity = bool(answer_sentence_text and b2_row.get("context_recall", 0.0))

    titles = [_node_title(nodes.get(node_id)) for node_id in b2_context_ids]
    title_text = " ".join(title for title in titles if title)
    title_contains_answer = _contains_any_answer(title_text, answers)
    title_contains_query_entity = any(_query_entity_like_title_hit(title, question) for title in titles)
    title_grouped_success_prior = False
    if title_grouped_row:
        title_grouped_success_prior = float(title_grouped_row.get("f1") or 0.0) > b2_f1
    graph_grounding_replaced_title_prior = False
    if graph_grounding_row:
        grounding_f1 = float(graph_grounding_row.get("grounding_entity_source_f1") or graph_grounding_row.get("grounding_entity_header_f1") or 0.0)
        title_f1 = float(graph_grounding_row.get("title_grouped_f1") or 0.0)
        graph_grounding_replaced_title_prior = grounding_f1 >= title_f1 and grounding_f1 > b2_f1

    answer_containing_oracle_f1 = _oracle_f1(answer_containing_oracle_row)
    answer_copy_oracle_f1 = _oracle_f1(answer_copy_oracle_row)

    labels: list[str] = []
    if not answer_chunk_found:
        labels.append("A0_ANSWER_NOT_IN_CORPUS_MAPPING")
    elif not answer_initial:
        labels.append("A1_ANSWER_NOT_IN_INITIAL_CANDIDATE")
    elif not answer_active:
        labels.append("A2_ANSWER_NOT_IN_ACTIVE_OR_PROJECTED")
    elif not answer_in_pool:
        labels.append("A3_ANSWER_NOT_IN_B2_CANDIDATE_POOL")
    elif not answer_rendered:
        labels.append("A4_ANSWER_IN_POOL_NOT_RENDERED")
    else:
        labels.append("A5_ANSWER_RENDERED")

    if not answer_phase1:
        labels.append("B0_NOT_IN_PHASE1_MEDOID_REGION")
    elif answer_phase1 and not answer_phase2:
        labels.append("B1_LOST_AFTER_PHASE1")
    elif answer_phase2 and not answer_support_tree and not answer_shell1:
        labels.append("B2_LOST_AFTER_PHASE2_REFINEMENT")
    elif not answer_support_tree and not answer_shell1:
        labels.append("B3_NOT_ON_SUPPORT_TREE")
    elif answer_shell1 and not answer_support_tree:
        labels.append("B4_RECOVERED_BY_SHELL1")
    else:
        labels.append("B5_STABLY_CARRIED_TO_B2")

    total_context_tokens = max(1, len(normalize_answer(b2_context).split()))
    late_by_rank = answer_chunk_rank is not None and answer_chunk_rank > max(5, int(max(1, len(b2_context_ids)) * 0.75))
    late_by_offset = answer_offset is not None and answer_offset > int(total_context_tokens * 0.75)
    if answer_in_pool and not answer_rendered:
        labels.append("C0_IN_POOL_NOT_RENDERED")
    elif answer_cut_by_budget:
        labels.append("C3_BUDGET_CUTOFF")
    elif late_by_offset:
        labels.append("C1_RENDERED_BUT_LATE")
    elif late_by_rank:
        labels.append("C2_RENDERED_BUT_LOW_RANK")
    elif answer_rendered:
        labels.append("C4_RENDERED_EARLY_ENOUGH")

    if not answer_in_context:
        labels.append("D0_ANSWER_NOT_IN_CONTEXT")
    elif answer_correct:
        labels.append("D1_ANSWER_IN_CONTEXT_CORRECT")
    elif prediction_is_insufficient:
        labels.append("D3_ANSWER_IN_CONTEXT_INSUFFICIENT")
    elif prediction_wrong_entity:
        labels.append("D2_ANSWER_IN_CONTEXT_WRONG_ENTITY")
    elif num_plausible >= 4:
        labels.append("D4_MULTIPLE_PLAUSIBLE_ANSWERS")
    elif answer_sentence_text and not answer_sentence_contains_query_entity:
        labels.append("D5_BRIDGE_AND_ANSWER_DISCONNECTED")
    elif answer_containing_oracle_f1 is not None and answer_containing_oracle_f1 > b2_f1 and answer_correct:
        labels.append("D6_EVALUATOR_NORMALIZATION_SUSPECT")

    if title_contains_answer:
        labels.append("E1_TITLE_CONTAINS_ANSWER")
    if title_contains_query_entity:
        labels.append("E2_TITLE_CONTAINS_QUERY_ENTITY")
    if title_grouped_success_prior:
        labels.append("E3_TITLE_GROUPED_FIXES_B2_FAILURE")
        labels.append("E5_TITLE_EFFECT_BENCHMARK_SPECIFIC")
        if not graph_grounding_replaced_title_prior:
            labels.append("E4_GRAPH_GROUNDING_FAILED_TO_REPLACE_TITLE")
    if not any(label.startswith("E") for label in labels):
        labels.append("E0_TITLE_NOT_RELEVANT")

    labels.append("F1_ANSWER_CONTAINING_ORACLE_SUCCEEDS" if (answer_containing_oracle_f1 or 0.0) > 0.0 else "F0_ANSWER_CONTAINING_ORACLE_FAILS")
    labels.append("F3_ANSWER_COPY_ORACLE_SUCCEEDS" if (answer_copy_oracle_f1 or 0.0) > 0.0 else "F2_ANSWER_COPY_ORACLE_FAILS")

    primary = "PRIMARY_NO_CLEAR_FAILURE"
    if not answer_correct:
        if not answer_in_pool:
            if answer_active and not answer_phase2:
                primary = "PRIMARY_PHASE_PRESERVATION"
            else:
                primary = "PRIMARY_CANDIDATE_COVERAGE"
        elif not answer_rendered:
            primary = "PRIMARY_RENDERING_ORDER"
        elif title_grouped_success_prior and (title_contains_answer or title_contains_query_entity):
            primary = "PRIMARY_TITLE_SUBJECT_DEPENDENCY"
        elif prediction_wrong_entity or num_plausible >= 4 or "D5_BRIDGE_AND_ANSWER_DISCONNECTED" in labels:
            primary = "PRIMARY_CONTEXT_USE"
        elif (answer_containing_oracle_f1 or 0.0) <= 0.0 < (answer_copy_oracle_f1 or 0.0):
            primary = "PRIMARY_GENERATOR_OR_EVALUATOR"
        elif answer_in_context:
            primary = "PRIMARY_CONTEXT_USE"
        else:
            primary = "PRIMARY_NO_CLEAR_FAILURE"

    return {
        "query_id": query_id,
        "dataset": dataset,
        "question": question,
        "gold_answer": answer,
        "prediction_b2": prediction,
        "b2_em": b2_em,
        "b2_f1": b2_f1,
        "answer_in_context": answer_in_context,
        "answer_in_initial_candidate": answer_initial,
        "answer_in_active_or_projected": answer_active,
        "answer_in_phase1_medoid": answer_phase1,
        "answer_in_phase2_refined_medoid": answer_phase2,
        "answer_in_selected_basin": answer_selected_basin,
        "answer_on_support_tree_Tq": answer_support_tree,
        "answer_in_shell1_S1": answer_shell1,
        "answer_in_B2_candidate_pool": answer_in_pool,
        "answer_rendered_by_B2": answer_rendered,
        "answer_cut_by_budget": answer_cut_by_budget,
        "answer_render_rank": answer_chunk_rank,
        "answer_token_offset": answer_offset,
        "prediction_in_context": prediction_in_context,
        "prediction_is_wrong_entity_in_context": prediction_wrong_entity,
        "num_plausible_answer_like_spans": num_plausible,
        "answer_sentence_contains_query_entity": answer_sentence_contains_query_entity,
        "answer_sentence_contains_bridge_entity": answer_sentence_contains_bridge_entity,
        "title_contains_answer": title_contains_answer,
        "title_contains_query_entity": title_contains_query_entity,
        "title_grouped_success_prior": title_grouped_success_prior,
        "graph_grounding_replaced_title_prior": graph_grounding_replaced_title_prior,
        "answer_containing_oracle_f1": answer_containing_oracle_f1,
        "answer_copy_oracle_f1": answer_copy_oracle_f1,
        "axis_labels": labels,
        "primary_bottleneck": primary,
        "b2_context_node_ids": b2_context_ids,
        "candidate_pool_node_count": len(b2_pool_ids),
        "rendered_node_count": len(b2_context_ids),
        "qa_prompt_name": (b2_row.get("diagnostics") or {}).get("qa_prompt_name"),
        "qa_prompt_hash": (b2_row.get("diagnostics") or {}).get("qa_prompt_hash"),
        "qa_prompt_text_exact_match": (b2_row.get("diagnostics") or {}).get("qa_prompt_text_exact_match"),
    }


def load_unified_failure_traces(paths: UnifiedFailurePaths, *, limit: int | None = None) -> list[dict[str, Any]]:
    examples = read_jsonl_index(paths.examples, limit=limit)
    current = read_jsonl_index(paths.current_qa, limit=limit)
    b2 = read_jsonl_index(paths.b2_qa, limit=limit)
    diag_qa = read_jsonl_index(paths.b2_diagnostic_qa, limit=limit)
    diag_trace = read_jsonl_index(paths.b2_diagnostic_trace, limit=limit)
    answer_oracle = read_jsonl_index(paths.answer_containing_oracle_qa, limit=limit)
    copy_oracle = read_jsonl_index(paths.answer_copy_oracle_qa, limit=limit)
    pool_answer_oracle = read_jsonl_index(paths.b2_candidate_pool_answer_oracle_qa, limit=limit)
    rendered_answer_oracle = read_jsonl_index(paths.b2_rendered_answer_oracle_qa, limit=limit)
    title_grouped = read_jsonl_index(paths.title_grouped_qa, limit=limit)
    graph_grounding = read_jsonl_index(paths.graph_grounding_attribution, limit=limit)

    if not validate_prompt_hash(b2.values()):
        raise ValueError(f"B2 rows for {paths.dataset} do not use the expected common_qa prompt hash")

    query_ids = [query_id for query_id in examples if query_id in b2]
    out: list[dict[str, Any]] = []
    for query_id in query_ids:
        out.append(
            classify_unified_failure_axis(
                dataset=paths.dataset,
                example=examples[query_id],
                current_row=current.get(query_id, {}),
                b2_row=b2[query_id],
                diagnostic_qa_row=diag_qa.get(query_id),
                diagnostic_trace_row=diag_trace.get(query_id),
                answer_containing_oracle_row=answer_oracle.get(query_id),
                answer_copy_oracle_row=copy_oracle.get(query_id),
                b2_candidate_pool_answer_oracle_row=pool_answer_oracle.get(query_id),
                b2_rendered_answer_oracle_row=rendered_answer_oracle.get(query_id),
                title_grouped_row=title_grouped.get(query_id),
                graph_grounding_row=graph_grounding.get(query_id),
            )
        )
    return out

