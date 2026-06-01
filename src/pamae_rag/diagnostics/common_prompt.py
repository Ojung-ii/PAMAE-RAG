from __future__ import annotations

import hashlib


COMMON_QA_PROMPT = """You are a QA assistant.
Answer the question using only the provided Context.
When possible, use a concise answer explicitly supported by the Context.
Return only the final short answer.
Do not output reasoning, explanations, citations, Markdown, or prefixes.
For yes/no questions, output exactly yes or no in lowercase.
If the answer cannot be found in the Context, output exactly: insufficient information

Question: {question}
Context:
{context}
Answer:"""

COMMON_QA_PROMPT_NAME = "common_qa"
COMMON_QA_PROMPT_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def common_qa_prompt_hash() -> str:
    return hashlib.sha256(COMMON_QA_PROMPT.encode("utf-8")).hexdigest()


def common_qa_prompt_text_exact_match() -> bool:
    return common_qa_prompt_hash() == COMMON_QA_PROMPT_HASH


__all__ = [
    "COMMON_QA_PROMPT",
    "COMMON_QA_PROMPT_HASH",
    "COMMON_QA_PROMPT_NAME",
    "common_qa_prompt_hash",
    "common_qa_prompt_text_exact_match",
]
