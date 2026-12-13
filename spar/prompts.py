"""Prompt templates used by the SPAR evaluation."""

from __future__ import annotations

from typing import Iterable

STANDARD_RAG_PROMPT = """You are a helpful assistant, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts. Your answer should be short and concise. If you cannot find the answer to the question, just say "I don't know".

Contexts:
{contexts}

Query: {question}

Answer:"""


def build_rag_prompt(question: str, contexts: Iterable[str]) -> str:
    """Build the standard RAG prompt (Query = the actual retrieval query)."""
    return STANDARD_RAG_PROMPT.format(
        question=question, contexts="\n".join(contexts)
    )
