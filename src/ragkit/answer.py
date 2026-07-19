"""Grounded answering with Claude plus citation verification.

Everything except answer() runs offline. The Anthropic client is created
lazily and can be injected, which keeps tests free of network and API keys.
"""

from __future__ import annotations

import os
import re
from typing import Any

from ragkit.chunking import split_sentences
from ragkit.index import BM25Index
from ragkit.models import Answer, RetrievedChunk
from ragkit.prompts import SYSTEM_PROMPT
from ragkit.retrieve import retrieve

DEFAULT_MODEL = "claude-sonnet-4-5"

_CITATION_RE = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Build a user prompt with numbered context chunks and the question."""
    lines = ["Context chunks:"]
    for i, item in enumerate(retrieved, start=1):
        lines.append(f"[{i}] ({item.chunk.doc_id}) {item.chunk.text}")
    lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer using only the chunks above, with bracketed citations.")
    return "\n".join(lines)


def extract_citations(text: str) -> list[int]:
    """Return the sorted set of chunk numbers cited in text."""
    return sorted({int(m) for m in _CITATION_RE.findall(text)})


def uncited_sentences(text: str) -> list[str]:
    """Return sentences in text that carry no bracketed citation."""
    flagged: list[str] = []
    for sentence in split_sentences(text):
        if not _CITATION_RE.search(sentence):
            flagged.append(sentence)
    return flagged


def verify_citations(text: str, n_chunks: int) -> tuple[list[int], list[int], list[str]]:
    """Check citations against the number of context chunks.

    Returns (valid citations, invalid citations, uncited sentences).
    """
    cited = extract_citations(text)
    valid = [c for c in cited if 1 <= c <= n_chunks]
    invalid = [c for c in cited if c < 1 or c > n_chunks]
    return valid, invalid, uncited_sentences(text)


def _default_client() -> Any:
    import anthropic

    return anthropic.Anthropic()


def _response_text(response: Any) -> str:
    return "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()


def answer(
    question: str,
    index: BM25Index,
    client: Any = None,
    model: str | None = None,
    k: int = 5,
    per_doc_cap: int = 2,
    min_score: float = 0.0,
    phrase_boost: float = 1.0,
    max_tokens: int = 1024,
) -> Answer:
    """Retrieve context, ask Claude, and verify citations in the reply.

    If retrieval finds nothing, no API call is made. Pass a client to
    control the API surface (tests inject a fake).
    """
    retrieved = retrieve(
        index,
        question,
        k=k,
        per_doc_cap=per_doc_cap,
        min_score=min_score,
        phrase_boost=phrase_boost,
    )
    if not retrieved:
        return Answer(text="No relevant context found in the index for this question.")

    if client is None:
        client = _default_client()
    if model is None:
        model = os.environ.get("AGENT_MODEL", DEFAULT_MODEL)

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, retrieved)}],
    )
    text = _response_text(response)
    valid, invalid, uncited = verify_citations(text, len(retrieved))
    return Answer(
        text=text,
        citations=valid,
        invalid_citations=invalid,
        chunks_used=[retrieved[c - 1].chunk.id for c in valid],
        uncited_sentences=uncited,
    )
