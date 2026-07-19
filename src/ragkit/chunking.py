"""Paragraph and sentence aware chunking with overlap and stable chunk ids."""

from __future__ import annotations

import re

from ragkit.models import Chunk

_PARA_RE = re.compile(r"\n\s*\n")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_paragraphs(text: str) -> list[str]:
    """Split text on blank lines, dropping empty paragraphs."""
    return [p.strip() for p in _PARA_RE.split(text) if p.strip()]


def split_sentences(text: str) -> list[str]:
    """Split text on sentence-final punctuation followed by whitespace."""
    return [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]


def _units(text: str, max_chars: int) -> list[str]:
    """Break text into paragraph units, splitting oversized paragraphs into sentences.

    Sentences longer than max_chars are hard-split so every unit fits.
    """
    units: list[str] = []
    for para in split_paragraphs(text):
        if len(para) <= max_chars:
            units.append(para)
            continue
        for sentence in split_sentences(para):
            while len(sentence) > max_chars:
                units.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if sentence:
                units.append(sentence)
    return units


def _overlap_tail(units: list[str], overlap: int) -> list[str]:
    """Return the trailing units whose joined length fits within overlap."""
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        added = len(unit) + (1 if tail else 0)
        if total + added > overlap:
            break
        tail.insert(0, unit)
        total += added
    return tail


def chunk_text(
    text: str,
    doc_id: str,
    max_chars: int = 800,
    overlap: int = 100,
) -> list[Chunk]:
    """Chunk text into units of roughly max_chars with trailing-unit overlap.

    Chunk ids are stable: the same input always produces the same ids.
    A chunk may exceed max_chars by at most the overlap carried in from
    the previous chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    units = _units(text, max_chars)
    chunks: list[Chunk] = []
    current: list[str] = []
    seed_count = 0

    def current_len() -> int:
        return sum(len(u) for u in current) + max(0, len(current) - 1)

    def emit() -> None:
        position = len(chunks)
        chunks.append(
            Chunk(
                id=f"{doc_id}#{position}",
                doc_id=doc_id,
                position=position,
                text="\n".join(current),
            )
        )

    for unit in units:
        separator = 1 if current else 0
        fresh_units = len(current) - seed_count
        if current and fresh_units > 0 and current_len() + separator + len(unit) > max_chars:
            emit()
            current = _overlap_tail(current, overlap)
            seed_count = len(current)
        current.append(unit)

    if len(current) > seed_count:
        emit()
    return chunks
