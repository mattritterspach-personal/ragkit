"""Pydantic models for ragkit inputs and outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A contiguous span of a source document with a stable id."""

    id: str
    doc_id: str
    position: int
    text: str


class RetrievedChunk(BaseModel):
    """A chunk paired with its retrieval score."""

    chunk: Chunk
    score: float


class Answer(BaseModel):
    """A grounded answer with citation bookkeeping.

    citations holds cited chunk numbers that exist in the context.
    invalid_citations holds cited numbers with no matching chunk.
    uncited_sentences lists sentences that carry no citation.
    """

    text: str
    citations: list[int] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
    chunks_used: list[str] = Field(default_factory=list)
    uncited_sentences: list[str] = Field(default_factory=list)
