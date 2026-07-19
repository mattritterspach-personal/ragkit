"""Top-k retrieval with a per-document cap and a minimum score filter."""

from __future__ import annotations

from ragkit.index import BM25Index
from ragkit.models import RetrievedChunk


def retrieve(
    index: BM25Index,
    query: str,
    k: int = 5,
    per_doc_cap: int = 2,
    min_score: float = 0.0,
    phrase_boost: float = 1.0,
) -> list[RetrievedChunk]:
    """Return up to k chunks ordered by hybrid score.

    Chunks scoring at or below min_score are dropped. At most per_doc_cap
    chunks per source document are returned (0 disables the cap).
    """
    if k <= 0:
        return []
    results: list[RetrievedChunk] = []
    per_doc: dict[str, int] = {}
    for i, score in index.score(query, phrase_boost=phrase_boost):
        if score <= min_score:
            continue
        chunk = index.chunks[i]
        if per_doc_cap > 0 and per_doc.get(chunk.doc_id, 0) >= per_doc_cap:
            continue
        per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
        results.append(RetrievedChunk(chunk=chunk, score=score))
        if len(results) >= k:
            break
    return results
