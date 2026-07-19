"""Tests for top-k retrieval with per-doc cap and min-score filter."""

from ragkit.index import BM25Index
from ragkit.models import Chunk
from ragkit.retrieve import retrieve


def build_index() -> BM25Index:
    index = BM25Index()
    texts = {
        "a.md": ["apple pie recipe", "apple tart recipe", "apple crumble recipe"],
        "b.md": ["apple orchard tour"],
        "c.md": ["banana bread recipe"],
    }
    for doc_id, chunks in texts.items():
        for i, text in enumerate(chunks):
            index.add(Chunk(id=f"{doc_id}#{i}", doc_id=doc_id, position=i, text=text))
    return index


def test_per_doc_cap_limits_single_document() -> None:
    results = retrieve(build_index(), "apple", k=10, per_doc_cap=2)
    from_a = [r for r in results if r.chunk.doc_id == "a.md"]
    assert len(from_a) == 2
    assert any(r.chunk.doc_id == "b.md" for r in results)


def test_per_doc_cap_zero_disables_cap() -> None:
    results = retrieve(build_index(), "apple", k=10, per_doc_cap=0)
    assert len([r for r in results if r.chunk.doc_id == "a.md"]) == 3


def test_k_limits_result_count() -> None:
    results = retrieve(build_index(), "apple recipe", k=2, per_doc_cap=0)
    assert len(results) == 2


def test_min_score_filters_low_scores() -> None:
    index = build_index()
    all_results = retrieve(index, "apple", k=10, per_doc_cap=0)
    cutoff = max(r.score for r in all_results)
    filtered = retrieve(index, "apple", k=10, per_doc_cap=0, min_score=cutoff)
    assert filtered == []


def test_no_match_returns_empty() -> None:
    assert retrieve(build_index(), "zebra", k=5) == []


def test_results_ordered_by_score() -> None:
    results = retrieve(build_index(), "apple recipe", k=10, per_doc_cap=0)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_k_zero_returns_empty() -> None:
    assert retrieve(build_index(), "apple", k=0) == []
