"""Known-answer tests for the BM25 index and its serialization."""

import math

from ragkit.index import BM25Index, index_directory, tokenize
from ragkit.models import Chunk


def make_index(texts: list[str], doc_ids: list[str] | None = None) -> BM25Index:
    index = BM25Index()
    for i, text in enumerate(texts):
        doc_id = doc_ids[i] if doc_ids else f"doc{i}"
        index.add(Chunk(id=f"{doc_id}#0", doc_id=doc_id, position=0, text=text))
    return index


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Hello, World! v2.0") == ["hello", "world", "v2", "0"]


def test_bm25_known_answer_single_term() -> None:
    # N=2, df(apple)=1 -> idf = ln((2-1+0.5)/(1+0.5)+1) = ln 2.
    # tf=1, dl=avgdl=2 -> norm = k1, score = idf * (k1+1)/(1+k1) = idf.
    index = make_index(["apple banana", "banana cherry"])
    scores = dict(index.score("apple"))
    assert math.isclose(scores[0], math.log(2.0), rel_tol=1e-12)
    assert 1 not in scores  # zero scores are omitted


def test_bm25_known_answer_common_term() -> None:
    # df=2 in N=2 -> idf = ln(0.5/2.5 + 1) = ln 1.2 for both chunks.
    index = make_index(["apple banana", "banana cherry"])
    scores = dict(index.score("banana"))
    assert math.isclose(scores[0], math.log(1.2), rel_tol=1e-12)
    assert math.isclose(scores[1], math.log(1.2), rel_tol=1e-12)


def test_bm25_known_answer_term_frequency() -> None:
    # tf=2, dl=avgdl=2 -> score = ln2 * 2*(k1+1)/(2+k1) = ln2 * 5/3.5.
    index = make_index(["apple apple", "banana cherry"])
    scores = dict(index.score("apple"))
    assert math.isclose(scores[0], math.log(2.0) * 5.0 / 3.5, rel_tol=1e-12)


def test_bm25_prefers_shorter_chunk_for_equal_tf() -> None:
    index = make_index(["apple", "banana cherry apple"])
    scores = dict(index.score("apple"))
    assert scores[0] > scores[1]


def test_repeated_query_terms_do_not_double_count() -> None:
    index = make_index(["apple banana", "banana cherry"])
    once = dict(index.score("apple"))[0]
    twice = dict(index.score("apple apple"))[0]
    assert math.isclose(once, twice, rel_tol=1e-12)


def test_phrase_boost_added_for_exact_phrase() -> None:
    index = make_index(["the quick brown fox", "brown things and quick things"])
    base = dict(index.score("quick brown"))
    boosted = dict(index.score("quick brown", phrase_boost=1.0))
    assert math.isclose(boosted[0] - base[0], 1.0, rel_tol=1e-12)
    assert math.isclose(boosted[1], base[1], rel_tol=1e-12)


def test_phrase_boost_ignored_for_single_token_query() -> None:
    index = make_index(["apple banana"])
    assert dict(index.score("apple"))[0] == dict(index.score("apple", phrase_boost=5.0))[0]


def test_scores_sorted_descending() -> None:
    index = make_index(["apple apple apple", "apple banana", "cherry"])
    ranked = index.score("apple")
    values = [s for _, s in ranked]
    assert values == sorted(values, reverse=True)


def test_serialization_round_trip(tmp_path) -> None:
    index = make_index(["apple banana", "banana cherry", "apple cherry date"])
    path = tmp_path / "index.json"
    index.save(path)
    loaded = BM25Index.load(path)
    assert len(loaded) == 3
    assert loaded.chunks == index.chunks
    for query in ("apple", "banana cherry", "date"):
        assert loaded.score(query, phrase_boost=1.0) == index.score(query, phrase_boost=1.0)


def test_index_directory_stable_doc_ids(tmp_path) -> None:
    (tmp_path / "b.md").write_text("Bravo document about apples.")
    (tmp_path / "a.txt").write_text("Alpha document about bananas.")
    (tmp_path / "skip.rst").write_text("Ignored file.")
    index = index_directory(tmp_path)
    assert [c.doc_id for c in index.chunks] == ["a.txt", "b.md"]
    assert [c.id for c in index.chunks] == ["a.txt#0", "b.md#0"]
