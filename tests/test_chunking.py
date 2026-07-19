"""Boundary tests for the chunker."""

import pytest

from ragkit.chunking import chunk_text, split_paragraphs, split_sentences


def test_split_paragraphs_on_blank_lines() -> None:
    text = "First para.\n\nSecond para.\n\n\nThird para.\n"
    assert split_paragraphs(text) == ["First para.", "Second para.", "Third para."]


def test_split_sentences() -> None:
    assert split_sentences("One. Two! Three? Four") == ["One.", "Two!", "Three?", "Four"]


def test_short_text_single_chunk() -> None:
    chunks = chunk_text("Just one small paragraph.", "doc.md")
    assert len(chunks) == 1
    assert chunks[0].id == "doc.md#0"
    assert chunks[0].doc_id == "doc.md"
    assert chunks[0].position == 0
    assert chunks[0].text == "Just one small paragraph."


def test_chunks_respect_size_budget() -> None:
    paragraphs = [f"Paragraph number {i} with some filler words in it." for i in range(12)]
    text = "\n\n".join(paragraphs)
    max_chars, overlap = 120, 60
    chunks = chunk_text(text, "doc", max_chars=max_chars, overlap=overlap)
    assert len(chunks) > 1
    for chunk in chunks:
        # A chunk may exceed max_chars only by the carried-in overlap.
        assert len(chunk.text) <= max_chars + overlap + 1


def test_overlap_repeats_trailing_unit() -> None:
    paragraphs = [f"Paragraph number {i} with some filler words in it." for i in range(12)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, "doc", max_chars=120, overlap=60)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_unit = prev.text.split("\n")[-1]
        assert nxt.text.startswith(last_unit)


def test_zero_overlap_covers_all_paragraphs_once() -> None:
    paragraphs = [f"Para {i} content." for i in range(8)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, "doc", max_chars=40, overlap=0)
    joined = "\n".join(c.text for c in chunks)
    for para in paragraphs:
        assert joined.count(para) == 1


def test_long_paragraph_split_at_sentences() -> None:
    sentences = [f"Sentence {i} says something moderately useful." for i in range(10)]
    text = " ".join(sentences)  # one long paragraph
    chunks = chunk_text(text, "doc", max_chars=120, overlap=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.rstrip().endswith(".")


def test_giant_sentence_hard_split() -> None:
    text = "x" * 500  # no punctuation at all
    chunks = chunk_text(text, "doc", max_chars=100, overlap=0)
    assert all(len(c.text) <= 100 for c in chunks)
    assert sum(len(c.text) for c in chunks) == 500


def test_stable_ids_across_runs() -> None:
    text = "\n\n".join(f"Paragraph {i} here." for i in range(20))
    first = chunk_text(text, "doc", max_chars=60, overlap=20)
    second = chunk_text(text, "doc", max_chars=60, overlap=20)
    assert first == second


def test_empty_text_yields_no_chunks() -> None:
    assert chunk_text("", "doc") == []
    assert chunk_text("   \n\n  ", "doc") == []


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_text("text", "doc", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("text", "doc", max_chars=100, overlap=100)
