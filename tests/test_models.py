"""Model round-trip and default tests."""

from ragkit.models import Answer, Chunk, RetrievedChunk


def test_chunk_round_trip() -> None:
    chunk = Chunk(id="doc#3", doc_id="doc", position=3, text="Some text.")
    assert Chunk.model_validate(chunk.model_dump()) == chunk


def test_retrieved_chunk_round_trip() -> None:
    item = RetrievedChunk(
        chunk=Chunk(id="doc#0", doc_id="doc", position=0, text="t"), score=1.25
    )
    assert RetrievedChunk.model_validate(item.model_dump()) == item


def test_answer_defaults() -> None:
    result = Answer(text="hello")
    assert result.citations == []
    assert result.invalid_citations == []
    assert result.chunks_used == []
    assert result.uncited_sentences == []


def test_answer_json_round_trip() -> None:
    result = Answer(
        text="A [1].",
        citations=[1],
        invalid_citations=[9],
        chunks_used=["doc#0"],
        uncited_sentences=["B."],
    )
    assert Answer.model_validate_json(result.model_dump_json()) == result
