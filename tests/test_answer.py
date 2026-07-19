"""Citation verification and the answer flow with a mocked Anthropic client."""

from types import SimpleNamespace

from ragkit.answer import (
    answer,
    build_prompt,
    extract_citations,
    uncited_sentences,
    verify_citations,
)
from ragkit.index import BM25Index
from ragkit.models import Chunk, RetrievedChunk
from ragkit.prompts import SYSTEM_PROMPT


class FakeMessages:
    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self._text)])


class FakeClient:
    def __init__(self, text: str) -> None:
        self.messages = FakeMessages(text)


def make_index() -> BM25Index:
    index = BM25Index()
    index.add(Chunk(id="a.md#0", doc_id="a.md", position=0, text="Cats sleep sixteen hours a day."))
    index.add(Chunk(id="b.md#0", doc_id="b.md", position=0, text="Cats purr when they are content."))
    return index


def test_extract_citations_sorted_unique() -> None:
    assert extract_citations("A [2] b [1][2] c [10].") == [1, 2, 10]
    assert extract_citations("no citations here") == []


def test_uncited_sentences_flagged() -> None:
    text = "Cats sleep a lot [1]. They also purr. Purring signals comfort [2]."
    assert uncited_sentences(text) == ["They also purr."]


def test_verify_citations_valid_invalid_and_uncited() -> None:
    text = "Cats sleep a lot [1]. Dogs bark [3]. This sentence has no source."
    valid, invalid, uncited = verify_citations(text, n_chunks=2)
    assert valid == [1]
    assert invalid == [3]
    assert uncited == ["This sentence has no source."]


def test_build_prompt_numbers_chunks() -> None:
    index = make_index()
    retrieved = [
        RetrievedChunk(chunk=index.chunks[0], score=1.0),
        RetrievedChunk(chunk=index.chunks[1], score=0.5),
    ]
    prompt = build_prompt("How long do cats sleep?", retrieved)
    assert "[1] (a.md) Cats sleep sixteen hours a day." in prompt
    assert "[2] (b.md) Cats purr when they are content." in prompt
    assert "Question: How long do cats sleep?" in prompt


def test_answer_flow_with_mocked_client() -> None:
    client = FakeClient("Cats sleep sixteen hours a day [1]. They purr when content [2]. Cats also rule the internet.")
    result = answer("how long do cats sleep and why do they purr", make_index(), client=client, model="test-model")

    assert result.citations == [1, 2]
    assert result.invalid_citations == []
    assert set(result.chunks_used) == {"a.md#0", "b.md#0"}
    assert result.uncited_sentences == ["Cats also rule the internet."]

    assert len(client.messages.calls) == 1
    call = client.messages.calls[0]
    assert call["model"] == "test-model"
    assert call["system"] == SYSTEM_PROMPT
    assert "Context chunks:" in call["messages"][0]["content"]


def test_answer_flags_invalid_citation_from_model() -> None:
    client = FakeClient("Cats sleep a lot [1][7].")
    result = answer("cats sleep", make_index(), client=client, model="test-model")
    assert result.citations == [1]
    assert result.invalid_citations == [7]
    assert result.chunks_used == ["a.md#0"]


def test_answer_without_retrieval_skips_api_call() -> None:
    client = FakeClient("should never be used")
    result = answer("zebra migration patterns", make_index(), client=client)
    assert client.messages.calls == []
    assert result.citations == []
    assert "No relevant context" in result.text


def test_answer_model_defaults_from_env(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", "env-model")
    client = FakeClient("Cats sleep [1].")
    answer("cats sleep", make_index(), client=client)
    assert client.messages.calls[0]["model"] == "env-model"
