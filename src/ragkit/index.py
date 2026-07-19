"""Pure-Python Okapi BM25 index with JSON serialization and phrase boosting."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from ragkit.chunking import chunk_text
from ragkit.models import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_SUFFIXES = (".md", ".txt")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory Okapi BM25 index over chunks.

    Scores follow the standard formula with idf = ln((N - df + 0.5) / (df + 0.5) + 1).
    The hybrid score adds an optional exact-phrase boost when the full query
    phrase (two or more tokens) appears verbatim in a chunk.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.term_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        self.doc_freq: dict[str, int] = {}
        self._norm_texts: list[str] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunk: Chunk) -> None:
        """Add one chunk to the index."""
        tokens = tokenize(chunk.text)
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for term in tf:
            self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
        self.chunks.append(chunk)
        self.term_freqs.append(tf)
        self.doc_lens.append(len(tokens))
        self._norm_texts.append(" ".join(tokens))

    def add_many(self, chunks: list[Chunk]) -> None:
        """Add several chunks to the index."""
        for chunk in chunks:
            self.add(chunk)

    @property
    def avgdl(self) -> float:
        """Average chunk length in tokens."""
        return sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0

    def idf(self, term: str) -> float:
        """Inverse document frequency for a term."""
        df = self.doc_freq.get(term, 0)
        n = len(self.chunks)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def bm25(self, query: str, index: int) -> float:
        """Okapi BM25 score of the chunk at index against the query."""
        tf = self.term_freqs[index]
        dl = self.doc_lens[index]
        avgdl = self.avgdl
        score = 0.0
        for term in dict.fromkeys(tokenize(query)):
            f = tf.get(term, 0)
            if f == 0:
                continue
            norm = self.k1 * (1 - self.b + self.b * dl / avgdl) if avgdl else self.k1
            score += self.idf(term) * f * (self.k1 + 1) / (f + norm)
        return score

    def score(self, query: str, phrase_boost: float = 0.0) -> list[tuple[int, float]]:
        """Score every chunk, returning (chunk_index, score) sorted by score desc.

        Chunks with a score of zero are omitted. Ties break on chunk index.
        """
        q_tokens = tokenize(query)
        phrase = " ".join(q_tokens)
        results: list[tuple[int, float]] = []
        for i in range(len(self.chunks)):
            s = self.bm25(query, i)
            if phrase_boost > 0 and len(q_tokens) >= 2 and phrase in self._norm_texts[i]:
                s += phrase_boost
            if s > 0:
                results.append((i, s))
        results.sort(key=lambda pair: (-pair[1], pair[0]))
        return results

    def to_dict(self) -> dict:
        """Serialize the index to a JSON-compatible dict."""
        return {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "chunks": [c.model_dump() for c in self.chunks],
            "term_freqs": self.term_freqs,
            "doc_lens": self.doc_lens,
            "doc_freq": self.doc_freq,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BM25Index":
        """Restore an index from to_dict output."""
        index = cls(k1=float(data["k1"]), b=float(data["b"]))
        index.chunks = [Chunk.model_validate(c) for c in data["chunks"]]
        index.term_freqs = [
            {term: int(freq) for term, freq in tf.items()} for tf in data["term_freqs"]
        ]
        index.doc_lens = [int(n) for n in data["doc_lens"]]
        index.doc_freq = {term: int(df) for term, df in data["doc_freq"].items()}
        index._norm_texts = [" ".join(tokenize(c.text)) for c in index.chunks]
        return index

    def save(self, path: str | Path) -> None:
        """Write the index to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """Read an index from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def index_directory(
    directory: str | Path,
    max_chars: int = 800,
    overlap: int = 100,
    suffixes: tuple[str, ...] = DEFAULT_SUFFIXES,
) -> BM25Index:
    """Chunk and index every matching file under a directory.

    Doc ids are file paths relative to the directory, sorted for stability.
    """
    root = Path(directory)
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes
    )
    index = BM25Index()
    for path in files:
        doc_id = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        index.add_many(chunk_text(text, doc_id, max_chars=max_chars, overlap=overlap))
    return index
