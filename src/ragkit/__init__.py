"""ragkit: pure-Python BM25 retrieval with citation-grounded answers."""

from ragkit.answer import answer, build_prompt, extract_citations, verify_citations
from ragkit.chunking import chunk_text
from ragkit.index import BM25Index, index_directory, tokenize
from ragkit.models import Answer, Chunk, RetrievedChunk
from ragkit.retrieve import retrieve

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "BM25Index",
    "Chunk",
    "RetrievedChunk",
    "answer",
    "build_prompt",
    "chunk_text",
    "extract_citations",
    "index_directory",
    "retrieve",
    "tokenize",
    "verify_citations",
    "__version__",
]
