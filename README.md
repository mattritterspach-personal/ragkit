# ragkit

Retrieval-augmented generation toolkit with pure-Python BM25 retrieval and citation-grounded answers from Claude.

[![ci](https://github.com/mattritterspach-personal/ragkit/actions/workflows/ci.yml/badge.svg)](https://github.com/mattritterspach-personal/ragkit/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## What it does

- Chunks markdown and text files with paragraph and sentence awareness, configurable overlap, and stable chunk ids.
- Builds an Okapi BM25 index in pure Python, serialized to a single JSON file. No vector database, no embeddings.
- Adds an exact-phrase boost on top of BM25 for hybrid scoring.
- Retrieves top-k chunks with a per-document cap and a minimum score filter.
- Asks Claude for an answer grounded in numbered chunks, then verifies every bracketed citation and flags sentences that cite nothing.

## How it works

Documents are chunked and indexed offline. At query time the index returns the top-k chunks, which are numbered and placed in a prompt. Claude must support each sentence with bracketed citations like [1] or [2][3]. The response is checked: cited numbers that do not exist are reported as invalid, and sentences without any citation are listed so you can spot ungrounded claims.

```
docs/ -> chunking -> BM25 index (JSON)
                          |
question -> retrieve top-k -> numbered prompt -> Claude -> verify citations -> Answer
```

Indexing and retrieval are fully offline. Only `ragkit query` calls the API.

## Quickstart

```bash
pip install -e .
export ANTHROPIC_API_KEY=sk-ant-...

ragkit index examples/docs -o index.json
ragkit chunks index.json "how do I enable caching"   # offline retrieval
ragkit query index.json "how do I enable caching"
```

Example output (illustrative):

```
Set cache.enabled = true in lumen.toml to reuse unchanged page renders [1].
The cache directory defaults to .lumen-cache and can be moved with cache.dir [1].

Cited chunks: configuration.md#1
```

The model defaults to `claude-sonnet-4-5` and can be overridden with `--model` or the `AGENT_MODEL` environment variable.

## Commands

| Command | What it does |
| --- | --- |
| `ragkit index DIR -o index.json` | Chunk and index .md and .txt files under DIR. |
| `ragkit chunks index.json "question"` | Retrieve top chunks offline. Supports `--k`, `--per-doc-cap`, `--min-score`, `--json`. |
| `ragkit query index.json "question"` | Answer with Claude, grounded in retrieved chunks. Supports `--k`, `--model`, `--max-tokens`, `--json`. |

## License

MIT. See [LICENSE](LICENSE).
