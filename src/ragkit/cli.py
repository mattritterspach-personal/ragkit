"""Click CLI for ragkit: index, chunks (offline retrieval), and query."""

from __future__ import annotations

import json
import os

import click
from rich.console import Console
from rich.table import Table

from ragkit import __version__
from ragkit.answer import answer as run_answer
from ragkit.index import BM25Index, index_directory
from ragkit.retrieve import retrieve as run_retrieve


@click.group()
@click.version_option(version=__version__, prog_name="ragkit")
def main() -> None:
    """BM25 retrieval and citation-grounded answers over local documents."""


@main.command("index")
@click.argument("docs_dir", type=click.Path(exists=True, file_okay=False))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False), help="Output index JSON path.")
@click.option("--max-chars", default=800, show_default=True, help="Target chunk size in characters.")
@click.option("--overlap", default=100, show_default=True, help="Overlap carried between chunks.")
def index_cmd(docs_dir: str, output: str, max_chars: int, overlap: int) -> None:
    """Chunk and index .md and .txt files under DOCS_DIR."""
    index = index_directory(docs_dir, max_chars=max_chars, overlap=overlap)
    if len(index) == 0:
        raise click.ClickException(f"no .md or .txt files found under {docs_dir}")
    index.save(output)
    docs = len({c.doc_id for c in index.chunks})
    click.echo(f"Indexed {len(index)} chunks from {docs} documents into {output}")


@main.command("chunks")
@click.argument("index_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("question")
@click.option("--k", default=5, show_default=True, help="Number of chunks to return.")
@click.option("--per-doc-cap", default=2, show_default=True, help="Max chunks per document (0 disables).")
@click.option("--min-score", default=0.0, show_default=True, help="Drop chunks scoring at or below this.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON for machine use.")
def chunks_cmd(
    index_path: str,
    question: str,
    k: int,
    per_doc_cap: int,
    min_score: float,
    as_json: bool,
) -> None:
    """Retrieve top chunks for QUESTION. Fully offline."""
    index = BM25Index.load(index_path)
    results = run_retrieve(index, question, k=k, per_doc_cap=per_doc_cap, min_score=min_score)
    if as_json:
        payload = [
            {"id": r.chunk.id, "doc_id": r.chunk.doc_id, "score": round(r.score, 4), "text": r.chunk.text}
            for r in results
        ]
        click.echo(json.dumps(payload, indent=2))
        return
    if not results:
        click.echo("No chunks matched.")
        return
    table = Table(title=f"Top chunks for: {question}")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Chunk")
    table.add_column("Text", overflow="fold")
    for i, r in enumerate(results, start=1):
        preview = r.chunk.text if len(r.chunk.text) <= 240 else r.chunk.text[:240] + "..."
        table.add_row(str(i), f"{r.score:.3f}", r.chunk.id, preview)
    Console().print(table)


@main.command("query")
@click.argument("index_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("question")
@click.option("--k", default=5, show_default=True, help="Number of chunks to ground on.")
@click.option("--model", default=None, help="Model id. Defaults to AGENT_MODEL or claude-sonnet-4-5.")
@click.option("--max-tokens", default=1024, show_default=True, help="Max tokens in the answer.")
@click.option("--json", "as_json", is_flag=True, help="Emit the full Answer as JSON.")
def query_cmd(
    index_path: str,
    question: str,
    k: int,
    model: str | None,
    max_tokens: int,
    as_json: bool,
) -> None:
    """Answer QUESTION with Claude, grounded in retrieved chunks."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise click.ClickException(
            "ANTHROPIC_API_KEY is not set. Use 'ragkit chunks' for offline retrieval."
        )
    index = BM25Index.load(index_path)
    result = run_answer(question, index, model=model, k=k, max_tokens=max_tokens)
    if as_json:
        click.echo(result.model_dump_json(indent=2))
        return
    console = Console()
    console.print(result.text)
    if result.citations:
        console.print(f"\nCited chunks: {', '.join(result.chunks_used)}")
    if result.invalid_citations:
        console.print(f"Invalid citations: {result.invalid_citations}")
    if result.uncited_sentences:
        console.print("Sentences without citations:")
        for sentence in result.uncited_sentences:
            console.print(f"  - {sentence}")


if __name__ == "__main__":
    main()
