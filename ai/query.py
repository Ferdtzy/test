"""
query.py — Interactive query interface for the RAG system.

Usage:
    # Single query via CLI argument
    python query.py "Apa itu machine learning?"

    # Interactive REPL (no argument)
    python query.py

The script:
  1. Loads the FAISS index built by ingest.py.
  2. Embeds the user query with multilingual-e5-large.
  3. Retrieves the top-K most relevant chunks.
  4. Sends the chunks + query to Gemini Flash for answer generation.
  5. Prints the answer plus source references.
"""

import sys
import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import config

console = Console()


# ── Component loaders ──────────────────────────────────────────────────────────

def load_embeddings() -> HuggingFaceEmbeddings:
    """Load the same embedding model used during ingestion."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_vectorstore(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Load the persisted FAISS index."""
    index_path = config.FAISS_INDEX_PATH
    if not Path(index_path).exists():
        console.print(
            "[red]✗ No FAISS index found.[/red]\n"
            "Run [bold cyan]python ingest.py <file>[/bold cyan] first to index your documents."
        )
        sys.exit(1)
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def build_rag_chain(vectorstore: FAISS):
    """
    Build a LangChain RAG chain:
      retriever → context formatter → prompt → Ollama → string output
    """

    # Retriever — returns top-K chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.TOP_K},
    )

    # Ollama LLM
    llm = ChatOllama(
        model=config.OLLAMA_MODEL,
        temperature=config.OLLAMA_TEMPERATURE,
        base_url=config.OLLAMA_BASE_URL,
    )

    # Prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            f"""
{config.RAG_SYSTEM_PROMPT}

Gunakan konteks berikut untuk menjawab pertanyaan pengguna.

Context:
{{context}}

Jika jawaban tidak ditemukan dalam konteks,
katakan bahwa informasi tidak ditemukan dalam dokumen.
"""
        ),
        ("human", "{question}"),
    ])

    def format_context(docs):
        """Format retrieved chunks into a context string."""
        parts = []

        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page", "")

            header = (
                f"[Chunk {i} | {source}"
                + (f" p.{page+1}" if page != "" else "")
                + "]"
            )

            parts.append(
                f"{header}\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(parts)

    # Full chain
    chain = (
        {
            "context": retriever | format_context,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

# ── Query runner ───────────────────────────────────────────────────────────────

def run_query(query: str, chain, retriever) -> None:
    """Run a single query and print the result with source attribution."""
    console.print(f"\n[bold cyan]Query:[/bold cyan] {query}\n")

    # Retrieve chunks for display
    docs = retriever.invoke(query)

    # Generate answer
    with console.status("[bold green]Thinking…[/bold green]", spinner="dots"):
        answer = chain.invoke(query)

    # Print answer
    console.print(Panel(
        Markdown(answer),
        title="[bold green]Answer[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    # Print source chunks
    if docs:
        table = Table(title="Retrieved Context Chunks", show_lines=True, style="dim")
        table.add_column("#", style="bold", width=3)
        table.add_column("Source", style="cyan", no_wrap=True)
        table.add_column("Score", width=7)
        table.add_column("Excerpt", overflow="fold")

        # Re-run similarity search with scores for display
        scored_docs = retriever.vectorstore.similarity_search_with_score(
            query, k=config.TOP_K
        )
        for i, (doc, score) in enumerate(scored_docs, 1):
            source = doc.metadata.get("source_file", "unknown")
            page   = doc.metadata.get("page", "")
            src    = source + (f" p.{page+1}" if page != "" else "")
            excerpt = doc.page_content[:200].replace("\n", " ") + "…"
            table.add_row(str(i), src, f"{score:.3f}", excerpt)

        console.print(table)


# ── REPL ───────────────────────────────────────────────────────────────────────

def interactive_repl(chain, retriever) -> None:
    """Launch an interactive question-answering loop."""
    console.print(Panel(
        "[bold]RAG Query Interface[/bold]\n"
        f"Model: [cyan]{config.OLLAMA_MODEL}[/cyan] | "
        f"Embeddings: [cyan]{config.EMBEDDING_MODEL}[/cyan] | "
        f"Top-K: [cyan]{config.TOP_K}[/cyan]\n\n"
        "Type your question in any language. Enter [bold]quit[/bold] or [bold]exit[/bold] to stop.\n"
        "Enter [bold]sources[/bold] to list all indexed documents.",
        title="[bold blue]Welcome[/bold blue]",
        border_style="blue",
    ))

    while True:
        try:
            query = console.input("\n[bold yellow]❯[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        if query.lower() == "sources":
            list_indexed_sources()
            continue

        run_query(query, chain, retriever)


def list_indexed_sources() -> None:
    """Print all document source files tracked in the FAISS metadata."""
    try:
        from langchain_community.vectorstores import FAISS as _FAISS
        embeddings = load_embeddings()
        vs = _FAISS.load_local(
            config.FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        sources = set()
        for doc_id in vs.docstore._dict:
            doc = vs.docstore._dict[doc_id]
            src = doc.metadata.get("source_file", "unknown")
            sources.add(src)
        
        table = Table(title="Indexed Documents", style="cyan")
        table.add_column("File", style="bold")
        for src in sorted(sources):
            table.add_row(src)
        console.print(table)
    except Exception as e:
        console.print(f"[red]Could not list sources: {e}[/red]")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the RAG system with multilingual-e5 + FAISS + Gemini."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask. If omitted, launches interactive REPL.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.TOP_K,
        help=f"Number of chunks to retrieve (default: {config.TOP_K}).",
    )
    args = parser.parse_args()

    # Optionally override TOP_K at runtime
    config.TOP_K = args.top_k

    # Load components
    console.print("[dim]Loading embedding model…[/dim]")
    embeddings = load_embeddings()

    console.print("[dim]Loading FAISS index…[/dim]")
    vectorstore = load_vectorstore(embeddings)

    console.print("[dim]Building RAG chain (Ollama)…[/dim]\n")
    chain, retriever = build_rag_chain(vectorstore)

    if args.question:
        # Single-shot mode
        run_query(args.question, chain, retriever)
    else:
        # Interactive REPL
        interactive_repl(chain, retriever)


if __name__ == "__main__":
    main()
