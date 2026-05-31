"""
ingest.py — Upload, preprocess, chunk, and embed PDF/DOCX documents.

Usage:
    python ingest.py path/to/file.pdf
    python ingest.py path/to/file.docx
    python ingest.py path/to/folder/          # ingest all PDF/DOCX in folder

The script:
  1. Copies the file into the ./documents directory.
  2. Loads and cleans the raw text.
  3. Splits into overlapping chunks.
  4. Embeds each chunk with multilingual-e5-large.
  5. Upserts into a persistent FAISS index.
"""

import sys
import shutil
import argparse
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config

console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────────

def copy_to_documents(src: Path) -> Path:
    """Copy source file into the documents directory and return the new path."""
    dest = config.DOCUMENTS_DIR / src.name
    if dest.resolve() != src.resolve():
        shutil.copy2(src, dest)
        console.print(f"  [dim]Copied → {dest}[/dim]")
    else:
        console.print(f"  [dim]File already in documents/[/dim]")
    return dest


def load_document(path: Path) -> list:
    """Load a PDF or DOCX and return a list of LangChain Document objects."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in (".docx", ".doc"):
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Only PDF and DOCX are supported.")
    
    docs = loader.load()
    # Attach the source filename to each document's metadata
    for doc in docs:
        doc.metadata["source_file"] = path.name
    return docs


def clean_text(text: str) -> str:
    """Basic text cleaning: collapse excessive whitespace."""
    import re
    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces/tabs into one
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def preprocess_documents(docs: list) -> list:
    """Apply text cleaning to all loaded documents."""
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    # Drop empty pages
    docs = [d for d in docs if len(d.page_content) > 50]
    return docs


def chunk_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    return chunks


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the multilingual-e5-large embedding model."""
    console.print(f"  [cyan]Loading embedding model:[/cyan] {config.EMBEDDING_MODEL}")
    # multilingual-e5 expects "query: " prefix for queries and "passage: " for docs
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
        # Prepend "passage: " to document texts (required by e5 models)
    )


def upsert_to_faiss(chunks: list, embeddings: HuggingFaceEmbeddings) -> None:
    """Add chunks to the FAISS index (create if not exists, else merge)."""
    index_path = config.FAISS_INDEX_PATH

    if Path(index_path).exists():
        console.print("  [cyan]Loading existing FAISS index…[/cyan]")
        vectorstore = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        vectorstore.add_documents(chunks)
        console.print(f"  [green]Merged {len(chunks)} new chunks into existing index.[/green]")
    else:
        console.print("  [cyan]Creating new FAISS index…[/cyan]")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        console.print(f"  [green]Created index with {len(chunks)} chunks.[/green]")

    vectorstore.save_local(index_path)
    console.print(f"  [green]Index saved → {index_path}[/green]")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def ingest_file(file_path: Path, embeddings: HuggingFaceEmbeddings) -> None:
    """Full pipeline for a single file."""
    console.rule(f"[bold blue]Ingesting: {file_path.name}")

    # 1. Copy to documents/
    console.print("[bold]Step 1/5:[/bold] Copying file to documents/")
    dest_path = copy_to_documents(file_path)

    # 2. Load
    console.print("[bold]Step 2/5:[/bold] Loading document")
    docs = load_document(dest_path)
    console.print(f"  Loaded [yellow]{len(docs)}[/yellow] page(s) / section(s)")

    # 3. Preprocess
    console.print("[bold]Step 3/5:[/bold] Preprocessing (cleaning text)")
    docs = preprocess_documents(docs)
    console.print(f"  [yellow]{len(docs)}[/yellow] non-empty page(s) after cleaning")

    # 4. Chunk
    console.print("[bold]Step 4/5:[/bold] Chunking")
    chunks = chunk_documents(docs)
    console.print(
        f"  [yellow]{len(chunks)}[/yellow] chunks "
        f"(size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})"
    )

    # 5. Embed + store
    console.print("[bold]Step 5/5:[/bold] Embedding & storing in FAISS")
    upsert_to_faiss(chunks, embeddings)

    console.print(f"\n[bold green]✅ Done![/bold green] '{file_path.name}' is now searchable.\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDF/DOCX files into the RAG vector store."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more PDF/DOCX files or a directory containing them.",
    )
    args = parser.parse_args()

    # Resolve all input paths to a flat list of files
    files: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            found = list(p.glob("**/*.pdf")) + list(p.glob("**/*.docx"))
            if not found:
                console.print(f"[yellow]⚠ No PDF/DOCX files found in {p}[/yellow]")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            console.print(f"[red]✗ Path not found: {p}[/red]")

    if not files:
        console.print("[red]No files to ingest. Exiting.[/red]")
        sys.exit(1)

    console.print(f"\n[bold]RAG Ingest Pipeline[/bold] — {len(files)} file(s) queued\n")

    # Load the embedding model once (expensive)
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), transient=True) as progress:
        progress.add_task("Loading multilingual-e5-large embedding model…", total=None)
        embeddings = get_embeddings()

    for file_path in files:
        try:
            ingest_file(file_path, embeddings)
        except Exception as e:
            console.print(f"[red]✗ Failed to ingest {file_path.name}: {e}[/red]")


if __name__ == "__main__":
    main()
