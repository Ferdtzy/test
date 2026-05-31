"""
config.py — Central configuration for the RAG system.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

DOCUMENTS_DIR = BASE_DIR / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

DOCUMENTS_DIR.mkdir(exist_ok=True)
VECTORSTORE_DIR.mkdir(exist_ok=True)

# ── Embeddings ─────────────────────────────────────────────────────────
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DEVICE = "cpu"

# ── Chunking ───────────────────────────────────────────────────────────
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# ── Vector Store ───────────────────────────────────────────────────────
FAISS_INDEX_PATH = str(VECTORSTORE_DIR / "faiss_index")

# ── Retrieval ──────────────────────────────────────────────────────────
TOP_K = 5

# ── Ollama ─────────────────────────────────────────────────────────────
OLLAMA_MODEL = "qwen3:8b"

OLLAMA_BASE_URL = "http://localhost:11434"

OLLAMA_TEMPERATURE = 0.2

# ── Prompt ─────────────────────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """
You are a helpful multilingual assistant.

Answer ONLY from the provided context.

If the answer is not present in the context,
say that the information was not found in the documents.

Always answer in the same language as the user's question.

Context:
{context}
"""