"""
config.py — Central configuration for the RAG system.
All tuneable parameters live here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

DOCUMENTS_DIR.mkdir(exist_ok=True)
VECTORSTORE_DIR.mkdir(exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# ── Embedding model ────────────────────────────────────────────────────────────
# multilingual-e5-large supports 100+ languages including Bahasa Indonesia
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DEVICE = "cpu"  # change to "cuda" if GPU is available

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 512   # characters per chunk
CHUNK_OVERLAP = 64    # overlap between consecutive chunks

# ── FAISS vectorstore ──────────────────────────────────────────────────────────
FAISS_INDEX_PATH = str(VECTORSTORE_DIR / "faiss_index")

# ── Retrieval ──────────────────────────────────────────────────────────────────
TOP_K = 5  # how many chunks to retrieve per query

# ── Gemini LLM ─────────────────────────────────────────────────────────────────
GEMINI_MODEL       = "gemini-3.1-flash-lite"
GEMINI_TEMPERATURE = 0.2
GEMINI_MAX_TOKENS  = 1024

# ── RAG prompt template ────────────────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """You are a helpful multilingual assistant.
Answer the question **only** using the provided context.
If the answer cannot be found in the context, say so clearly.
Be concise and cite which document section supports your answer when possible.

Context:
{context}
"""
