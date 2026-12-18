"""Knowledge-base ingestion and retrieval for CampusIQ.

Provides a lightweight, dependency-light vector store for academic Q&A and
learning recommendations. Documents are loaded from ``data/knowledge_base/``,
split into overlapping chunks, embedded with scikit-learn TF-IDF, and persisted
to disk so ingestion is repeatable without duplicating chunks.

Design notes
------------
* Embedding provider: scikit-learn ``TfidfVectorizer`` (pure Python, no API key,
  no model download). Works on Python 3.10-3.14 and on Streamlit Community
  Cloud without build tools. The retriever is swappable for sentence-transformers
  + chromadb later; see ``VECTOR_STORE_DIR``.
* Persistence: vectors (``.npy``) + metadata (``.json``) + fitted vectorizer
  (``joblib``) are written to ``VECTOR_STORE_DIR`` (default ``data/chroma_db/``).
  This path matches the project-layout requirement; a real ``chromadb`` instance
  can be pointed at the same directory later.
* Repeatable ingestion: every source file is hashed (SHA-256). On each ingest
  run the store is rebuilt from the current set of source files, so added,
  changed, or deleted documents are all reflected exactly once -- no duplicate
  chunks, no stale chunks.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent

KNOWLEDGE_BASE_DIR = Path(
    os.environ.get(
        "CAMPUSIQ_KNOWLEDGE_BASE_DIR",
        _HERE / "data" / "knowledge_base",
    )
)

# Default store path matches the project-layout requirement (data/chroma_db/).
VECTOR_STORE_DIR = Path(
    os.environ.get(
        "CAMPUSIQ_VECTOR_STORE_DIR",
        _HERE / "data" / "chroma_db",
    )
)

EMBEDDING_PROVIDER = "scikit-learn TfidfVectorizer"
EMBEDDING_MODEL = "tfidf (word-level n-grams 1-2)"

VECTOR_FILE = "vectors.npy"
METADATA_FILE = "metadata.json"
VECTORIZER_FILE = "vectorizer.joblib"
SOURCE_INDEX_FILE = "source_index.json"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """One retrieved chunk with source attribution."""

    text: str
    source: str            # filename, e.g. "academic_notes.pdf"
    page: Optional[int]    # page number for PDFs, None for .txt / unknown
    chunk_index: int
    score: float = 0.0     # cosine similarity to the query


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _load_text(path: Path) -> List[tuple]:
    """Return list of (text, page_or_none) for a supported document."""
    ext = path.suffix.lower()
    pages: List[tuple] = []

    if ext == ".txt":
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")
        pages.append((text, None))
        return pages

    if ext == ".pdf":
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            pages.append((text, i))
        return pages

    return pages


def _split_pages(pages, source: str):
    """Split document pages into overlapping chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = []
    index = 0
    for text, page in pages:
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            chunks.append(
                {
                    "id": f"{source}::{index}",
                    "text": piece,
                    "source": source,
                    "page": page,
                    "chunk_index": index,
                }
            )
            index += 1
    return chunks


# ---------------------------------------------------------------------------
# Vector store (pure Python + numpy)
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """TF-IDF vector store persisted to disk."""

    def __init__(self, kb_dir=KNOWLEDGE_BASE_DIR, store_dir=VECTOR_STORE_DIR):
        self.kb_dir = Path(kb_dir)
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.vectors: Optional[np.ndarray] = None
        self.metadata: List[dict] = []
        self.source_index: dict = {}  # filename -> sha256
        self._loaded = False

    # -- persistence --------------------------------------------------------

    def _paths(self):
        return {
            "vectors": self.store_dir / VECTOR_FILE,
            "metadata": self.store_dir / METADATA_FILE,
            "vectorizer": self.store_dir / VECTORIZER_FILE,
            "source_index": self.store_dir / SOURCE_INDEX_FILE,
        }

    def save(self) -> None:
        p = self._paths()
        if self.vectors is not None:
            np.save(p["vectors"], self.vectors)
        with open(p["metadata"], "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        joblib.dump(self.vectorizer, p["vectorizer"])
        with open(p["source_index"], "w", encoding="utf-8") as f:
            json.dump(self.source_index, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        p = self._paths()
        if not all(path.exists() for path in p.values()):
            return False
        try:
            self.vectors = np.load(p["vectors"])
            with open(p["metadata"], encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.vectorizer = joblib.load(p["vectorizer"])
            with open(p["source_index"], encoding="utf-8") as f:
                self.source_index = json.load(f)
            self._loaded = True
            return True
        except Exception:
            self._loaded = False
            return False

    # -- ingestion ----------------------------------------------------------

    def _current_sources(self):
        """Map filename -> sha256 for all supported files in kb_dir."""
        sources = {}
        if not self.kb_dir.exists():
            return sources
        for path in sorted(self.kb_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                sources[path.name] = _sha256(path)
        return sources

    def ingest(self) -> dict:
        """(Re)build the vector store from the current knowledge-base files.

        Returns a summary dict with counts of added/skipped/removed sources.
        """
        self.store_dir.mkdir(parents=True, exist_ok=True)
        current = self._current_sources()
        previous = dict(self.source_index)

        added = []
        skipped = []
        removed = []

        # Detect removed sources.
        for name in list(previous.keys()):
            if name not in current:
                removed.append(name)

        # Determine which sources need (re)ingestion.
        to_ingest = {
            name: h for name, h in current.items()
            if previous.get(name) != h
        }

        # Load + split all current sources.
        all_chunks: List[dict] = []
        for name in sorted(current.keys()):
            path = self.kb_dir / name
            pages = _load_text(path)
            chunks = _split_pages(pages, name)
            if to_ingest.get(name):
                added.append(name)
            else:
                skipped.append(name)
            all_chunks.extend(chunks)

        self.source_index = current

        if all_chunks:
            texts = [c["text"] for c in all_chunks]
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
            )
            self.vectors = self.vectorizer.fit_transform(texts).toarray()
            self.metadata = all_chunks
        else:
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
            )
            self.vectors = np.zeros((0, 0), dtype=float)
            self.metadata = []

        self.save()
        self._loaded = True

        return {
            "added": added,
            "skipped": skipped,
            "removed": removed,
            "total_chunks": len(self.metadata),
            "total_sources": len(current),
        }

    # -- retrieval ----------------------------------------------------------

    def _ensure_loaded(self):
        if not self._loaded:
            self.load()

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Chunk]:
        self._ensure_loaded()
        if self.vectors is None or self.vectors.shape[0] == 0 or not self.metadata:
            return []

        query_vec = self.vectorizer.transform([query]).toarray()
        # Cosine similarity.
        norms = np.linalg.norm(self.vectors, axis=1)
        qnorm = np.linalg.norm(query_vec)
        if qnorm == 0 or norms.max() == 0:
            return []
        sims = (self.vectors @ query_vec.T).ravel() / (norms * qnorm + 1e-12)

        top_idx = np.argsort(sims)[::-1][:top_k]
        results = []
        for i in top_idx:
            if sims[i] <= 0:
                continue
            m = self.metadata[i]
            results.append(
                Chunk(
                    text=m["text"],
                    source=m["source"],
                    page=m.get("page"),
                    chunk_index=m.get("chunk_index", 0),
                    score=float(sims[i]),
                )
            )
        return results

    def is_empty(self) -> bool:
        self._ensure_loaded()
        return len(self.metadata) == 0

    def status(self) -> dict:
        self._ensure_loaded()
        return {
            "kb_dir": str(self.kb_dir),
            "store_dir": str(self.store_dir),
            "embedding_provider": EMBEDDING_PROVIDER,
            "embedding_model": EMBEDDING_MODEL,
            "total_chunks": len(self.metadata),
            "total_sources": len(self.source_index),
            "sources": sorted(self.source_index.keys()),
            "empty": len(self.metadata) == 0,
        }


# Module-level singleton used by the agent tools.
_kb = KnowledgeBase()


def ingest_knowledge_base() -> dict:
    """(Re)ingest all documents from the knowledge base into the vector store."""
    return _kb.ingest()


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> List[Chunk]:
    """Retrieve the most relevant chunks for an academic question."""
    return _kb.retrieve(query, top_k=top_k)


def kb_status() -> dict:
    """Return knowledge-base status (sources, chunk count, empty flag)."""
    return _kb.status()


def is_kb_empty() -> bool:
    return _kb.is_empty()


def recommend_resources(topic: str, top_k: int = DEFAULT_TOP_K) -> List[Chunk]:
    """Retrieve learning resources relevant to a topic (wraps retrieve)."""
    return _kb.retrieve(topic, top_k=top_k)
