"""
embeddings.py — Generate embeddings with sentence-transformers and build a FAISS index.

Uses a lazy-loaded singleton model to avoid reloading on every call.
"""

from __future__ import annotations

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Lazy-loaded singleton embedding model
# ---------------------------------------------------------------------------
_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model() -> SentenceTransformer:
    """Return the embedding model, loading it only once."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_index(chunks: list[dict]) -> tuple[faiss.IndexFlatL2, list[dict]]:
    """Embed all chunks and build a FAISS L2 index.

    Args:
        chunks: List of chunk dicts (must contain a "text" key).

    Returns:
        A tuple of (FAISS index, original chunks list) so the caller can
        map search results back to chunk metadata.

    Raises:
        ValueError: If chunks list is empty (no text to embed).
    """
    if not chunks:
        raise ValueError(
            "No text chunks to embed. The PDF may be scanned/image-only "
            "or contain no extractable text."
        )

    model = _get_model()

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    # Normalise to float32 and ensure 2D shape (N, dim)
    embeddings = np.array(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    # Create a flat (brute-force) L2 index — fast enough for <100k vectors
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, chunks


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string.

    Args:
        query: The user's question.

    Returns:
        A numpy array of shape (1, dim) suitable for FAISS search.
    """
    model = _get_model()
    vector = model.encode([query])
    return np.array(vector, dtype=np.float32)
