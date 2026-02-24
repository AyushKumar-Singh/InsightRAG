"""
retriever.py — Retrieve the most relevant chunks for a user query using FAISS.
"""

from __future__ import annotations

import faiss
import numpy as np

from services.embeddings import embed_query


def retrieve(
    query: str,
    index: faiss.IndexFlatL2,
    chunks: list[dict],
    k: int = 5,
) -> list[dict]:
    """Find the top-k most similar chunks to the query.

    Args:
        query:  The user's question string.
        index:  A FAISS index built from chunk embeddings.
        chunks: The original list of chunk dicts (parallel to the index).
        k:      Number of results to return.

    Returns:
        A list of chunk dicts augmented with a "score" key (L2 distance).
        Lower score = more similar.
    """
    query_vector = embed_query(query)

    # Clamp k to the number of available chunks
    k = min(k, index.ntotal)

    distances, indices = index.search(query_vector, k)

    results: list[dict] = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        if idx == -1:
            # FAISS returns -1 for padding when fewer than k results exist
            continue
        chunk = chunks[idx].copy()
        chunk["score"] = float(dist)
        chunk["rank"] = rank + 1
        results.append(chunk)

    return results
