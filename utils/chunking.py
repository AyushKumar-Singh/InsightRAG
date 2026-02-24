"""
chunking.py — Split extracted page text into overlapping chunks for embedding.

Each chunk is a dict with:
  - text:        the chunk content
  - page:        source page number (1-indexed)
  - chunk_index: sequential chunk id across the entire document
"""

from __future__ import annotations


def chunk_text(
    pages: list[dict],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[dict]:
    """Split page texts into overlapping word-level chunks.

    Args:
        pages:      List of {"page": int, "text": str} dicts from the PDF.
        chunk_size: Target number of words per chunk (aim for 500-800 tokens).
        overlap:    Number of words shared between consecutive chunks.

    Returns:
        List of chunk dicts with keys: text, page, chunk_index.
    """
    chunks: list[dict] = []
    chunk_index = 0

    for page_info in pages:
        page_number = page_info["page"]
        words = page_info["text"].split()

        if not words:
            continue

        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text_str = " ".join(chunk_words)

            # Only keep chunks with meaningful content (>10 words)
            if len(chunk_words) > 10:
                chunks.append(
                    {
                        "text": chunk_text_str,
                        "page": page_number,
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1

            # Advance the window; stop if we've consumed all words
            if end >= len(words):
                break
            start = end - overlap

    return chunks
