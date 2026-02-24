"""
ingest.py — Extract text from a PDF file using PyMuPDF (fitz).

Supports two modes:
  1. Standard text extraction (for digital/text-based PDFs)
  2. OCR fallback via Tesseract (for scanned/image-only PDFs)

Auto-detection: If standard extraction yields fewer than MIN_CHARS_THRESHOLD
characters across all pages, the pipeline automatically switches to OCR.

Returns a list of page dicts: [{"page": 1, "text": "..."}, ...]
"""

from __future__ import annotations

import logging
import re

import os
import platform

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract

# Auto-detect Tesseract binary: env-var override → platform default
_tesseract_cmd = os.getenv("TESSERACT_CMD")
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
elif platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# If total extracted characters fall below this, treat the PDF as scanned.
MIN_CHARS_THRESHOLD = 500

# Default DPI for rendering PDF pages to images (higher = better OCR but slower)
OCR_DPI = 200

# Tesseract configuration string
TESSERACT_CONFIG = "--oem 3 --psm 6"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text_from_pdf(
    file_bytes: bytes,
    max_pages: int | None = None,
) -> tuple[list[dict], str]:
    """Extract text from a PDF, falling back to OCR for scanned documents.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.
        max_pages:  Optional page limit (useful for testing large books).

    Returns:
        A tuple of:
          - pages: list of {"page": int, "text": str} dicts
          - mode:  "standard" or "ocr" — indicates which pipeline was used

    Raises:
        RuntimeError: If neither standard extraction nor OCR yields text.
    """
    # --- Attempt standard extraction first ---
    pages = _extract_text_standard(file_bytes, max_pages)

    total_chars = sum(len(p["text"]) for p in pages)

    if total_chars >= MIN_CHARS_THRESHOLD:
        logger.info(
            "Standard extraction succeeded: %d pages, %d chars",
            len(pages), total_chars,
        )
        return pages, "standard"

    # --- Fallback to OCR ---
    logger.info(
        "Standard extraction yielded only %d chars (threshold=%d). "
        "Switching to OCR...",
        total_chars, MIN_CHARS_THRESHOLD,
    )
    pages = _extract_text_ocr(file_bytes, max_pages)

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < MIN_CHARS_THRESHOLD:
        raise RuntimeError(
            "Unable to extract readable text from document. "
            "Neither standard text extraction nor OCR produced usable content."
        )

    logger.info("OCR extraction succeeded: %d pages, %d chars", len(pages), total_chars)
    return pages, "ocr"


# ---------------------------------------------------------------------------
# Standard text extraction (digital PDFs)
# ---------------------------------------------------------------------------

def _extract_text_standard(
    file_bytes: bytes,
    max_pages: int | None = None,
) -> list[dict]:
    """Extract text page-by-page using PyMuPDF's built-in text engine."""
    pages: list[dict] = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")

    page_count = min(len(doc), max_pages) if max_pages else len(doc)

    for page_num in range(page_count):
        page = doc.load_page(page_num)
        text = page.get_text()

        if text.strip():
            pages.append({
                "page": page_num + 1,
                "text": _clean_text(text),
            })

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# OCR extraction (scanned / image-only PDFs)
# ---------------------------------------------------------------------------

def _extract_text_ocr(
    file_bytes: bytes,
    max_pages: int | None = None,
) -> list[dict]:
    """Render each PDF page to an image, preprocess, and run Tesseract OCR.

    Pages are processed sequentially to keep memory usage constant,
    even for 800+ page books.
    """
    pages: list[dict] = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")

    page_count = min(len(doc), max_pages) if max_pages else len(doc)

    for page_num in range(page_count):
        logger.info("OCR processing page %d / %d ...", page_num + 1, page_count)

        page = doc.load_page(page_num)

        # Render page to a pixmap (image) at the configured DPI
        zoom = OCR_DPI / 72  # 72 is the default PDF resolution
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        # Convert pixmap to a NumPy array (RGB → BGR for OpenCV)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3,
        )
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Preprocess for better OCR accuracy
        img = _preprocess_for_ocr(img)

        # Run Tesseract
        text = pytesseract.image_to_string(img, config=TESSERACT_CONFIG)

        # Free the pixmap immediately to reclaim memory
        del pix

        if text.strip():
            pages.append({
                "page": page_num + 1,
                "text": _clean_text(text),
            })

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# Image pre-processing helpers
# ---------------------------------------------------------------------------

def _preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """Apply light preprocessing to improve Tesseract accuracy.

    Pipeline:
      1. Convert to grayscale
      2. Adaptive thresholding (handles uneven lighting in scans)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Adaptive Gaussian threshold — works well for typical book scans
    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=15,
        C=8,
    )

    return binary


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Normalise whitespace and remove excessive blank lines."""
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of spaces/tabs (but not newlines) into a single space
    text = re.sub(r"[^\S\n]+", " ", text)
    return text.strip()
