"""
generator.py — Send context + question to Groq API for fast LLM inference.

Uses llama3-8b-8192 via OpenAI-compatible Groq endpoint.
API key is read from the GROQ_API_KEY environment variable (loaded from .env).
Includes strict prompt engineering to prevent hallucinations and require citations.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Load environment variables from .env
# ---------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_ID = "llama-3.1-8b-instant"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Maximum characters of context to send (prevents token overflow)
MAX_CONTEXT_CHARS = 3000

# ---------------------------------------------------------------------------
# Lazy-loaded Groq client
# ---------------------------------------------------------------------------
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Return the Groq-compatible OpenAI client, creating it only once."""
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set. "
                "Create a .env file with GROQ_API_KEY=gsk_your_key_here"
            )
        _client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)
    return _client


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise research assistant. "
    "Answer the user's question using ONLY the provided context.\n\n"
    "RULES:\n"
    "1. Use ONLY information from the CONTEXT below. Do NOT use prior knowledge.\n"
    "2. Cite sources with [Page X] after each claim.\n"
    '3. If the answer is not in the context, respond exactly: "Not found in document."\n'
    "4. Do NOT hallucinate or speculate.\n"
    "5. Be concise and direct.\n"
)


def _build_user_prompt(query: str, context_chunks: list[dict]) -> str:
    """Build the user message with context blocks and the question.

    Context is truncated to MAX_CONTEXT_CHARS to stay within token limits.
    """
    context_parts: list[str] = []
    total_len = 0

    for chunk in context_chunks:
        page = chunk.get("page", "?")
        text = chunk.get("text", "")

        remaining = MAX_CONTEXT_CHARS - total_len
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = text[:remaining] + "..."

        context_parts.append(f"[Page {page}]:\n{text}")
        total_len += len(text)

    context_str = "\n\n---\n\n".join(context_parts)

    return (
        f"Context:\n{context_str}\n\n"
        f"Question:\n{query}\n\n"
        f"Answer:\n"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_answer(
    query: str,
    context_chunks: list[dict],
) -> str:
    """Generate an answer using the Groq API (OpenAI-compatible).

    Args:
        query:          The user's question.
        context_chunks: Retrieved chunks (each with "text" and "page" keys).

    Returns:
        The model's generated response text.

    Raises:
        RuntimeError: If the API key is missing or the API call fails.
    """
    user_prompt = _build_user_prompt(query, context_chunks)

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=300,
        )
        answer = response.choices[0].message.content
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Groq API error: {e}\n"
            "Check your GROQ_API_KEY and internet connection."
        )

    return answer.strip() if answer else "No response received from model."
