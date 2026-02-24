"""
InsightRAG — Local Offline RAG Research Assistant
==================================================
Streamlit application that lets you upload a PDF, ask questions,
and receive cited answers powered by a local Ollama LLM.
"""

import hashlib

import streamlit as st

from services.ingest import extract_text_from_pdf
from services.embeddings import build_index
from services.retriever import retrieve
from services.generator import generate_answer
from utils.chunking import chunk_text

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="InsightRAG",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS for a polished look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Main header */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    /* Citation cards */
    .citation-card {
        background: #1e1e2e;
        border-left: 4px solid #667eea;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
        line-height: 1.5;
    }
    .citation-header {
        color: #667eea;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-success { background: #064e3b; color: #6ee7b7; }
    .badge-info    { background: #1e3a5f; color: #93c5fd; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "file_hash" not in st.session_state:
    st.session_state.file_hash = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------------------------------
# Sidebar — PDF upload & settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="main-header">📚 InsightRAG</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Local Offline Research Assistant</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    # PDF uploader
    st.subheader("📄 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload the document you want to ask questions about.",
    )

    if uploaded_file is not None:
        # Compute hash to detect duplicate uploads
        file_bytes = uploaded_file.read()
        current_hash = hashlib.md5(file_bytes).hexdigest()

        if current_hash != st.session_state.file_hash:
            with st.status("Processing PDF...", expanded=True) as status:
                # 1. Extract text (auto-detects standard vs OCR)
                st.write("📖 Extracting text from PDF...")
                try:
                    pages, extraction_mode = extract_text_from_pdf(file_bytes)
                except RuntimeError as e:
                    status.update(label="⚠️ No text found", state="error")
                    st.error(str(e))
                    pages = None

                if pages is not None:
                    if extraction_mode == "ocr":
                        st.write("🔍 Scanned PDF detected — ran OCR extraction")
                    else:
                        st.write("✅ Standard text extraction detected")
                    st.write(f"   → Extracted **{len(pages)}** pages with text")

                    # 2. Chunk
                    st.write("✂️ Splitting into chunks...")
                    chunks = chunk_text(pages)
                    st.write(f"   → Created **{len(chunks)}** chunks")

                    # 3. Embed + index
                    try:
                        st.write("🧠 Generating embeddings (this may take a moment)...")
                        index, chunks = build_index(chunks)
                        st.write(f"   → FAISS index ready ({index.ntotal} vectors)")

                        # 4. Store in session
                        st.session_state.faiss_index = index
                        st.session_state.chunks = chunks
                        st.session_state.file_hash = current_hash
                        st.session_state.chat_history = []

                        status.update(label="✅ PDF processed!", state="complete")
                    except ValueError as e:
                        status.update(label="⚠️ Embedding failed", state="error")
                        st.error(str(e))
        else:
            st.markdown(
                '<span class="status-badge badge-success">✅ Document loaded</span>',
                unsafe_allow_html=True,
            )

    # Document stats
    if st.session_state.faiss_index is not None:
        st.divider()
        st.markdown("**📊 Document Stats**")
        col1, col2 = st.columns(2)
        col1.metric("Chunks", len(st.session_state.chunks))
        col2.metric("Vectors", st.session_state.faiss_index.ntotal)

    st.divider()
    st.caption("Powered by HuggingFace · FAISS · sentence-transformers")

# ---------------------------------------------------------------------------
# Main area — Chat interface
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">💬 Ask Your Document</div>', unsafe_allow_html=True)

if st.session_state.faiss_index is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
else:
    # Display chat history
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])

            # Show citations in an expander
            with st.expander(f"📑 Sources ({len(entry['sources'])} chunks)", expanded=False):
                for src in entry["sources"]:
                    st.markdown(
                        f'<div class="citation-card">'
                        f'<div class="citation-header">📄 Page {src["page"]} · '
                        f'Chunk #{src["chunk_index"]} · Rank #{src["rank"]}</div>'
                        f'{src["text"][:500]}{"..." if len(src["text"]) > 500 else ""}'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # Chat input
    user_query = st.chat_input("Ask a question about your document...")

    if user_query:
        # Show user message immediately
        with st.chat_message("user"):
            st.write(user_query)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching document & generating answer..."):
                # Retrieve relevant chunks
                results = retrieve(
                    query=user_query,
                    index=st.session_state.faiss_index,
                    chunks=st.session_state.chunks,
                    k=2,
                )

                # Generate answer via Hugging Face
                try:
                    answer = generate_answer(
                        query=user_query,
                        context_chunks=results,
                    )
                except ConnectionError as e:
                    answer = f"⚠️ **Connection Error:** {e}"
                except RuntimeError as e:
                    answer = f"⚠️ **Model Error:** {e}"

            st.write(answer)

            # Show citations
            with st.expander(f"📑 Sources ({len(results)} chunks)", expanded=True):
                for src in results:
                    st.markdown(
                        f'<div class="citation-card">'
                        f'<div class="citation-header">📄 Page {src["page"]} · '
                        f'Chunk #{src["chunk_index"]} · Rank #{src["rank"]}</div>'
                        f'{src["text"][:500]}{"..." if len(src["text"]) > 500 else ""}'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        # Save to history
        st.session_state.chat_history.append(
            {
                "question": user_query,
                "answer": answer,
                "sources": results,
            }
        )
