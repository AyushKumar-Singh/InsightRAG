# 📚 InsightRAG — AI-Powered PDF Research Assistant

A production-quality research assistant that lets you upload a PDF and ask questions. Answers are generated using **Retrieval Augmented Generation (RAG)** with page-level citations — powered by Groq's lightning-fast inference API.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **PDF Upload** — Drag-and-drop any PDF (handles 800+ page books)
- **Smart Chunking** — Overlapping word-level chunks for better retrieval
- **Semantic Search** — FAISS vector similarity with `all-MiniLM-L6-v2` embeddings
- **Fast LLM** — Answers via Groq API (`llama-3.1-8b-instant`)
- **OCR Fallback** — Automatically detects scanned PDFs and runs Tesseract OCR
- **Citations** — Every answer cites the exact page numbers used
- **Session Caching** — Avoids re-embedding the same PDF twice

---

## 📋 Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| LLM | Groq API (llama-3.1-8b-instant) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS (flat L2 index) |
| PDF Parsing | PyMuPDF + Tesseract OCR fallback |
| Language | Python 3.10+ |

---

## 🚀 Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/your-username/InsightRAG.git
cd InsightRAG

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your Groq API key

# 5. Launch the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 📁 Project Structure

```
InsightRAG/
├── app.py                  # Streamlit UI — upload, chat, citations
├── requirements.txt        # Python dependencies
├── Packages                # Apt dependencies for Render (Tesseract)
├── .env.example            # Environment variable template
├── LICENSE                 # MIT License
├── README.md
├── services/
│   ├── __init__.py
│   ├── ingest.py           # PDF text extraction (PyMuPDF + OCR)
│   ├── embeddings.py       # Sentence-transformers + FAISS index
│   ├── retriever.py        # Semantic similarity search
│   └── generator.py        # Groq LLM prompt + API call
└── utils/
    ├── __init__.py
    └── chunking.py         # Overlapping text chunking
```

---

## 🔧 Configuration

| Setting | Default | How to Change |
|---------|---------|---------------|
| LLM Model | `llama-3.1-8b-instant` | Edit `MODEL_ID` in `services/generator.py` |
| Chunk Size | 600 words | Edit `chunk_size` in `utils/chunking.py` |
| Chunk Overlap | 100 words | Edit `overlap` in `utils/chunking.py` |
| Top-K Results | 2 | Edit `k` in the `retrieve()` call in `app.py` |
| Temperature | 0.2 | Edit in `services/generator.py` |
| Max Context | 3000 chars | Edit `MAX_CONTEXT_CHARS` in `services/generator.py` |

---

## 🛠️ How It Works

```
PDF Upload → Extract Text → Chunk → Embed → FAISS Index
                                                  ↓
User Question → Embed Query → Search Index → Top-K Chunks
                                                  ↓
                              Build Prompt → Groq LLM → Cited Answer
```

1. **Ingest** — PyMuPDF extracts text page-by-page (with Tesseract OCR fallback)
2. **Chunk** — Text is split into ~600-word overlapping segments
3. **Embed** — Each chunk is encoded with `all-MiniLM-L6-v2`
4. **Index** — Vectors are stored in a FAISS flat L2 index
5. **Retrieve** — User query is embedded and matched against chunks
6. **Generate** — Top chunks + question are sent to Groq with a strict system prompt that forbids hallucination and requires `[Page X]` citations

---

## ☁️ Deploy on Render

### Prerequisites

- A [Render](https://render.com) account
- A [Groq API key](https://console.groq.com) (free tier available)

### Steps

1. **Push to GitHub** — Push your repository (make sure `.env` is in `.gitignore`)

2. **Create a new Web Service on Render**
   - Connect your GitHub repo
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

3. **Add Environment Variables** in Render dashboard:
   | Variable | Value |
   |----------|-------|
   | `GROQ_API_KEY` | `gsk_your_key_here` |
   | `PYTHON_VERSION` | `3.11.6` |

4. **Enable Apt Packages** — The `Packages` file in the repo root tells Render to install `tesseract-ocr` automatically for OCR support.

5. **Deploy** — Render will install dependencies & start the app. Your app will be live at `https://your-app.onrender.com`.

> **Note**: The free Render tier spins down after inactivity. First request after idle may take ~30 seconds.

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ | API key from [console.groq.com](https://console.groq.com) |
| `TESSERACT_CMD` | ❌ | Custom path to Tesseract binary (auto-detected by default) |
| `PORT` | ❌ | Server port (set automatically by Render) |

---

## 📄 License

[MIT](LICENSE) — use freely for personal or commercial projects.
