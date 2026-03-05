# PharmaIntelligence 🔬

> *Because "ctrl+F in a PDF" is not a research strategy.*

An offline, evidence-backed document intelligence platform that turns a folder of PDFs, Word documents, and Markdown files into a queryable research assistant — no cloud, no subscriptions, no data leaving your machine.

---

## What It Does

You ask a question in plain English. The system:

1. Searches a local vector index of your documents for the most relevant passages
2. Feeds those passages as grounded evidence to a locally-running LLM
3. Returns a structured answer with citations, key findings, and direct links back to the source text

Every claim in the answer is traceable to an exact character range in a specific document. No hallucination-laundering.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Browser UI                           │
│   QueryBar · AnswerPanel · EvidencePanel · SourceViewer     │
└────────────────────────┬────────────────────────────────────┘
                         │  HTTP GET /ask  /documents  /health
┌────────────────────────▼────────────────────────────────────┐
│                   FastAPI REST Layer                         │
│                     api/app.py                              │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  ReasoningEngine                            │
│   reasoning/engine.py  ·  prompt.py  ·  llm.py             │
│        │                                                    │
│   RetrievalEngine  ──►  VectorIndex (FAISS / numpy)        │
│   retrieval/engine.py    indexing/index.py                  │
│        │                                                    │
│   Embedder (sentence-transformers, offline)                 │
│   indexing/embedder.py                                      │
└────────────────────────┬────────────────────────────────────┘
                         │  Ollama localhost:11434
                    Local LLM
               (mistral / llama3.2 / phi3 / …)
```

### Layer Breakdown

| Layer | Package | Responsibility |
|---|---|---|
| Ingestion | `pharma_intelligence/ingestion/` | Load → extract text → chunk |
| Indexing | `pharma_intelligence/indexing/` | Embed chunks → build FAISS index |
| Retrieval | `pharma_intelligence/retrieval/` | Embed query → vector search → rank |
| Reasoning | `pharma_intelligence/reasoning/` | Prompt construction → LLM → parse answer |
| API | `pharma_intelligence/api/` | FastAPI endpoints + static UI |
| UI | `ui/` | Vanilla JS research interface |

Each layer talks strictly downward. Nothing in `retrieval/` imports from `reasoning/`. Nothing in `indexing/` imports from `api/`. This makes the layers individually testable and replaceable.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python ≥ 3.11 | 3.12+ recommended; the codebase avoids all deprecated stdlib calls |
| [Ollama](https://ollama.com) | One-time install; provides the local LLM runtime |
| A GPU | Nice to have — everything runs fine on CPU, just slower |

---

## Installation

```powershell
# Clone / download the project, then:
cd PharmaIntelligence

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate   # macOS / Linux

# Install Python dependencies
pip install -r requirements.txt
```

First run will download the `all-MiniLM-L6-v2` sentence-transformer model (~22 MB) into the HuggingFace cache. All subsequent runs are fully offline.

---

## Quick Start

### Step 1 — Start Ollama and pull a model

```powershell
# In a dedicated terminal — keep it running
ollama serve
```

```powershell
# In another terminal — download whichever model you prefer
ollama pull mistral      # 4 GB · strong instruction following · recommended
ollama pull llama3.2     # 2 GB · fast · good general purpose
ollama pull phi3         # 2 GB · lightest · best for CPU-only machines
ollama pull gemma3:4b    # 3 GB · good reasoning · Google's Gemma family
```

### Step 2 — Add your documents

Drop PDF, DOCX, TXT, or Markdown files into `sample_docs/`. The repo ships with two sample pharmadocs so you can test immediately without your own data.

### Step 3 — Build the vector index

```powershell
python example_index.py
```

This ingests `sample_docs/`, embeds every chunk, builds a FAISS index, and persists it to `index_store/`. Run this again whenever you add or change documents.

### Step 4 — Start the server

```powershell
python run_server.py --model mistral
```

Your browser opens automatically at **http://127.0.0.1:8000**. If you want a different model, pass `--model llama3.2` (or any name shown by `ollama list`).

---

## Development Workflow

### Run only the ingestion pipeline (no embedding, no LLM)

```powershell
python example_ingest.py
```

Outputs a summary of every ingested document and the first chunk from each. Useful for verifying that a new document type is being extracted correctly.

### Run only the retrieval stage (no LLM)

```powershell
python example_retrieve.py
```

Runs several canned queries and prints the ranked evidence results. Useful for tuning `min_score_threshold` and `top_k` without waiting for LLM inference.

### Run the full RAG pipeline from the terminal

```powershell
python example_answer.py
```

Runs ingestion → retrieval → LLM inference end-to-end and pretty-prints the structured `AnswerResponse`. Includes an automatic offline fallback mode when Ollama is not running — it exercises the whole prompt/parse pipeline with a stub response so you can test answer parsing without a model.

### Run the test suite

```powershell
pytest tests/ -v
```

105 tests, no network calls, no LLM, no GPU required. The FAISS fallback (numpy inner product) is used automatically if `faiss-cpu` is installed; tests pass either way.

```powershell
# Run a specific module
pytest tests/test_chunker.py -v
pytest tests/test_api.py -v

# With coverage (install pytest-cov first)
pytest tests/ --cov=pharma_intelligence --cov-report=term-missing
```

---

## Configuration

All knobs live in typed dataclasses — no config files, no environment variables required for basic use.

| Class | Location | Controls |
|---|---|---|
| `ChunkConfig` | `ingestion/chunker.py` | `chunk_size`, `chunk_overlap` |
| `EmbedderConfig` | `indexing/embedder.py` | model name, batch size, normalisation, device |
| `LLMConfig` | `reasoning/llm.py` | Ollama model, temperature, `max_tokens`, timeout |
| `ReasoningConfig` | `reasoning/engine.py` | default `k`, `min_score_threshold`, nested LLM + embedder config |

The central `pharma_intelligence/config.py` re-exports all of the above for one-stop shopping.

**`run_server.py` CLI flags:**

```
--host       Bind address (default: 127.0.0.1)
--port       Port (default: 8000)
--model      Ollama model name (default: mistral)
--no-browser Don't auto-open the browser
--reload     Enable uvicorn hot-reload (dev only)
```

---

## REST API

The server exposes a small, read-only JSON API. Interactive docs are at **http://127.0.0.1:8000/api/docs**.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, model name, index size, Ollama availability |
| `GET` | `/ask?query=…&k=5` | Full RAG query → structured `AnswerResponse` |
| `GET` | `/documents` | List all indexed documents with chunk counts |
| `GET` | `/document?filename=…` | Full text of a document from `sample_docs/` |

### `/ask` response shape

```jsonc
{
  "query": "What adverse events occurred?",
  "answer_summary": "The trial reported nausea (15%) … [E1]",
  "key_findings": ["Finding with citation [E2].", "…"],
  "supporting_sources": [
    { "document_id": "…", "document_filename": "trial_report.txt", "chunk_count": 3 }
  ],
  "supporting_evidence": [
    {
      "chunk_id": "…",
      "document_filename": "trial_report.txt",
      "chunk_index": 4,
      "start_position": 3120,    // character offset into the raw document
      "end_position": 4050,
      "relevance_score": 0.8731, // cosine similarity
      "excerpt": "Adverse events included …"
    }
  ],
  "model_name": "mistral",
  "retrieval_count": 5,
  "generated_at": "2026-03-05T14:22:01.345678+00:00"
}
```

---

## Project Structure

```
PharmaIntelligence/
│
├── pharma_intelligence/          # Main Python package
│   ├── config.py                 # Central config hub (re-exports all dataclasses)
│   ├── ingestion/
│   │   ├── extractors.py         # PDF · DOCX · TXT · MD → plain text
│   │   ├── chunker.py            # Sliding-window character chunker
│   │   ├── ingestor.py           # Orchestrates extraction + chunking
│   │   └── models.py             # Document · DocumentChunk · DocumentMetadata
│   ├── indexing/
│   │   ├── embedder.py           # sentence-transformers wrapper (lazy load)
│   │   ├── index.py              # FAISS IndexFlatIP + numpy fallback
│   │   └── models.py             # IndexedChunk · VectorIndexEntry
│   ├── retrieval/
│   │   ├── engine.py             # Query embed → vector search → filter → rank
│   │   └── models.py             # RetrievalQuery · RetrievalResult
│   ├── reasoning/
│   │   ├── engine.py             # Full RAG orchestration + JSON parsing
│   │   ├── llm.py                # Ollama client wrapper (swappable)
│   │   ├── prompt.py             # System + user prompt construction
│   │   └── models.py             # EvidenceItem · SourceReference · AnswerResponse
│   └── api/
│       ├── app.py                # FastAPI app factory + all route handlers
│       └── schemas.py            # Pydantic request/response models
│
├── ui/                           # Vanilla JS single-page interface
│   ├── index.html
│   ├── css/main.css
│   └── js/
│       ├── app.js                # App controller — wires all components
│       ├── api.js                # Typed fetch wrapper for the REST API
│       └── components/
│           ├── QueryBar.js       # Search input + k selector
│           ├── AnswerPanel.js    # Summary + findings + sources
│           ├── EvidencePanel.js  # Clickable ranked evidence cards
│           ├── DocumentExplorer.js # Indexed document list
│           └── SourceViewer.js   # Full document text with highlight spans
│
├── tests/                        # pytest test suite (105 tests)
│   ├── conftest.py               # Shared fixtures
│   ├── test_chunker.py
│   ├── test_extractors.py
│   ├── test_ingestor.py
│   ├── test_index.py
│   ├── test_reasoning.py
│   └── test_api.py
│
├── sample_docs/                  # Drop your documents here
├── index_store/                  # Generated — FAISS index lives here
│   └── faiss.index
│
├── example_ingest.py             # Demo: ingestion only
├── example_index.py              # Demo: ingestion + embedding + indexing
├── example_retrieve.py           # Demo: retrieval only (no LLM)
├── example_answer.py             # Demo: full RAG pipeline
├── run_server.py                 # Start the API + UI server
├── requirements.txt
└── rag_behaviour_spec.md         # Behaviour spec for the RAG system
```

---

## Swapping Components

The architecture is designed so that each major component can be replaced without touching anything else.

**Different embedding model:**
```python
# In example_index.py or ReasoningConfig:
EmbedderConfig(model_name="BAAI/bge-large-en-v1.5")
```
Any `sentence-transformers`-compatible model works. Just rebuild the index after changing.

**Different LLM:**
Edit `reasoning/llm.py` — it's the only file that knows about Ollama. The `LLMClient.chat(messages)` interface is the only contract the rest of the codebase depends on.

**Different chunking strategy:**
Implement a new function with the same signature as `chunk_document(document, config)` in `ingestion/chunker.py` and update the import in `ingestor.py`. Sentence-aware, token-aware, or semantic chunkers all slot in cleanly.

**Approximate nearest-neighbour search at scale:**
Replace `IndexFlatIP` with `IndexHNSWFlat` or `IndexIVFFlat` in `indexing/index.py` — the rest of the index layer is unchanged.

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Status dot red: "Ollama not available" | Ollama server not running | `ollama serve` in a separate terminal |
| "Index files not found" on startup | Index not built yet | `python example_index.py` |
| Model returns only `{}` or bad JSON | Model ignoring JSON instructions | Try `mistral` or `llama3.2`; avoid very small models for structured output |
| Very slow inference | Large model on CPU | Try `phi3` or `gemma2:2b` for faster CPU inference |
| First run downloads model weights | One-time behaviour | sentence-transformers caches to `~/.cache/huggingface` |
| `faiss-cpu` install fails on Windows | Binary wheel mismatch | Try `pip install faiss-cpu --only-binary :all:` |
| Chunks seem too large / too small | Default 1000-char chunks | Pass `ChunkConfig(chunk_size=500, chunk_overlap=100)` to `example_index.py` |

---

## Behaviour Spec

For the full expected behaviour of the retrieval and reasoning pipeline — query interpretation, evidence aggregation, answer grounding, conflict resolution — see [`rag_behaviour_spec.md`](rag_behaviour_spec.md).

---

## Licence

Internal demonstration prototype. Not for production use without further security review.

---

*Built with sentence-transformers, FAISS, Ollama, FastAPI, and an unreasonable fondness for provenance tracking.*
