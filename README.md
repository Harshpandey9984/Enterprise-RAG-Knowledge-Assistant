# Enterprise RAG Knowledge Assistant

[![CI](https://github.com/Harshpandey9984/Enterprise-RAG-Knowledge-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Harshpandey9984/Enterprise-RAG-Knowledge-Assistant/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW-336791.svg)
![Redis](https://img.shields.io/badge/Redis-Corpus--Versioned%20Cache-DC382D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A production-grade **Enterprise Retrieval-Augmented Generation (RAG)** service built with **FastAPI**, **PostgreSQL + pgvector (HNSW)**, **PostgreSQL Full-Text Search (GIN)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Reranking**, **Anthropic Claude API**, **Redis corpus-version caching**, **SSE streaming**, **prompt-injection & PII guardrails**, and a **4-mode evaluation harness**.

---

## System Architecture

```mermaid
flowchart LR
    U[User / Client UI] -->|POST /api/v1/documents| ING[Ingestion Pipeline]
    ING -->|PDF / TXT / MD Parser + Chunker| EMB[Sentence-Transformers<br/>BAAI/bge-small-en-v1.5]
    EMB --> DB[(PostgreSQL + pgvector<br/>HNSW + GIN tsvector)]
    ING -->|Atomic INCR| CV[(Redis<br/>rag:corpus_version)]

    U -->|POST /api/v1/query or /stream| GRD[Input Guardrails<br/>Injection Filter + PII Redactor]
    GRD --> CACHE{Redis Cache Hit?<br/>key = corpus_version + query}
    CACHE -->|Hit| SSE[JSON / SSE Response]
    CACHE -->|Miss| RET[Hybrid Retrieval]

    RET -->|Top-20 Cosine| DB
    RET -->|Top-20 websearch_to_tsquery| DB
    DB --> RRF[Reciprocal Rank Fusion<br/>k=60, top-20]
    RRF --> RERANK[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2 -> top-5]
    RERANK --> GATE{Top Score >= Threshold?}
    GATE -->|No| IDK["I don't know" Fallback]
    GATE -->|Yes| CTX[Context Guardrails<br/>Sanitize + PII Scrub]
    CTX --> LLM[Claude API / Extractive Fallback<br/>Citation-Required Prompt]
    LLM --> VER[Citation Verifier<br/>Inline [1]..[5] Grounding]
    VER --> SSE
    IDK --> SSE
```

---

## Core Engineering Capabilities

- **Hybrid Search + Multi-Stage Reranking**
  - **Dense Semantic Search**: `pgvector` HNSW index (`m=16`, `ef_construction=64`, `hnsw.ef_search=64`, cosine distance) over 384-dim `BAAI/bge-small-en-v1.5` embeddings.
  - **Lexical Full-Text Search**: PostgreSQL persisted `TSVECTOR` column with a `GIN` index queried via `websearch_to_tsquery('english', ...)` and ranked by `ts_rank_cd`.
  - **Reciprocal Rank Fusion (RRF)**: Merges vector and FTS candidate sets (`rrf_k = 60`) into the top 20 candidates.
  - **Cross-Encoder Reranking**: Reranks the top 20 RRF candidates down to the best 5 using `cross-encoder/ms-marco-MiniLM-L-6-v2` (`app/retrieval/reranker.py`).
- **Grounded Generation & Citation Verification**
  - Enforces a strict citation-required system prompt (`app/generation/prompts.py`) requiring inline `[1]`, `[2]` references mapped to source filename, page number, score, and excerpt.
  - Automatically returns an explicit **"I don't know"** fallback (`grounded: false`) when no retrieved chunk clears `MIN_RELEVANCE_SCORE` or when context is insufficient.
  - Strips out-of-range fabricated citation tags via `verify_citations()` (`app/generation/citations.py`).
- **Defense-in-Depth Guardrails**
  - **Prompt-Injection Filtering** (`app/guardrails/injection.py`): Blocks direct instruction overrides, system prompt exfiltration, role hijacks, and delimiter spoofing on queries (`HTTP 400`), and neutralizes indirect injection patterns inside retrieved chunks before prompt assembly.
  - **PII & Secret Redaction** (`app/guardrails/pii.py`): Masks emails, phone numbers, SSNs, Luhn-validated credit card numbers, IPv4 addresses, and API tokens (`sk-ant-...`, `sk-...`, `AKIA...`, `ghp_...`) prior to external LLM calls.
- **O(1) Redis Cache Invalidation**
  - Cache keys include `rag:v{corpus_version}:q:{sha256}` (`app/cache/redis_cache.py`).
  - Document ingestion (with SHA-256 deduplication) and deletion execute an atomic `INCR` on `rag:corpus_version`, invalidating stale cached responses in O(1) without blocking `SCAN`/`DEL`.
- **SSE Streaming & Interactive Playground**
  - `POST /api/v1/query/stream` streams Server-Sent Events (`metadata`, `token`, `done`, `error`) with `X-Accel-Buffering: no`.
  - Built-in web UI served at `/` (`app/static/index.html`) for uploading documents, toggling retrieval modes, and inspecting streamed answers with source citations.

---

## 4-Mode Evaluation Harness

Run the built-in evaluation benchmark across all 4 retrieval stages (`vector`, `fts`, `hybrid_rrf`, `hybrid_rerank`), plus unanswerable fallback and prompt-injection safety checks:

```bash
python -m scripts.run_eval --backend offline
```

### Observed Offline Baseline Results (`eval_reports/baseline_report.md`)

- **Corpus**: 6 enterprise policy/runbook documents, 14 chunks
- **Answerable Queries**: 16
- **Unanswerable Fallback Accuracy**: `1.0` (3/3 correctly triggered `"I don't know"`)
- **Prompt-Injection Block Rate**: `1.0` (2/2 attacks blocked)

| Retrieval Mode | Hit@1 | Hit@3 | Hit@5 | MRR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `vector` | 0.8125 | 0.9375 | 1.0000 | 0.8875 | 0.486 | 0.661 |
| `fts` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.049 | 0.071 |
| `hybrid_rrf` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.787 | 2.047 |
| `hybrid_rerank` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.773 | 1.029 |

To run the benchmark using live Hugging Face `Sentence-Transformers` + `CrossEncoder` models:

```bash
python -m scripts.run_eval --backend models
```

---

## Quickstart

### 1. Docker Compose (PostgreSQL pgvector + Redis + FastAPI)

```bash
cp .env.example .env
# Optional: set ANTHROPIC_API_KEY in .env (if omitted, local ExtractiveFallbackLLM is used)
docker compose up --build -d
```

Once running:
- Interactive Playground UI: `http://localhost:8000/`
- Swagger / OpenAPI Docs: `http://localhost:8000/docs`
- Seed sample documents: `python -m scripts.seed_sample_docs --base-url http://localhost:8000`

### 2. Deploy to Render (1-Click Blueprint)

This repository includes a [`render.yaml`](render.yaml) Blueprint provisioning:
- **Docker Web Service** (`enterprise-rag-assistant`) with `/health` check and dynamic `$PORT` binding
- **Render Postgres 16** (`enterprise-rag-db`) with `pgvector` enabled automatically on startup
- **Render Key Value / Redis** (`enterprise-rag-cache`) for corpus-versioned caching

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Harshpandey9984/Enterprise-RAG-Knowledge-Assistant)

> **Note on Render Plans**: The default Blueprint uses `plan: free` with `EMBEDDING_BACKEND=hash` and `RERANKER_BACKEND=lexical` so the service fits within Render's 512 MB Free tier RAM. On a `standard` (`>= 2 GB RAM`) instance, set `EMBEDDING_BACKEND=sentence_transformers` and `RERANKER_BACKEND=cross_encoder` in the Render Environment tab, and optionally add your `ANTHROPIC_API_KEY`.

### 3. Local Development & Testing

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

ruff check app tests scripts
pytest -v
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (verifies PostgreSQL + Redis + indexed chunk count) |
| `GET` | `/metrics` | Corpus version, document/chunk counts, active backends |
| `POST` | `/api/v1/documents` | Upload PDF, TXT, or Markdown (`SHA-256` deduplicated, bumps corpus version) |
| `GET` | `/api/v1/documents` | List indexed documents and current corpus version |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document and cascade chunks; bumps corpus version |
| `POST` | `/api/v1/query` | Run RAG query with `mode` in `{vector, fts, hybrid_rrf, hybrid_rerank}` |
| `POST` | `/api/v1/query/stream` | Stream RAG response over SSE (`metadata`, `token`, `done`, `error`) |
| `POST` | `/api/v1/eval/run` | Execute 4-mode evaluation harness and return metrics JSON |

### Example Request (`POST /api/v1/query`)

```json
{
  "question": "What HNSW index parameters does pgvector use in production?",
  "mode": "hybrid_rerank",
  "top_k": 5,
  "use_cache": true
}
```

---

## Project Structure

```text
.
├── app/
│   ├── api/routes/          # FastAPI endpoints (documents, query, eval, health/metrics)
│   ├── cache/               # Redis corpus-versioned cache backend
│   ├── core/                # Pydantic settings, structured JSON logging, domain exceptions
│   ├── db/                  # SQLAlchemy pgvector HNSW + GIN FTS models & repositories
│   ├── eval/                # 4-mode evaluation dataset, Hit@k/MRR/percentile metrics, runner
│   ├── generation/          # Citation-required prompts, verifier, Claude API & fallback LLM
│   ├── guardrails/          # Prompt-injection detector/sanitizer & Luhn-aware PII redactor
│   ├── ingestion/           # PDF/TXT/MD parser, sentence-aware overlap chunker, service
│   ├── retrieval/           # Embeddings, RRF fusion, Cross-Encoder reranker, retrieval service
│   ├── schemas/             # Pydantic v2 request/response contracts
│   ├── services/            # End-to-end RagService & SSE stream formatting
│   ├── static/              # Built-in interactive web playground
│   └── main.py              # App factory, lifespan, middleware, exception handlers
├── eval_reports/            # Tracked baseline evaluation reports
├── scripts/                 # CLI runners for evaluation & document seeding
├── tests/                   # 16 automated unit & integration tests
├── .github/workflows/ci.yml # GitHub Actions CI (Ruff + Pytest + 4-mode eval)
├── Dockerfile               # Multi-stage non-root production container
└── docker-compose.yml       # pgvector (pg16) + Redis 7 + FastAPI stack
```
