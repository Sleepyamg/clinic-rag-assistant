# Clinic RAG Assistant

A bilingual (Arabic / English) question-answering assistant for a clinic, built with **retrieval-augmented generation (RAG)** that runs **entirely on a laptop**: a 4B chat model on the GPU, embeddings and a reranker on the CPU, Postgres + pgvector for search, and Prometheus + Grafana monitoring.

The demo data is **Nile Care Clinic**, a fictional clinic: doctors, schedules, prices, insurance, booking rules and test preparation. You can upload any PDF / DOCX / Markdown / TXT document and ask questions about it.

> The assistant handles **administrative questions only** and refuses medical advice (diagnosis, medicines, doses), pointing users to the right doctor instead.

---

## Architecture

```
                      ┌────────────────────┐
  browser ──▶ frontend│ React + nginx :3000│
                      └─────────┬──────────┘
                                │ /api (SSE streaming)
                      ┌─────────▼──────────┐      ┌────────────────────────────┐
                      │ backend (FastAPI)  │─────▶│ ollama  (GPU)              │
                      │  hybrid retrieval  │      │ qwen3:4b-instruct-2507 Q4  │
                      │  token budgeting   │      └────────────────────────────┘
                      │  /metrics          │      ┌────────────────────────────┐
                      │                    │─────▶│ ml  (CPU)                  │
                      │                    │      │ bge-m3 embeddings          │
                      │                    │      │ bge-reranker-v2-m3         │
                      │                    │      └────────────────────────────┘
                      │                    │      ┌────────────────────────────┐
                      │                    │─────▶│ db  Postgres 16 + pgvector │
                      └─────────┬──────────┘      └────────────────────────────┘
                                │ scraped by
          ┌─────────────────────▼───────────────────────────┐
          │ prometheus ──▶ grafana :3001                     │  (profile: monitoring)
          │ cadvisor · postgres-exporter · gpu-exporter      │
          └──────────────────────────────────────────────────┘
```

### How a question is answered

1. **Embed** the question with `bge-m3` (multilingual, 1024-dim).
2. **Hybrid search** in Postgres: vector similarity (pgvector HNSW, top 20) **+** keyword full-text search (top 20). Arabic text is normalized first (أ/إ/آ → ا, ة → ه, diacritics removed), so spelling variants still match.
3. **Fuse** both lists with Reciprocal Rank Fusion and keep the top 15.
4. **Rerank** with the `bge-reranker-v2-m3` cross-encoder, which reads question and chunk *together* and is much more accurate than vector similarity alone.
5. **Threshold:** if even the best chunk scores below `RERANK_MIN_SCORE`, reply "not in the documents" **without calling the LLM**. This avoids hallucinations and costs zero tokens.
6. **Budget the prompt** to fit the context window (see below), then **stream** the answer with numbered citations `[1]`, `[2]`.
7. **Log** the question, sources, latency and token counts in Postgres; the user can rate the answer 👍/👎.

---

## Why these models (hardware: Ryzen 7 5800H, RTX 3050 Laptop 4 GB, 16 GB RAM)

| Role | Model | Runs on | Memory |
|---|---|---|---|
| Chat | `qwen3:4b-instruct-2507-q4_K_M` | GPU | ~2.5 GB weights + ~0.6 GB KV cache |
| Embeddings | `BAAI/bge-m3` | CPU | ~2.3 GB RAM |
| Reranker | `BAAI/bge-reranker-v2-m3` | CPU | ~2.3 GB RAM |

- **The 4 GB of VRAM goes only to the chat model.** The embedder and reranker run on the 8-core CPU, which is fast enough for short queries and keeps the LLM fully on the GPU.
- **Qwen3-4B-Instruct-2507** is the non-thinking variant: no hidden reasoning tokens to pay for, and strong instruction following and Arabic for its size.
- **The KV cache is quantized** (`OLLAMA_KV_CACHE_TYPE=q8_0` + flash attention), which roughly halves the memory needed for the context. 8k tokens then fit in 4 GB alongside the weights.

### Token budget (8,192-token window)

| Part | Tokens (approx.) |
|---|---|
| System prompt (rules) | ~350 |
| Conversation history (last 6 messages, ≤ 25% of free space) | 0–1,500 |
| Retrieved chunks (up to 5 × ~400) | ~2,000 |
| Question | ~50–200 |
| **Reserved for the answer** | 1,024 |
| Safety margin | 512 |

`app/prompts.py` enforces this: system > question > best chunks > recent history > more chunks. The estimated split is exported as `rag_prompt_tokens_estimated{part=...}`, and the *real* token counts reported by the model are exported as `llm_tokens_total`, so you can compare them in Grafana.

### Known limits of running locally (and how the design handles them)

| Limit | Effect | Mitigation |
|---|---|---|
| 4B model | Weaker at multi-step reasoning or comparing many documents | Questions are document lookups; reranking gives it the right chunks |
| 8k context | ~5 chunks + short history per question | Small chunks, rolling history window, citation-stripped history |
| Reranker on CPU | +1–3 s per question | Rerank 15 candidates, not 50; latency per stage is on the dashboard |
| One GPU | ~1–2 concurrent users | `OLLAMA_NUM_PARALLEL=1`; fine for a demo |
| Arabic quality | Good, occasionally mixes languages | Prompt rule: reply in the question's language |

### Scaling up

- **8 GB VRAM:** `qwen3:8b` and a 16k context: better reasoning and Arabic.
- **12–16 GB VRAM:** 12–14B models, and the reranker on the GPU (much faster).
- **Cloud:** set `LLM_PROVIDER=openai` with any OpenAI-compatible endpoint; nothing else changes.
- **Production:** auth, rate limiting, a queue for ingestion, vLLM for batched serving, and the `queries` table as a source for new eval questions.

---

## Setup (Windows 10/11)

### 1. Prerequisites

1. Install **Docker Desktop** with the **WSL 2** backend.
2. Install the latest **NVIDIA driver** (GPU support for WSL 2 is included in the regular driver).
3. Check that Docker can see the GPU:
   ```powershell
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```
4. **Give WSL more memory.** By default it gets only half your RAM (8 GB), which is too little. Create `C:\Users\<you>\.wslconfig`:
   ```ini
   [wsl2]
   memory=12GB
   processors=12
   swap=8GB
   ```
   Then run `wsl --shutdown` and restart Docker Desktop.

### 2. Start

```bash
cp .env.example .env            # PowerShell: copy .env.example .env
docker compose up -d --build
```

The first start downloads ~2.5 GB (chat model) + ~4.5 GB (embedding + reranker models). Follow the progress with:

```bash
docker compose logs -f ollama-pull ml
```

The backend starts once the `ml` service reports healthy.

### 3. Load the clinic documents

```bash
docker compose exec backend python -m app.seed /data/clinic
```

### 4. Use it

- App: **http://localhost:3000**
- API docs: http://localhost:8000/docs
- Check that the model is fully on the GPU: `docker compose exec ollama ollama ps` should show **100% GPU**. If it shows a CPU/GPU split, lower `CONTEXT_WINDOW` to 6144 in `.env` and run `docker compose up -d`.

### 5. Monitoring

```bash
docker compose --profile monitoring up -d
```

- Grafana: **http://localhost:3001** (admin / the `GRAFANA_PASSWORD` in `.env`). The *Clinic RAG — Overview* dashboard is provisioned automatically.
- Prometheus: http://localhost:9090 (alerts are under *Alerts*).

Dashboard rows:
- **Overview:** questions/min, p95 latency, time to first token, no-answer rate, 👍 share, knowledge-base size.
- **RAG pipeline:** p95 latency per stage (embed / search / rerank / llm), retrieval quality (best rerank score), chunks per prompt, errors.
- **Model & tokens:** tokens in/out, generation speed (tok/s), prompt budget by part.
- **Infrastructure:** GPU VRAM / utilization / temperature, ml-service latency, container CPU and memory, HTTP routes, database size.

On Docker Desktop, cAdvisor may label some containers by ID instead of name, and `gpu-exporter` needs GPU support working (step 1.3). Remove that service if you don't have an NVIDIA GPU.

### 6. Evaluate

```bash
python eval/run_eval.py
```

This runs 23 questions (English, Arabic, out-of-scope, and medical-advice traps) and reports answer accuracy, retrieval hit rate and latency. Results are saved to `eval/results.json`. Re-run it after every change to chunking, retrieval settings or the prompt, so you **measure** improvements instead of guessing.

---

## Tuning knobs (`.env`)

| Variable | Default | Effect |
|---|---|---|
| `CONTEXT_WINDOW` | 8192 | Total tokens per call. Lower it if `ollama ps` shows CPU offload |
| `MAX_OUTPUT_TOKENS` | 1024 | Max answer length (reserved from the window) |
| `RERANK_CANDIDATES` | 15 | More = better recall, slower reranking on CPU |
| `TOP_K` | 5 | Max chunks given to the LLM |
| `RERANK_MIN_SCORE` | 0.15 | Higher = says "not found" more often, hallucinates less |
| `CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` | 1400 / 200 | Chunk size (~350–450 tokens) and overlap. Re-index after changing |
| `TORCH_THREADS` | 6 | CPU threads for the embedder/reranker |

If 16 GB of RAM feels tight, run without monitoring, or switch the reranker to a smaller multilingual model.

## Development without Docker for the frontend

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173, proxies /api to localhost:8000
```

## Project structure

```
backend/app/
  main.py        API routes + the RAG pipeline (SSE streaming)
  retrieval.py   hybrid search, RRF fusion, reranking, threshold
  prompts.py     system prompt + token-budgeted prompt builder
  ingest.py      PDF/DOCX/MD/TXT parsing and chunking
  llm.py         Ollama native + OpenAI-compatible streaming clients
  metrics.py     Prometheus metrics
  seed.py        bulk-index a folder
ml/app.py        embeddings + reranker service (CPU)
db/init.sql      schema: documents, chunks (vector + tsvector), queries
frontend/        React chat UI, document upload, citations, feedback
monitoring/      Prometheus config + alerts, Grafana provisioning + dashboard
data/clinic/     fictional clinic documents (EN + AR)
eval/            evaluation questions + runner
```

## Common commands

```bash
docker compose ps                         # status
docker compose logs -f backend            # backend logs
docker compose exec ollama ollama ps      # is the model on the GPU?
docker compose down                       # stop (data is kept in volumes)
docker compose down -v                    # stop and DELETE all data, models and the index
```

---

*All clinic data in this repository is fictional and for demonstration only.*
