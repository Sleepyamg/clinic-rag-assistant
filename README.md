# Clinic RAG Assistant

A bilingual (Arabic / English) question-answering assistant for a clinic, built with **retrieval-augmented generation (RAG)** that runs **entirely on a laptop**: a 4B chat model on the GPU, embeddings and a reranker on the CPU, Postgres + pgvector for search, and Prometheus + Grafana monitoring.

The demo data is **Nile Care Clinic**, a fictional clinic: doctors, schedules, prices, insurance, booking rules, test preparation and a demo week of free / booked appointment slots. You can upload any PDF / DOCX / Markdown / TXT document and ask questions about it.

It understands **Egyptian Arabic** as well as Modern Standard Arabic and English: "الكشف عند دكتور الجلدية بكام؟" or "فيه مواعيد فاضية يوم الحد؟" find the same documents as their formal equivalents.

> The assistant handles **administrative questions only** and refuses medical advice (diagnosis, medicines, doses), pointing users to the right doctor instead.

### Results (measured on the target laptop)

| | |
|---|---|
| Answer accuracy (29 eval questions: EN, AR, Egyptian Arabic, availability, out-of-scope, medical traps) | **27 / 29 (93%)** |
| Retrieval hit rate (right document cited) | **92%** |
| Average answer time | **12.8 s** (p95 23.8 s) |
| Generation speed | **~50–55 tokens/s**, model 100% on a 4 GB RTX 3050 |

Details and the two misses are under [Evaluate](#6-evaluate).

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

1. **Build the search query.** Short follow-ups ("and how much is it?") get the previous question prepended. Egyptian Arabic gets its Modern Standard Arabic equivalents appended (الحد → الأحد, بكام → كم سعر, فاضي → متاح), and leading fillers such as "طب" (which search would read as "medicine") are dropped. See `dialect.py`.
2. **Embed** the query with `bge-m3` (multilingual, 1024-dim).
3. **Hybrid search** in Postgres: vector similarity (pgvector HNSW, top 20) **+** keyword full-text search (top 20). Arabic text is normalized first (أ/إ/آ → ا, ة → ه, diacritics removed), so spelling variants still match.
4. **Fuse** both lists with Reciprocal Rank Fusion and keep the top 15.
5. **Rerank** with the `bge-reranker-v2-m3` cross-encoder, which reads question and chunk *together* and is much more accurate than vector similarity alone.
6. **Threshold:** if even the best chunk scores below `RERANK_MIN_SCORE`, try again: first with the question on its own (the patient may have changed topic), then, for Arabic only, with an LLM rewrite of the question into one clear MSA question. If nothing passes, reply "not in the documents" **without calling the LLM for an answer**. This avoids hallucinations, and the extra searches only run on misses.
7. **Budget the prompt** to fit the context window (see below), then **stream** the answer with numbered citations `[1]`, `[2]`. The prompt includes today's date (Cairo time), so "today" / "tomorrow" (النهارده، بكره) work.
8. **Log** the question, sources, latency and token counts in Postgres; the user can rate the answer 👍/👎.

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
| Reranker on CPU | The biggest cost: even "not found" replies, which skip the LLM, took ~8–10 s on a Ryzen 7 5800H | Rerank 15 candidates, not 50; latency per stage is on the dashboard. A GPU with room for the reranker would cut this most |
| One GPU | ~1–2 concurrent users | `OLLAMA_NUM_PARALLEL=1`; fine for a demo |
| Arabic quality | Good, occasionally mixes languages or misspells a word | Prompt rule: reply in the question's language |
| Egyptian Arabic | The embedder and reranker match dialect words poorly | Dialect → MSA hints on every query, plus an LLM rewrite when nothing is found (adds ~10–15 s, only on misses) |
| Small model + neighbouring lines | It can attach a nearby fact to the wrong subject (e.g. Ramadan clinic hours to the lab) | Keep documents explicit; one fact per line |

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
4. **Set WSL's memory.** Docker runs inside WSL, which by default may use up to half your RAM. Create `C:\Users\<you>\.wslconfig` and size it for where the chat model runs (see step 2):
   ```ini
   [wsl2]
   memory=6GB      # Option B (Ollama on Windows). Use 12GB for Option A on a 32 GB machine
   processors=12
   swap=8GB
   ```
   Then run `wsl --shutdown` and restart Docker Desktop. On a 16 GB laptop, 12 GB for WSL left Windows with too little memory and the machine slowed to a crawl.

### 2. Choose where the chat model runs

**Option A: everything in Docker** (simplest, best on Linux or a desktop with plenty of RAM)

```bash
cp .env.example .env            # PowerShell: copy .env.example .env
docker compose up -d --build
```

The first start downloads ~2.5 GB (chat model) + ~4.5 GB (embedding + reranker models). Follow the progress with `docker compose logs -f ollama-pull ml`. The backend starts once the `ml` service reports healthy. Check `docker compose exec ollama ollama ps` shows **100% GPU**.

**Option B: Ollama on Windows** (recommended on a 16 GB / 4 GB VRAM laptop)

On the target laptop, the containerized Ollama (0.40.19) found the RTX 3050 but its GPU-discovery check exceeded a fixed 30 s timeout under Docker Desktop / WSL 2, so it silently fell back to the CPU and answers timed out. Ollama for Windows uses the GPU directly and keeps the model's memory out of WSL.

1. Install [Ollama for Windows](https://ollama.com/download), then set these user environment variables and reopen Ollama:
   ```powershell
   setx OLLAMA_MODELS "D:\ollama-models"      # optional: keep models off a full C: drive
   setx OLLAMA_FLASH_ATTENTION 1
   setx OLLAMA_KV_CACHE_TYPE q8_0
   setx OLLAMA_NUM_PARALLEL 1
   setx OLLAMA_MAX_LOADED_MODELS 1
   ```
2. Download the model and create the all-on-GPU variant:
   ```powershell
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ollama create clinic-qwen3 -f ollama/Modelfile.clinic-qwen3
   ```
3. In `.env`:
   ```
   LLM_BASE_URL=http://host.docker.internal:11434
   LLM_MODEL=clinic-qwen3
   CONTEXT_WINDOW=6144
   ```
4. Start everything **except** the Ollama container:
   ```powershell
   docker compose up -d --build --no-deps db ml backend frontend
   ```
5. Check `ollama ps` shows **100% GPU** after the first question.

Measured with a ~2,100-token prompt: the default placement put 82% on the GPU (~32 tok/s); `clinic-qwen3` runs 100% on the GPU at ~50 tok/s using ~3.2 GB VRAM. Close games and other GPU-heavy apps while it runs.

### 3. Load the clinic documents

```bash
docker compose exec backend python -m app.seed /data/clinic
```

In **Git Bash**, prefix it with `MSYS_NO_PATHCONV=1`; otherwise Git Bash rewrites `/data/clinic` into a Windows path and nothing is found. Re-running the seed skips unchanged files and **replaces** files whose content changed (matched by filename), so edited documents never leave outdated copies behind.

### 4. Use it

- App: **http://localhost:3000**
- API docs: http://localhost:8000/docs
- If `ollama ps` shows a CPU/GPU split, lower `CONTEXT_WINDOW` (8192 → 6144 → 4096) in `.env` and restart the backend.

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

This runs 29 questions (English, Modern Standard and Egyptian Arabic, appointment availability, out-of-scope, and medical-advice traps) and reports answer accuracy, retrieval hit rate and latency. Results are saved to `eval/results.json`. Re-run it after every change to chunking, retrieval settings or the prompt, so you **measure** improvements instead of guessing.

Latest run (Option B setup, RTX 3050 Laptop 4 GB, Ryzen 7 5800H):

| Group | Passed |
|---|---|
| English (15) | 14 |
| Modern Standard Arabic (4) | 4 |
| Egyptian Arabic (4) | 3 |
| Availability (2) | 2 |
| Out-of-scope + medical refusals (4) | 4 |
| **Total** | **27 / 29 (93%)**, retrieval hit rate 92%, 12.8 s average |

The two misses and what was learned:
- **"المعمل شغال امتى؟"** (when is the lab open?): the Arabic hours said "sample collection" and never "the lab". Fixed in the document afterwards; the question now passes 3/3.
- **"Who is the pediatrician and which days does she work?"**: the right section ranks first but scores 0.108, under the 0.15 threshold. Still open: lowering `RERANK_MIN_SCORE` to 0.10 would likely fix it but needs a full re-run to check out-of-scope questions stay unanswered.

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

If 16 GB of RAM feels tight, run without monitoring, close browsers and game launchers, or switch the reranker to a smaller multilingual model.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Answers time out; `ollama ps` shows CPU | Containerized Ollama's GPU check timed out (logs: `GPU discovery watchdog timed out`) | Use Option B (Ollama on Windows) |
| Docker Desktop: *"initializing Inference manager … remove …/run/dockerInference: The file cannot be accessed by the system"* (or the same for `docker-secrets-engine/engine.sock`) | Seen on Docker Desktop 4.80: socket files left behind after Docker stopped | Click **Quit** (never *Reset to factory defaults*, which deletes images, volumes and models). Then rename `%LOCALAPPDATA%\Docker\run` and `%LOCALAPPDATA%\docker-secrets-engine` and start Docker again |
| Laptop very slow while the app runs | WSL keeps up to its `memory=` limit as file cache | Lower `memory=` in `.wslconfig`; close other apps; stop the stack with `docker compose stop` and `wsl --shutdown` when done |
| Seed says *"No supported files found in C:/Program Files/Git/data/clinic"* | Git Bash path conversion | `MSYS_NO_PATHCONV=1 docker compose exec backend python -m app.seed /data/clinic` |
| A dialect question says "not in the documents" | The documents use a different word than the patient (e.g. "sample collection" vs "the lab") | Add the patient's word to the document, or a mapping to `EGYPTIAN_TO_MSA` in `dialect.py` |
| Blank page in the browser | Fixed: the auto-scroll effect returned a Promise in newer Chromium | Rebuild the frontend |

## Development without Docker for the frontend

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173, proxies /api to localhost:8000
```

## Project structure

```
backend/app/
  main.py        API routes + the RAG pipeline (SSE streaming)
  retrieval.py   hybrid search, RRF fusion, reranking, threshold, query fallbacks
  dialect.py     Egyptian Arabic -> MSA hints for search
  prompts.py     system prompt (with today's date) + token-budgeted prompt builder
  ingest.py      PDF/DOCX/MD/TXT parsing and chunking; same filename replaces the old version
  llm.py         Ollama native + OpenAI-compatible streaming clients
  metrics.py     Prometheus metrics
  seed.py        bulk-index a folder
ml/app.py        embeddings + reranker service (CPU)
db/init.sql      schema: documents, chunks (vector + tsvector), queries
frontend/        React chat UI, document upload, citations, feedback
monitoring/      Prometheus config + alerts, Grafana provisioning + dashboard
data/clinic/     fictional clinic documents (EN + AR), incl. a demo availability week (5–11 Dec 2026)
eval/            evaluation questions + runner
ollama/          Modelfile for the all-on-GPU model variant (Option B)
```

## Common commands

```bash
docker compose ps                         # status
docker compose logs -f backend            # backend logs
docker compose exec ollama ollama ps      # is the model on the GPU? (Option A; Option B: `ollama ps`)
docker compose stop                       # stop the containers (data is kept)
docker compose down                       # stop and remove containers (data is kept in volumes)
docker compose down -v                    # stop and DELETE all data, models and the index
```

---

*All clinic data in this repository is fictional and for demonstration only.*
