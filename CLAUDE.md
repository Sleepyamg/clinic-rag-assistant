# CLAUDE.md — Clinic RAG Assistant

Local RAG app: React frontend → FastAPI backend → Ollama (chat, GPU) + ml service (embeddings/reranker, CPU) + Postgres/pgvector. Monitoring (Prometheus, Grafana, exporters) is behind the compose profile `monitoring`. Full details in README.md.

## Target machine
- Windows 10/11, Docker Desktop with the WSL 2 backend
- Ryzen 7 5800H, RTX 3050 Laptop **4 GB VRAM**, 16 GB RAM
- Shell is usually PowerShell. Use `copy` instead of `cp`, or run commands inside WSL

## Bring-up order (verify each step before the next)
1. `docker version` and `docker compose version` work.
2. GPU visible to Docker: `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
   - If this fails: the NVIDIA driver or WSL GPU support is missing. Stop and tell the user. Do not "fix" this by removing the GPU blocks from docker-compose.yml unless the user agrees to CPU-only mode.
3. WSL memory: check `%UserProfile%\.wslconfig`. It needs `memory=12GB` (the ml container alone uses ~5 GB). If it's missing, show the user the content and ask before creating or changing it, because it affects their whole machine and needs `wsl --shutdown`.
4. `.env`: copy from `.env.example` if it doesn't exist. Ask the user before changing `POSTGRES_PASSWORD`; never print secrets.
5. `docker compose up -d --build`. The first run downloads ~7 GB (chat model ~2.5 GB, embedding + reranker ~4.5 GB) and can take a long time.
   - Watch `docker compose logs -f ollama-pull ml`. `backend` waits until `ml` is healthy.
6. Index the demo documents: `docker compose exec backend python -m app.seed /data/clinic` (expect 9 files, about 65 chunks).
7. Check the model is fully on the GPU: `docker compose exec ollama ollama ps` should show `100% GPU`. If it shows a CPU/GPU split, set `CONTEXT_WINDOW=6144` in `.env` and run `docker compose up -d`.
8. Smoke test: open http://localhost:3000 and ask "What are the opening hours on Friday?" (expected: 2:00 PM to 8:00 PM, with a citation).
9. Evaluation: `python eval/run_eval.py` (stdlib only, hits http://localhost:8000). Report the summary.
10. Optional monitoring: `docker compose --profile monitoring up -d` → Grafana at http://localhost:3001.

## Rules
- Report real command output; don't claim a step worked without checking it.
- Don't run `docker compose down -v` (it deletes the models and the index) unless the user asks.
- Keep changes minimal and explain any file you edit. Code was written without being run, so fix real errors at their source rather than working around them.
- Never commit `.env`.

## Known gotchas
- cAdvisor on Docker Desktop may show container IDs instead of names; this is cosmetic.
- `gpu-exporter` needs working GPU support (step 2).
- sentence-transformers versions differ on whether reranker scores are logits; `ml/app.py` normalizes to 0..1.
- Ollama model tag: `qwen3:4b-instruct-2507-q4_K_M`.
