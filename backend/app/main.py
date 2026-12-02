import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from . import db
from .config import settings
from .ingest import SUPPORTED_EXTENSIONS, ingest_document
from .llm import LLMClient
from .metrics import (CHUNKS, CONTEXT_CHUNKS, DOCUMENTS, DOCUMENTS_INDEXED, ERRORS, FEEDBACK, NO_ANSWER,
                      PROMPT_TOKENS_ESTIMATED, REQUEST_LATENCY, REQUESTS, STAGE_LATENCY, TOKENS,
                      TOKENS_PER_SECOND, TTFT)
from .ml_client import MLClient
from .prompts import NO_ANSWER_TEXT, build_messages
from .dialect import search_query
from .retrieval import candidate_queries, retrieve
from .textutil import is_arabic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag")


class State:
    ml: MLClient
    llm: LLMClient


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.open_pool()
    state.ml = MLClient(settings.ml_url)
    state.llm = LLMClient()
    await refresh_gauges()
    log.info("Backend ready: provider=%s model=%s ctx=%d", settings.llm_provider, settings.llm_model,
             settings.context_window)
    yield
    await state.ml.aclose()
    await state.llm.aclose()
    await db.close_pool()


app = FastAPI(title="Clinic RAG API", lifespan=lifespan)
Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(app, endpoint="/metrics",
                                                                      include_in_schema=False)


# ---------------------------------------------------------------- models

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=50)


class FeedbackRequest(BaseModel):
    message_id: UUID
    vote: Literal["up", "down"]


# ---------------------------------------------------------------- helpers

async def refresh_gauges() -> None:
    try:
        async with db.get_pool().connection() as conn:
            cur = await conn.execute(
                "SELECT (SELECT count(*) FROM documents) AS docs, (SELECT count(*) FROM chunks) AS chunks")
            row = await cur.fetchone()
        DOCUMENTS.set(row["docs"])
        CHUNKS.set(row["chunks"])
    except Exception:
        log.exception("Could not refresh gauges")


async def log_query(question, answer, sources, answered, latency_ms, prompt_tokens, completion_tokens) -> str | None:
    try:
        async with db.get_pool().connection() as conn:
            cur = await conn.execute(
                "INSERT INTO queries (question, answer, sources, answered, latency_ms, prompt_tokens, completion_tokens) "
                "VALUES (%s, %s, %s::jsonb, %s, %s, %s, %s) RETURNING id",
                (question, answer, json.dumps(sources, ensure_ascii=False), answered, latency_ms,
                 prompt_tokens, completion_tokens),
            )
            return str((await cur.fetchone())["id"])
    except Exception:
        ERRORS.labels("db").inc()
        log.exception("Could not log query")
        return None


def source_payload(n: int, row: dict) -> dict:
    return {
        "n": n,
        "document_id": str(row["document_id"]),
        "filename": row["filename"],
        "title": row.get("title"),
        "section": row.get("section"),
        "page": row.get("page"),
        "score": round(row["score"], 3),
        "snippet": row["content"][:300],
    }


REWRITE_PROMPT = (
    "Rewrite the patient's last message as ONE short, standalone question in Modern Standard Arabic "
    "about the clinic. Use the earlier messages only to fill in what the last message refers to. "
    "Write day names in full (for example الأحد, not الحد). Do not answer it. "
    "Output only the rewritten question."
)


async def rewrite_question(question: str, history: list[dict]) -> str | None:
    """Turn a dialect or context-dependent question into a clear MSA search question (fallback only)."""
    earlier = [m["content"][:300] for m in history if m.get("role") == "user"][-2:]
    user = ("Earlier messages:\n" + "\n".join(f"- {m}" for m in earlier) + "\n\n" if earlier else "")
    user += f"Last message: {question}"
    parts: list[str] = []
    t = time.perf_counter()
    try:
        async for ev in state.llm.stream_chat([{"role": "system", "content": REWRITE_PROMPT},
                                               {"role": "user", "content": user}]):
            if ev["type"] == "token":
                parts.append(ev["text"])
                if len("".join(parts)) > 300:  # a question, not an essay
                    break
    except Exception:
        ERRORS.labels("rewrite").inc()
        log.warning("Question rewrite failed", exc_info=True)
        return None
    finally:
        STAGE_LATENCY.labels("rewrite").observe(time.perf_counter() - t)
    lines = "".join(parts).strip().splitlines()
    rewritten = lines[0].strip(" \"'«»") if lines else ""
    log.info("Rewrote question %r -> %r", question, rewritten)
    return rewritten or None


async def answer_pipeline(req: ChatRequest, endpoint: str) -> AsyncIterator[dict]:
    """The whole RAG flow, as a stream of events shared by /api/chat (SSE) and /api/ask (JSON)."""
    REQUESTS.labels(endpoint).inc()
    t0 = time.perf_counter()
    history = [m.model_dump() for m in req.history]
    lang = "ar" if is_arabic(req.question) else "en"

    # 1) retrieve: follow-up-aware query first, then the question alone (see candidate_queries).
    #    Arabic only: if both fail, the LLM rewrites the question into one clear MSA question and
    #    we search once more. That extra call (~1-2 s) only happens when nothing was found.
    try:
        chunks: list[dict] = []
        for query in candidate_queries(req.question, history):
            chunks = await retrieve(db.get_pool(), state.ml, query)
            if chunks:
                break
        if not chunks and lang == "ar":
            rewritten = await rewrite_question(req.question, history)
            if rewritten:
                chunks = await retrieve(db.get_pool(), state.ml, search_query(rewritten))
    except Exception:
        ERRORS.labels("retrieval").inc()
        log.exception("Retrieval failed")
        yield {"type": "error", "message": "Retrieval failed. Is the ml service running and ready?"}
        return

    # 2) nothing relevant -> answer without calling the LLM (saves tokens, prevents hallucination)
    if not chunks:
        NO_ANSWER.inc()
        text = NO_ANSWER_TEXT[lang]
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": text}
        latency_ms = int((time.perf_counter() - t0) * 1000)
        REQUEST_LATENCY.observe(latency_ms / 1000)
        qid = await log_query(req.question, text, [], False, latency_ms, 0, 0)
        yield {"type": "done", "message_id": qid, "answered": False, "latency_ms": latency_ms, "usage": None}
        return

    # 3) build the prompt within the token budget
    messages, used, budget = build_messages(req.question, history, chunks)
    for part in ("system", "history", "context", "question"):
        PROMPT_TOKENS_ESTIMATED.labels(part).observe(budget[part])
    CONTEXT_CHUNKS.observe(len(used))
    sources = [source_payload(i + 1, row) for i, row in enumerate(used)]
    yield {"type": "sources", "sources": sources}

    # 4) generate
    parts: list[str] = []
    usage: dict = {}
    t_llm = time.perf_counter()
    try:
        async for ev in state.llm.stream_chat(messages):
            if ev["type"] == "token":
                if not parts:
                    TTFT.observe(time.perf_counter() - t0)
                parts.append(ev["text"])
                yield ev
            elif ev["type"] == "usage":
                usage = ev
    except Exception as e:
        ERRORS.labels("llm").inc()
        log.exception("LLM call failed")
        yield {"type": "error", "message": f"The language model failed: {e}"}
        return
    STAGE_LATENCY.labels("llm").observe(time.perf_counter() - t_llm)

    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    TOKENS.labels("in").inc(prompt_tokens)
    TOKENS.labels("out").inc(completion_tokens)
    if usage.get("tokens_per_second"):
        TOKENS_PER_SECOND.observe(usage["tokens_per_second"])

    answer = "".join(parts)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    REQUEST_LATENCY.observe(latency_ms / 1000)
    qid = await log_query(req.question, answer, sources, True, latency_ms, prompt_tokens, completion_tokens)
    yield {
        "type": "done",
        "message_id": qid,
        "answered": True,
        "latency_ms": latency_ms,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_second": round(usage["tokens_per_second"], 1) if usage.get("tokens_per_second") else None,
            "budget": budget,
        },
    }


# ---------------------------------------------------------------- routes

@app.get("/api/health")
async def health():
    db_ok = True
    try:
        async with db.get_pool().connection() as conn:
            await conn.execute("SELECT 1")
    except Exception:
        db_ok = False
    return {"db": db_ok, "ml": await state.ml.healthy(), "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model}


@app.get("/api/info")
async def info():
    return {
        "clinic_name": settings.clinic_name,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "context_window": settings.context_window,
        "top_k": settings.top_k,
        "rerank_min_score": settings.rerank_min_score,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Server-Sent Events: sources -> token* -> done (or error)."""
    async def sse():
        async for ev in answer_pipeline(req, "chat"):
            yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/ask")
async def ask(req: ChatRequest):
    """Non-streaming version (used by the evaluation script)."""
    result = {"answer": "", "sources": [], "answered": None, "latency_ms": None, "usage": None, "message_id": None}
    async for ev in answer_pipeline(req, "ask"):
        if ev["type"] == "error":
            raise HTTPException(status_code=502, detail=ev["message"])
        if ev["type"] == "sources":
            result["sources"] = ev["sources"]
        elif ev["type"] == "token":
            result["answer"] += ev["text"]
        elif ev["type"] == "done":
            result.update({k: ev[k] for k in ("answered", "latency_ms", "usage", "message_id")})
    return result


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest):
    async with db.get_pool().connection() as conn:
        cur = await conn.execute("UPDATE queries SET vote = %s WHERE id = %s RETURNING id",
                                 (1 if req.vote == "up" else -1, req.message_id))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="Message not found")
    FEEDBACK.labels(req.vote).inc()
    return {"ok": True}


@app.get("/api/documents")
async def list_documents():
    async with db.get_pool().connection() as conn:
        cur = await conn.execute(
            "SELECT id, filename, title, num_chunks, created_at FROM documents ORDER BY created_at DESC")
        rows = await cur.fetchall()
    return [{**r, "id": str(r["id"]), "created_at": r["created_at"].isoformat()} for r in rows]


@app.post("/api/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    results = []
    max_bytes = settings.max_upload_mb * 1024 * 1024
    for f in files:
        name = f.filename or "upload"
        data = await f.read()
        if len(data) > max_bytes:
            results.append({"filename": name, "status": "error", "error": f"File too large (max {settings.max_upload_mb} MB)"})
            continue
        try:
            with STAGE_LATENCY.labels("ingest").time():
                result = await ingest_document(db.get_pool(), state.ml, name, data)
            if result["status"] == "indexed":
                DOCUMENTS_INDEXED.inc()
            results.append(result)
        except ValueError as e:
            results.append({"filename": name, "status": "error", "error": str(e)})
        except Exception:
            ERRORS.labels("ingest").inc()
            log.exception("Ingestion failed for %s", name)
            results.append({"filename": name, "status": "error", "error": "Ingestion failed (see backend logs)"})
    await refresh_gauges()
    return {"results": results}


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: UUID):
    async with db.get_pool().connection() as conn:
        cur = await conn.execute("DELETE FROM documents WHERE id = %s RETURNING id", (document_id,))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="Document not found")
    await refresh_gauges()
    return {"ok": True}
