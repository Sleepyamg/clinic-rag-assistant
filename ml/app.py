"""Embedding + reranking service (CPU).

Runs on the CPU on purpose: the laptop's 4 GB of VRAM is reserved for the chat model.
    POST /embed   {"texts": [...]}                     -> {"embeddings": [[...]], "dim": 1024}
    POST /rerank  {"query": "...", "documents": [...]} -> {"scores": [0..1, ...]}
"""
import math
import os
import time

import torch
from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "512"))
torch.set_num_threads(int(os.getenv("TORCH_THREADS", "6")))

LATENCY = Histogram("ml_request_latency_seconds", "ml service latency", ["endpoint"],
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60))
ITEMS = Counter("ml_items_total", "Texts embedded / pairs reranked", ["endpoint"])

print(f"Loading {EMBED_MODEL} and {RERANK_MODEL} on CPU (first start downloads them)...", flush=True)
t = time.time()
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
embedder.max_seq_length = MAX_SEQ_LENGTH
reranker = CrossEncoder(RERANK_MODEL, device="cpu", max_length=MAX_SEQ_LENGTH)
print(f"Models loaded in {time.time() - t:.0f}s", flush=True)

app = FastAPI(title="ml")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1, max_length=100)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@app.post("/embed")
def embed(req: EmbedRequest):
    with LATENCY.labels("embed").time():
        vecs = embedder.encode(req.texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    ITEMS.labels("embed").inc(len(req.texts))
    return {"embeddings": vecs.tolist(), "dim": int(vecs.shape[1])}


@app.post("/rerank")
def rerank(req: RerankRequest):
    with LATENCY.labels("rerank").time():
        raw = [float(s) for s in reranker.predict([(req.query, d) for d in req.documents], batch_size=16)]
    # Some sentence-transformers versions return raw logits; normalize to 0..1 either way.
    scores = raw if all(0.0 <= s <= 1.0 for s in raw) else [_sigmoid(s) for s in raw]
    ITEMS.labels("rerank").inc(len(req.documents))
    return {"scores": scores}


@app.get("/health")
def health():
    return {"ok": True, "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
