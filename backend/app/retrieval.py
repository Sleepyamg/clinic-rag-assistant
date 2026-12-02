"""Hybrid retrieval: vector search + keyword search -> RRF fusion -> cross-encoder rerank -> threshold.

    question ─┬─ embed ─ pgvector cosine (top 20) ─┐
              └─ normalize ─ Postgres full-text (top 20) ─┴─ RRF fuse ─ top 15 ─ rerank ─ score ≥ min ─ top 5
"""
import time

from psycopg_pool import AsyncConnectionPool

from .config import settings
from .db import to_vector_literal
from .dialect import search_query
from .metrics import RERANK_TOP_SCORE, STAGE_LATENCY
from .ml_client import MLClient
from .textutil import keyword_terms

_SELECT = """
    SELECT c.id, c.document_id, c.chunk_index, c.page, c.section, c.content,
           d.filename, d.title
    FROM chunks c JOIN documents d ON d.id = c.document_id
"""

VECTOR_SQL = _SELECT + " ORDER BY c.embedding <=> %s::vector LIMIT %s"

KEYWORD_SQL = _SELECT + """
    WHERE c.tsv @@ to_tsquery('simple', %s)
    ORDER BY ts_rank_cd(c.tsv, to_tsquery('simple', %s)) DESC
    LIMIT %s
"""


def passage_text(row: dict) -> str:
    """What the reranker sees: document title + section + chunk text."""
    header = " › ".join(x for x in (row.get("title"), row.get("section")) if x)
    return f"{header}\n{row['content']}" if header else row["content"]


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Merge rankings without having to compare raw scores from different systems."""
    scores: dict[int, float] = {}
    rows: dict[int, dict] = {}
    for results in result_lists:
        for rank, row in enumerate(results):
            scores[row["id"]] = scores.get(row["id"], 0.0) + 1.0 / (k + rank + 1)
            rows.setdefault(row["id"], row)
    return [rows[i] for i in sorted(scores, key=scores.get, reverse=True)]


def retrieval_query(question: str, history: list[dict]) -> str:
    """Short follow-ups ("and how much is it?") don't retrieve well on their own, so we
    prepend the previous user question. (A bigger model could rewrite the query instead,
    but that costs a whole extra LLM call on a 4 GB GPU.)"""
    if len(question.split()) < 6:
        previous = [m["content"] for m in history if m.get("role") == "user"]
        if previous:
            return f"{previous[-1]}\n{question}"
    return question


def candidate_queries(question: str, history: list[dict]) -> list[str]:
    """Search queries to try in order, stopping at the first one that finds something.

    1. With the previous question prepended (helps real follow-ups like "and how much is it?").
    2. The question on its own: when the patient changed topic, mixing in the old question
       drags the rerank score below the threshold (e.g. "Sunday hours" + "Friday hours").
    Both get Egyptian-dialect fillers removed and MSA equivalents appended (see dialect.py).
    """
    queries: list[str] = []
    for q in (retrieval_query(question, history), question):
        q = search_query(q)
        if q not in queries:
            queries.append(q)
    return queries


async def retrieve(pool: AsyncConnectionPool, ml: MLClient, query: str) -> list[dict]:
    t = time.perf_counter()
    qvec = (await ml.embed([query]))[0]
    STAGE_LATENCY.labels("embed").observe(time.perf_counter() - t)

    t = time.perf_counter()
    async with pool.connection() as conn:
        cur = await conn.execute(VECTOR_SQL, (to_vector_literal(qvec), settings.search_candidates))
        vector_rows = await cur.fetchall()
        keyword_rows: list[dict] = []
        terms = keyword_terms(query)
        if terms:
            tsquery = " | ".join(terms)  # OR: natural questions rarely contain every word of a chunk
            cur = await conn.execute(KEYWORD_SQL, (tsquery, tsquery, settings.search_candidates))
            keyword_rows = await cur.fetchall()
    STAGE_LATENCY.labels("search").observe(time.perf_counter() - t)

    candidates = reciprocal_rank_fusion([vector_rows, keyword_rows])[: settings.rerank_candidates]
    if not candidates:
        return []

    t = time.perf_counter()
    scores = await ml.rerank(query, [passage_text(r) for r in candidates])
    STAGE_LATENCY.labels("rerank").observe(time.perf_counter() - t)

    for row, score in zip(candidates, scores):
        row["score"] = float(score)
    candidates.sort(key=lambda r: r["score"], reverse=True)
    RERANK_TOP_SCORE.observe(candidates[0]["score"])

    return [r for r in candidates if r["score"] >= settings.rerank_min_score][: settings.top_k]
