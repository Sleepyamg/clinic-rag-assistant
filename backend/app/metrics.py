"""Custom Prometheus metrics. HTTP metrics (requests, status codes, latency per route)
come for free from prometheus-fastapi-instrumentator in main.py."""
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60)

REQUESTS = Counter("rag_requests_total", "Questions received", ["endpoint"])
STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds", "Latency of each pipeline stage",
    ["stage"],  # embed | search | rerank | rewrite | llm | ingest
    buckets=LATENCY_BUCKETS,
)
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds", "End-to-end latency of a question", buckets=LATENCY_BUCKETS
)
TTFT = Histogram(
    "rag_time_to_first_token_seconds", "Time from question to first streamed token",
    buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60),
)

TOKENS = Counter("llm_tokens_total", "Tokens reported by the LLM", ["direction"])  # in | out
TOKENS_PER_SECOND = Histogram(
    "llm_tokens_per_second", "Generation speed", buckets=(1, 2, 5, 10, 15, 20, 30, 40, 60, 80, 120)
)
PROMPT_TOKENS_ESTIMATED = Histogram(
    "rag_prompt_tokens_estimated", "Estimated tokens per prompt part",
    ["part"],  # system | history | context | question
    buckets=(25, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 6000, 8000),
)
CONTEXT_CHUNKS = Histogram(
    "rag_context_chunks_used", "Chunks that fit into the prompt", buckets=(0, 1, 2, 3, 4, 5, 6, 8, 10)
)

RERANK_TOP_SCORE = Histogram(
    "rag_rerank_top_score", "Best reranker score per question (retrieval quality)",
    buckets=(0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
NO_ANSWER = Counter("rag_no_answer_total", "Questions where no chunk passed the rerank threshold")
FEEDBACK = Counter("rag_feedback_total", "User feedback votes", ["vote"])  # up | down
ERRORS = Counter("rag_errors_total", "Errors by stage", ["stage"])

DOCUMENTS_INDEXED = Counter("rag_documents_indexed_total", "Documents successfully indexed")
DOCUMENTS = Gauge("rag_documents", "Documents in the knowledge base")
CHUNKS = Gauge("rag_chunks", "Chunks in the knowledge base")
