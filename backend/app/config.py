"""All settings come from environment variables (see .env.example)."""
import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "postgresql://rag:rag@db:5432/rag")
    ml_url: str = os.getenv("ML_URL", "http://ml:8001")

    # LLM: "ollama" uses Ollama's native API (gives exact token counts + speed).
    #      "openai" uses any OpenAI-compatible API (cloud providers, vLLM, llama.cpp server...).
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://ollama:11434")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    llm_temperature: float = _float("LLM_TEMPERATURE", 0.2)
    llm_timeout_s: float = _float("LLM_TIMEOUT_S", 180)

    # Token budget (see README "Token budget")
    context_window: int = _int("CONTEXT_WINDOW", 8192)
    max_output_tokens: int = _int("MAX_OUTPUT_TOKENS", 1024)
    safety_margin_tokens: int = _int("SAFETY_MARGIN_TOKENS", 512)
    history_messages: int = _int("HISTORY_MESSAGES", 6)
    history_max_share: float = _float("HISTORY_MAX_SHARE", 0.25)

    # Chunking (characters; ~1400 chars ≈ 350-450 tokens)
    chunk_chars: int = _int("CHUNK_CHARS", 1400)
    chunk_overlap_chars: int = _int("CHUNK_OVERLAP_CHARS", 200)

    # Retrieval
    search_candidates: int = _int("SEARCH_CANDIDATES", 20)   # per search type (vector, keyword)
    rerank_candidates: int = _int("RERANK_CANDIDATES", 15)   # after fusion, sent to the reranker
    top_k: int = _int("TOP_K", 5)                            # max chunks sent to the LLM
    rerank_min_score: float = _float("RERANK_MIN_SCORE", 0.15)

    max_upload_mb: int = _int("MAX_UPLOAD_MB", 20)
    clinic_name: str = os.getenv("CLINIC_NAME", "Nile Care Clinic")


settings = Settings()
