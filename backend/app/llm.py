"""Streaming chat client for Ollama (native API) or any OpenAI-compatible API.

Both yield the same events:
    {"type": "token", "text": "..."}
    {"type": "usage", "prompt_tokens": int, "completion_tokens": int, "tokens_per_second": float | None}
Swapping local <-> cloud is just LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in .env.
"""
import json
import time
from collections.abc import AsyncIterator

import httpx

from .config import settings


class LLMClient:
    def __init__(self):
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout_s, connect=10.0), headers=headers
        )

    async def stream_chat(self, messages: list[dict]) -> AsyncIterator[dict]:
        if settings.llm_provider == "ollama":
            async for ev in self._stream_ollama(messages):
                yield ev
        else:
            async for ev in self._stream_openai(messages):
                yield ev

    async def _stream_ollama(self, messages: list[dict]) -> AsyncIterator[dict]:
        url = settings.llm_base_url.rstrip("/") + "/api/chat"
        payload = {
            "model": settings.llm_model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",  # keep the model in VRAM between questions
            "options": {
                "temperature": settings.llm_temperature,
                "num_ctx": settings.context_window,       # IMPORTANT: Ollama's default context is small
                "num_predict": settings.max_output_tokens,
            },
        }
        async with self._client.stream("POST", url, json=payload) as r:
            if r.status_code >= 400:
                body = (await r.aread()).decode(errors="replace")
                raise RuntimeError(f"Ollama error {r.status_code}: {body[:300]}")
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(f"Ollama error: {data['error']}")
                text = (data.get("message") or {}).get("content") or ""
                if text:
                    yield {"type": "token", "text": text}
                if data.get("done"):
                    eval_count = data.get("eval_count") or 0
                    eval_ns = data.get("eval_duration") or 0
                    yield {
                        "type": "usage",
                        "prompt_tokens": data.get("prompt_eval_count") or 0,
                        "completion_tokens": eval_count,
                        "tokens_per_second": (eval_count / (eval_ns / 1e9)) if eval_ns else None,
                    }

    async def _stream_openai(self, messages: list[dict]) -> AsyncIterator[dict]:
        base = settings.llm_base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        payload = {
            "model": settings.llm_model,
            "messages": messages,
            "stream": True,
            "temperature": settings.llm_temperature,
            "max_tokens": settings.max_output_tokens,
            "stream_options": {"include_usage": True},
        }
        first_token_at = None
        usage = None
        async with self._client.stream("POST", base + "/chat/completions", json=payload) as r:
            if r.status_code >= 400:
                body = (await r.aread()).decode(errors="replace")
                raise RuntimeError(f"LLM API error {r.status_code}: {body[:300]}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                data = json.loads(data_str)
                if data.get("usage"):
                    usage = data["usage"]
                for choice in data.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        yield {"type": "token", "text": text}
        completion = (usage or {}).get("completion_tokens") or 0
        elapsed = (time.perf_counter() - first_token_at) if first_token_at else 0
        yield {
            "type": "usage",
            "prompt_tokens": (usage or {}).get("prompt_tokens") or 0,
            "completion_tokens": completion,
            "tokens_per_second": (completion / elapsed) if completion and elapsed > 0 else None,
        }

    async def aclose(self) -> None:
        await self._client.aclose()
