"""Client for the ml service (embeddings + reranker, running on CPU)."""
import asyncio

import httpx


class MLClient:
    def __init__(self, base_url: str):
        self._client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(300.0, connect=10.0))

    async def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            r = await self._client.post("/embed", json={"texts": texts[i : i + batch_size]})
            r.raise_for_status()
            vectors.extend(r.json()["embeddings"])
        return vectors

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        r = await self._client.post("/rerank", json={"query": query, "documents": documents})
        r.raise_for_status()
        return r.json()["scores"]

    async def healthy(self) -> bool:
        try:
            r = await self._client.get("/health", timeout=5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def wait_ready(self, timeout_s: int = 900) -> None:
        """The ml service downloads/loads models on first start; this can take several minutes."""
        for _ in range(timeout_s // 5):
            if await self.healthy():
                return
            await asyncio.sleep(5)
        raise RuntimeError("ml service did not become ready")

    async def aclose(self) -> None:
        await self._client.aclose()
