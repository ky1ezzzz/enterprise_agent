"""BAAI/bge-m3 embedding & BAAI/bge-reranker-v2-m3 async HTTP inference adapters."""

from __future__ import annotations

import hashlib
from typing import Any

from app.core.config import BGEConfig
from app.core.schemas import EmbeddingPair, SparseVector


def _fallback_lexical_sparse(text: str) -> SparseVector:
    """Deterministic character-bigram sparse vector when inference endpoint omits lexical weights."""
    tokens = [text[i : i + 2] for i in range(max(0, len(text) - 1))] or ([text] if text else [])
    weights: dict[int, float] = {}
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % 250_000
        weights[idx] = weights.get(idx, 0.0) + 1.0
    indices = sorted(weights.keys())
    return SparseVector(indices=indices, values=[weights[i] for i in indices])


class BGEEmbeddingClient:
    """Calls internal BAAI/bge-m3 service returning both dense and sparse lexical vectors."""

    def __init__(self, config: BGEConfig) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("httpx is required in prod mode; install with `uv sync`") from exc

        self._config = config
        self._client = httpx.AsyncClient(timeout=config.timeout_sec)

    async def embed_texts(self, texts: list[str]) -> list[EmbeddingPair]:
        if not texts:
            return []
        results: list[EmbeddingPair] = []
        for start in range(0, len(texts), self._config.batch_size):
            batch = texts[start : start + self._config.batch_size]
            resp = await self._client.post(
                self._config.embed_url,
                json={
                    "model": self._config.embed_model,
                    "inputs": batch,
                    "return_sparse": True,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            items: list[dict[str, Any]] = payload.get("data", payload) if isinstance(payload, dict) else payload
            for text, item in zip(batch, items):
                dense = item["dense"] if isinstance(item, dict) else item
                if isinstance(item, dict) and "sparse" in item and item["sparse"]:
                    sp = item["sparse"]
                    sparse = SparseVector(
                        indices=[int(k) for k in sp["indices"]],
                        values=[float(v) for v in sp["values"]],
                    )
                else:
                    sparse = _fallback_lexical_sparse(text)
                results.append(EmbeddingPair(dense=[float(x) for x in dense], sparse=sparse))
        return results

    async def close(self) -> None:
        await self._client.aclose()


class BGERerankerClient:
    """Calls internal BAAI/bge-reranker-v2-m3 cross-encoder endpoint with batching."""

    def __init__(self, config: BGEConfig) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("httpx is required in prod mode; install with `uv sync`") from exc

        self._config = config
        self._client = httpx.AsyncClient(timeout=config.timeout_sec)

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        truncated_docs = [doc[:1800] for doc in documents]
        resp = await self._client.post(
            self._config.rerank_url,
            json={
                "model": self._config.rerank_model,
                "query": query,
                "texts": truncated_docs,
                "top_n": top_n,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        raw_results = data.get("results", data) if isinstance(data, dict) else data
        pairs = [(int(item["index"]), float(item["score"])) for item in raw_results]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_n]

    async def close(self) -> None:
        await self._client.aclose()
