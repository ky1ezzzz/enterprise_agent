"""Dependency-inversion Protocol interfaces separating domain logic from infrastructure."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from app.core.schemas import (
    EmbeddingPair,
    RetrievedChunk,
    SQLExecutionResult,
    SQLFewShot,
    TableSchema,
    UserACL,
)

TModel = TypeVar("TModel", bound=BaseModel)


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a free-form assistant completion."""

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[TModel],
        *,
        temperature: float = 0.0,
    ) -> TModel:
        """Generate and validate structured JSON output against a Pydantic model."""


class EmbeddingClient(Protocol):
    async def embed_texts(self, texts: list[str]) -> list[EmbeddingPair]:
        """Return BGE dense + sparse embeddings for a batch of texts."""


class RerankerClient(Protocol):
    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        """Return (original_index, score) pairs sorted by descending relevance."""


class VectorStore(Protocol):
    async def hybrid_search(
        self,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        user_acl: UserACL,
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Run ACL-pre-filtered Dense+Sparse hybrid search in Qdrant."""

    async def upsert_rag_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """Upsert chunk payloads and dense/sparse vectors into RAG collection."""

    async def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all points belonging to doc_id before re-indexing."""

    async def set_doc_acl(
        self,
        doc_id: str,
        *,
        dept_ids: list[str],
        roles: list[str],
        owner_id: str,
        is_public: bool,
    ) -> None:
        """Update ACL payload metadata in-place without re-embedding."""

    async def search_schemas(
        self,
        dense: list[float],
        *,
        top_k: int,
        query_text: str = "",
    ) -> list[TableSchema]:
        """Retrieve relevant MySQL table schemas."""

    async def search_fewshots(
        self,
        dense: list[float],
        *,
        top_k: int,
        score_threshold: float,
        query_text: str = "",
    ) -> list[SQLFewShot]:
        """Retrieve historical standard SQL few-shots above similarity threshold."""


class SQLRunner(Protocol):
    async def explain(self, sql: str) -> int | None:
        """Run EXPLAIN and return estimated max scanned rows (or None if unavailable)."""

    async def execute_readonly(self, sql: str) -> SQLExecutionResult:
        """Execute a validated SELECT query against the read-only MySQL replica."""


class DocSyncRegistry(Protocol):
    async def get_doc_hash(self, doc_id: str) -> str | None:
        """Return last synced SHA256 content hash for doc_id."""

    async def save_doc_hash(self, doc_id: str, content_hash: str) -> None:
        """Persist updated SHA256 content hash after successful sync."""


class Coordinator(Protocol):
    def acquire_thread_lock(self, thread_id: str) -> AbstractAsyncContextManager[None]:
        """Acquire per-thread distributed lock to serialize state mutations."""

    def acquire_concurrency_slot(self) -> AbstractAsyncContextManager[None]:
        """Acquire GPU/vLLM concurrency semaphore slot."""

    async def get_cache(self, key: str) -> dict[str, Any] | None:
        """Read permission-scoped cached response."""

    async def set_cache(self, key: str, value: dict[str, Any], ttl_sec: int) -> None:
        """Write permission-scoped cached response."""
