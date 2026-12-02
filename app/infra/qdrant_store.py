"""Qdrant vector store adapter: Named Vectors (Dense+Sparse RRF) and ACL Pre-filtering."""

from __future__ import annotations

from typing import Any

from app.core.config import QdrantConfig
from app.core.schemas import ForeignKeyRef, RetrievedChunk, SQLFewShot, TableSchema, UserACL


class QdrantVectorStore:
    """Production async Qdrant store for RAG chunks, MySQL schemas, and SQL few-shots."""

    def __init__(self, config: QdrantConfig) -> None:
        try:
            from qdrant_client import AsyncQdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is required in prod mode; install with `uv sync`"
            ) from exc

        self._config = config
        self._client = AsyncQdrantClient(url=config.url, api_key=config.api_key)

    async def ensure_collections(self) -> None:
        """Create collections with Named Vectors (dense + sparse) and Payload Indexes."""
        from qdrant_client import models

        collections = await self._client.get_collections()
        existing = {c.name for c in collections.collections}

        if self._config.rag_collection not in existing:
            await self._client.create_collection(
                collection_name=self._config.rag_collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self._config.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=False)
                    )
                },
            )
            for field_name, field_type in (
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("dept_ids", models.PayloadSchemaType.KEYWORD),
                ("roles", models.PayloadSchemaType.KEYWORD),
                ("owner_id", models.PayloadSchemaType.KEYWORD),
                ("is_public", models.PayloadSchemaType.BOOL),
            ):
                await self._client.create_payload_index(
                    collection_name=self._config.rag_collection,
                    field_name=field_name,
                    field_schema=field_type,
                )

        for coll in (self._config.schema_collection, self._config.fewshot_collection):
            if coll not in existing:
                await self._client.create_collection(
                    collection_name=coll,
                    vectors_config=models.VectorParams(
                        size=self._config.dense_dim,
                        distance=models.Distance.COSINE,
                    ),
                )

    @staticmethod
    def build_acl_filter(user_acl: UserACL) -> Any:
        """Build Qdrant Pre-filter: public OR matching dept_id OR matching role OR owner."""
        from qdrant_client import models

        should_clauses: list[Any] = [
            models.FieldCondition(key="is_public", match=models.MatchValue(value=True)),
            models.FieldCondition(key="owner_id", match=models.MatchValue(value=user_acl.user_id)),
        ]
        if user_acl.dept_ids:
            should_clauses.append(
                models.FieldCondition(key="dept_ids", match=models.MatchAny(any=user_acl.dept_ids))
            )
        if user_acl.roles:
            should_clauses.append(
                models.FieldCondition(key="roles", match=models.MatchAny(any=user_acl.roles))
            )
        return models.Filter(should=should_clauses)

    async def hybrid_search(
        self,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        user_acl: UserACL,
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        from qdrant_client import models

        acl_filter = self.build_acl_filter(user_acl)
        prefetch = [
            models.Prefetch(
                query=dense,
                using="dense",
                filter=acl_filter,
                limit=top_k,
            ),
            models.Prefetch(
                query=models.SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                filter=acl_filter,
                limit=top_k,
            ),
        ]
        res = await self._client.query_points(
            collection_name=self._config.rag_collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        chunks: list[RetrievedChunk] = []
        for pt in res.points:
            pl = pt.payload or {}
            chunks.append(
                RetrievedChunk(
                    point_id=str(pt.id),
                    doc_id=str(pl.get("doc_id", "")),
                    doc_name=str(pl.get("doc_name", "")),
                    parent_id=str(pl.get("parent_id", "")),
                    section=str(pl.get("section", "")),
                    child_text=str(pl.get("child_text", "")),
                    parent_text=str(pl.get("parent_text", "")),
                    page=pl.get("page"),
                    score=float(pt.score or 0.0),
                    source_url=str(pl.get("source_url", "")),
                    dept_ids=list(pl.get("dept_ids", [])),
                    roles=list(pl.get("roles", [])),
                    owner_id=str(pl.get("owner_id", "")),
                    is_public=bool(pl.get("is_public", False)),
                )
            )
        return chunks

    async def upsert_rag_chunks(self, chunks: list[dict[str, Any]]) -> None:
        from qdrant_client import models

        if not chunks:
            return
        points = [
            models.PointStruct(
                id=chunk["point_id"],
                vector={
                    "dense": chunk["dense"],
                    "sparse": models.SparseVector(
                        indices=chunk["sparse_indices"],
                        values=chunk["sparse_values"],
                    ),
                },
                payload=chunk["payload"],
            )
            for chunk in chunks
        ]
        await self._client.upsert(
            collection_name=self._config.rag_collection,
            points=points,
            wait=True,
        )

    async def delete_by_doc_id(self, doc_id: str) -> None:
        from qdrant_client import models

        await self._client.delete(
            collection_name=self._config.rag_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
                )
            ),
            wait=True,
        )

    async def set_doc_acl(
        self,
        doc_id: str,
        *,
        dept_ids: list[str],
        roles: list[str],
        owner_id: str,
        is_public: bool,
    ) -> None:
        from qdrant_client import models

        await self._client.set_payload(
            collection_name=self._config.rag_collection,
            payload={
                "dept_ids": dept_ids,
                "roles": roles,
                "owner_id": owner_id,
                "is_public": is_public,
            },
            points=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            ),
            wait=True,
        )

    async def search_schemas(
        self,
        dense: list[float],
        *,
        top_k: int,
        query_text: str = "",
    ) -> list[TableSchema]:
        res = await self._client.query_points(
            collection_name=self._config.schema_collection,
            query=dense,
            limit=top_k,
            with_payload=True,
        )
        schemas: list[TableSchema] = []
        for pt in res.points:
            pl = pt.payload or {}
            schemas.append(
                TableSchema(
                    table_name=str(pl.get("table_name", "")),
                    description=str(pl.get("description", "")),
                    columns=list(pl.get("columns", [])),
                    enum_notes=dict(pl.get("enum_notes", {})),
                    default_filters=list(pl.get("default_filters", [])),
                    foreign_keys=[ForeignKeyRef(**fk) for fk in pl.get("foreign_keys", [])],
                    score=float(pt.score or 0.0),
                )
            )
        return schemas

    async def search_fewshots(
        self,
        dense: list[float],
        *,
        top_k: int,
        score_threshold: float,
        query_text: str = "",
    ) -> list[SQLFewShot]:
        res = await self._client.query_points(
            collection_name=self._config.fewshot_collection,
            query=dense,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [
            SQLFewShot(
                question=str((pt.payload or {}).get("question", "")),
                sql=str((pt.payload or {}).get("sql", "")),
                notes=str((pt.payload or {}).get("notes", "")),
                score=float(pt.score or 0.0),
            )
            for pt in res.points
        ]

    async def close(self) -> None:
        await self._client.close()
