"""Enterprise RAG Retriever: Query Rewrite -> Pre-filtered Hybrid Search -> Parent Expansion -> Rerank."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import RAGConfig
from app.core.interfaces import EmbeddingClient, LLMClient, RerankerClient, VectorStore
from app.core.schemas import Citation, RetrievedChunk, UserACL
from app.rag.query_rewrite import QueryRewriter


@dataclass
class RAGRetrieveOutput:
    rewritten_queries: list[str]
    context_text: str
    citations: list[Citation]
    chunks: list[RetrievedChunk]


class EnterpriseRAGRetriever:
    """Two-stage enterprise retriever with Qdrant ACL Pre-filtering and BGE Reranking."""

    def __init__(
        self,
        config: RAGConfig,
        llm: LLMClient,
        embedder: EmbeddingClient,
        reranker: RerankerClient,
        vector_store: VectorStore,
    ) -> None:
        self._config = config
        self._rewriter = QueryRewriter(llm)
        self._embedder = embedder
        self._reranker = reranker
        self._vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        user_acl: UserACL,
        history: list[dict[str, str]] | None = None,
    ) -> RAGRetrieveOutput:
        queries = await self._rewriter.rewrite(query, history or [])
        embeddings = await self._embedder.embed_texts(queries)

        # Stage 1: Coarse Hybrid Search (Dense + Sparse RRF) with Qdrant ACL Pre-filtering.
        candidate_by_parent: dict[str, RetrievedChunk] = {}
        for q_emb in embeddings:
            hits = await self._vector_store.hybrid_search(
                dense=q_emb.dense,
                sparse_indices=q_emb.sparse.indices,
                sparse_values=q_emb.sparse.values,
                user_acl=user_acl,
                top_k=self._config.coarse_top_k,
            )
            for chunk in hits:
                prev = candidate_by_parent.get(chunk.parent_id)
                if prev is None or chunk.score > prev.score:
                    candidate_by_parent[chunk.parent_id] = chunk

        candidates = list(candidate_by_parent.values())
        if not candidates:
            return RAGRetrieveOutput(
                rewritten_queries=queries,
                context_text="",
                citations=[],
                chunks=[],
            )

        # Stage 2: BGE Cross-Encoder Rerank on parent context + threshold filtering.
        primary_query = queries[0]
        rerank_scores = await self._reranker.rerank(
            primary_query,
            [c.parent_text for c in candidates],
            top_n=self._config.rerank_top_n,
        )

        selected: list[RetrievedChunk] = []
        for idx, score in rerank_scores:
            if score < self._config.rerank_threshold:
                continue
            chunk = candidates[idx].model_copy(update={"score": round(score, 4)})
            selected.append(chunk)

        citations = [
            Citation(
                doc_id=c.doc_id,
                doc_name=c.doc_name,
                section=c.section,
                page=c.page,
                score=c.score,
                snippet=c.child_text[:180],
                source_url=c.source_url,
            )
            for c in selected
        ]
        context_blocks = [
            f"[来源 {i + 1}: {c.doc_name} | {c.section} | score={c.score}]\n{c.parent_text}"
            for i, c in enumerate(selected)
        ]
        return RAGRetrieveOutput(
            rewritten_queries=queries,
            context_text="\n\n---\n\n".join(context_blocks),
            citations=citations,
            chunks=selected,
        )
