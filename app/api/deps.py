"""Application DI container supporting mock (zero external services) and prod modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Header, Request

from app.core.config import AppSettings
from app.core.context import ContextManager
from app.core.interfaces import (
    Coordinator,
    DocSyncRegistry,
    EmbeddingClient,
    LLMClient,
    RerankerClient,
    SQLRunner,
    VectorStore,
)
from app.core.schemas import UserACL
from app.graph.builder import GraphDeps, build_agent_graph
from app.infra.checkpointer import create_checkpointer
from app.infra.mocks import (
    MockCoordinator,
    MockDocSyncRegistry,
    MockEmbeddingClient,
    MockLLMClient,
    MockRerankerClient,
    MockSQLRunner,
    MockVectorStore,
)
from app.rag.ingestion import IncrementalSyncService
from app.rag.retriever import EnterpriseRAGRetriever
from app.sql.postprocessor import SQLPostProcessor
from app.sql.schema_retriever import SQLContextRetriever
from app.sql.validator import SQLValidator


@dataclass
class AppContainer:
    settings: AppSettings
    llm: LLMClient
    embedder: EmbeddingClient
    reranker: RerankerClient
    vector_store: VectorStore
    sql_runner: SQLRunner
    doc_registry: DocSyncRegistry
    coordinator: Coordinator
    rag_retriever: EnterpriseRAGRetriever
    sync_service: IncrementalSyncService
    sql_retriever: SQLContextRetriever
    sql_validator: SQLValidator
    sql_postprocessor: SQLPostProcessor
    graph: Any
    closables: list[Any]

    async def startup(self) -> None:
        if self.settings.app_mode == "prod":
            if hasattr(self.vector_store, "ensure_collections"):
                await self.vector_store.ensure_collections()
            if hasattr(self.doc_registry, "ensure_tables"):
                await self.doc_registry.ensure_tables()

    async def shutdown(self) -> None:
        for obj in self.closables:
            if hasattr(obj, "close"):
                await obj.close()


def build_container(settings: AppSettings | None = None) -> AppContainer:
    cfg = settings or AppSettings.from_env()
    closables: list[Any] = []

    if cfg.app_mode == "prod":
        from app.infra.bge import BGEEmbeddingClient, BGERerankerClient
        from app.infra.llm import DeepSeekLLMClient
        from app.infra.mysql_client import BusinessReadOnlyMySQL, PlatformMySQL
        from app.infra.qdrant_store import QdrantVectorStore
        from app.infra.redis_client import RedisCoordinator

        llm: LLMClient = DeepSeekLLMClient(cfg.llm)
        embedder: EmbeddingClient = BGEEmbeddingClient(cfg.bge)
        reranker: RerankerClient = BGERerankerClient(cfg.bge)
        vector_store: VectorStore = QdrantVectorStore(cfg.qdrant)
        sql_runner: SQLRunner = BusinessReadOnlyMySQL(cfg.mysql, max_rows=cfg.sql.max_rows)
        doc_registry: DocSyncRegistry = PlatformMySQL(cfg.mysql)
        coordinator: Coordinator = RedisCoordinator(cfg.redis)
        closables.extend([embedder, reranker, vector_store, sql_runner, doc_registry, coordinator])
    else:
        llm = MockLLMClient()
        embedder = MockEmbeddingClient()
        reranker = MockRerankerClient()
        vector_store = MockVectorStore()
        sql_runner = MockSQLRunner()
        doc_registry = MockDocSyncRegistry()
        coordinator = MockCoordinator()

    context_manager = ContextManager(cfg.context, llm)
    rag_retriever = EnterpriseRAGRetriever(cfg.rag, llm, embedder, reranker, vector_store)
    sync_service = IncrementalSyncService(cfg.rag, embedder, vector_store, doc_registry)
    sql_retriever = SQLContextRetriever(cfg.sql, embedder, vector_store)
    sql_validator = SQLValidator(max_rows=cfg.sql.max_rows)
    sql_postprocessor = SQLPostProcessor(preview_rows=cfg.sql.preview_rows)

    checkpointer = create_checkpointer(cfg)
    graph = build_agent_graph(
        GraphDeps(
            settings=cfg,
            llm=llm,
            context_manager=context_manager,
            rag_retriever=rag_retriever,
            sql_retriever=sql_retriever,
            sql_validator=sql_validator,
            sql_runner=sql_runner,
            sql_postprocessor=sql_postprocessor,
        ),
        checkpointer=checkpointer,
    )

    return AppContainer(
        settings=cfg,
        llm=llm,
        embedder=embedder,
        reranker=reranker,
        vector_store=vector_store,
        sql_runner=sql_runner,
        doc_registry=doc_registry,
        coordinator=coordinator,
        rag_retriever=rag_retriever,
        sync_service=sync_service,
        sql_retriever=sql_retriever,
        sql_validator=sql_validator,
        sql_postprocessor=sql_postprocessor,
        graph=graph,
        closables=closables,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_current_user_acl(
    x_user_id: str = Header(default="anonymous", alias="X-User-Id"),
    x_dept_ids: str = Header(default="", alias="X-Dept-Ids"),
    x_roles: str = Header(default="employee", alias="X-Roles"),
) -> UserACL:
    """Parse caller ACL headers from internal SSO/API gateway."""
    dept_ids = [d.strip() for d in x_dept_ids.split(",") if d.strip()]
    roles = [r.strip() for r in x_roles.split(",") if r.strip()]
    return UserACL(user_id=x_user_id, dept_ids=dept_ids, roles=roles)
