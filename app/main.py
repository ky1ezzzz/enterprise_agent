"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.deps import AppContainer, build_container
from app.api.knowledge import router as knowledge_router
from app.core.config import AppSettings


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    container: AppContainer = build_container(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container
        await container.startup()
        try:
            yield
        finally:
            await container.shutdown()

    app = FastAPI(
        title="Department Private AI Agent (Text-to-SQL + Enterprise RAG)",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.container = container
    app.include_router(chat_router)
    app.include_router(knowledge_router)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "mode": cfg.app_mode,
            "llm_model": cfg.llm.model,
        }

    return app


app = create_app()
