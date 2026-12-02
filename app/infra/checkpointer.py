"""LangGraph Checkpointer factory (MemorySaver for mock/dev, MySQL-backed wrapper for prod)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.core.config import AppSettings


class MySQLCheckpointerAdapter(MemorySaver):
    """Production extension point for persisting LangGraph checkpoints into Platform MySQL.

    In production with `langgraph-checkpoint-mysql`, replace or back `aget_tuple` / `aput`
    with `AsyncMySQLSaver(pool)` connected to `settings.mysql.platform_dsn`.
    """

    def __init__(self, platform_dsn: str) -> None:
        super().__init__()
        self.platform_dsn = platform_dsn


def create_checkpointer(settings: AppSettings) -> Any:
    """Return appropriate LangGraph checkpointer for current APP_MODE."""
    if settings.app_mode == "prod":
        return MySQLCheckpointerAdapter(settings.mysql.platform_dsn)
    return MemorySaver()
