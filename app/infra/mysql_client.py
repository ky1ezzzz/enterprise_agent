"""Physically isolated MySQL pools: Business Read-Only Replica vs. Platform Store."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.core.config import MySQLConfig
from app.core.schemas import SQLExecutionResult


class BusinessReadOnlyMySQL:
    """Dedicated read-only MySQL client for Text-to-SQL with EXPLAIN & timeout protection."""

    def __init__(self, config: MySQLConfig, max_rows: int = 200) -> None:
        try:
            from sqlalchemy.ext.asyncio import create_async_engine
        except ImportError as exc:
            raise RuntimeError(
                "sqlalchemy[asyncio] and aiomysql are required in prod mode; install with `uv sync`"
            ) from exc

        self._config = config
        self._max_rows = max_rows
        self._engine = create_async_engine(
            config.business_dsn,
            pool_size=config.pool_size,
            max_overflow=config.max_overflow,
            pool_pre_ping=True,
        )

    async def explain(self, sql: str) -> int | None:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            result = await asyncio.wait_for(
                conn.execute(text(f"EXPLAIN {sql}")),
                timeout=self._config.query_timeout_ms / 1000.0,
            )
            rows = result.mappings().all()
            if not rows:
                return None
            max_est = 0
            for row in rows:
                est = int(row.get("rows") or 0)
                if est > max_est:
                    max_est = est
            return max_est

    async def execute_readonly(self, sql: str) -> SQLExecutionResult:
        from sqlalchemy import text

        started = time.perf_counter()
        timeout_sec = self._config.query_timeout_ms / 1000.0
        async with self._engine.connect() as conn:
            await conn.execute(
                text(f"SET SESSION MAX_EXECUTION_TIME = {int(self._config.query_timeout_ms)}")
            )
            result = await asyncio.wait_for(conn.execute(text(sql)), timeout=timeout_sec)
            columns = list(result.keys())
            raw_rows = result.mappings().fetchmany(self._max_rows + 1)
            truncated = len(raw_rows) > self._max_rows
            rows: list[dict[str, Any]] = [dict(r) for r in raw_rows[: self._max_rows]]

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return SQLExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=elapsed_ms,
        )

    async def close(self) -> None:
        await self._engine.dispose()


class PlatformMySQL:
    """Platform MySQL pool for audit logs and document incremental sync hashes."""

    def __init__(self, config: MySQLConfig) -> None:
        try:
            from sqlalchemy.ext.asyncio import create_async_engine
        except ImportError as exc:
            raise RuntimeError(
                "sqlalchemy[asyncio] and aiomysql are required in prod mode; install with `uv sync`"
            ) from exc

        self._engine = create_async_engine(
            config.platform_dsn,
            pool_size=5,
            max_overflow=5,
            pool_pre_ping=True,
        )

    async def ensure_tables(self) -> None:
        from sqlalchemy import text

        ddl = """
        CREATE TABLE IF NOT EXISTS doc_sync_registry (
            doc_id VARCHAR(128) PRIMARY KEY,
            content_hash VARCHAR(64) NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
        async with self._engine.begin() as conn:
            await conn.execute(text(ddl))

    async def get_doc_hash(self, doc_id: str) -> str | None:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            res = await conn.execute(
                text("SELECT content_hash FROM doc_sync_registry WHERE doc_id = :doc_id"),
                {"doc_id": doc_id},
            )
            row = res.first()
            return str(row[0]) if row else None

    async def save_doc_hash(self, doc_id: str, content_hash: str) -> None:
        from sqlalchemy import text

        sql = """
        INSERT INTO doc_sync_registry (doc_id, content_hash)
        VALUES (:doc_id, :content_hash)
        ON DUPLICATE KEY UPDATE content_hash = VALUES(content_hash)
        """
        async with self._engine.begin() as conn:
            await conn.execute(text(sql), {"doc_id": doc_id, "content_hash": content_hash})

    async def close(self) -> None:
        await self._engine.dispose()
