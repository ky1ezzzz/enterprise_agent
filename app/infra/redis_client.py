"""Redis coordinator: thread_id distributed lock, GPU concurrency guard, and ACL-scoped cache."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from app.core.config import RedisConfig

_RELEASE_LOCK_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


class RedisCoordinator:
    """Protects LangGraph thread state, vLLM concurrency, and permission-isolated cache."""

    def __init__(self, config: RedisConfig) -> None:
        try:
            import redis.asyncio as aioredis
        except ImportError as exc:
            raise RuntimeError("redis is required in prod mode; install with `uv sync`") from exc

        self._config = config
        self._redis = aioredis.from_url(config.url, decode_responses=True)
        self._semaphore = asyncio.Semaphore(config.llm_max_concurrency)

    @asynccontextmanager
    async def acquire_thread_lock(self, thread_id: str) -> AsyncIterator[None]:
        """Serialize concurrent writes to the same conversation thread_id."""
        key = f"agent:lock:thread:{thread_id}"
        token = uuid.uuid4().hex
        acquired = False
        for _ in range(30):
            acquired = bool(
                await self._redis.set(key, token, nx=True, px=self._config.thread_lock_ttl_ms)
            )
            if acquired:
                break
            await asyncio.sleep(0.1)

        if not acquired:
            raise TimeoutError(f"Conversation thread '{thread_id}' is busy; please retry.")

        try:
            yield
        finally:
            await self._redis.eval(_RELEASE_LOCK_LUA, 1, key, token)  # type: ignore[misc]

    @asynccontextmanager
    async def acquire_concurrency_slot(self) -> AsyncIterator[None]:
        """Bound concurrent requests hitting the private vLLM/DeepSeek server."""
        await self._semaphore.acquire()
        try:
            yield
        finally:
            self._semaphore.release()

    async def get_cache(self, key: str) -> dict[str, Any] | None:
        raw = await self._redis.get(f"agent:cache:{key}")
        if not raw:
            return None
        return json.loads(raw)

    async def set_cache(self, key: str, value: dict[str, Any], ttl_sec: int) -> None:
        await self._redis.set(
            f"agent:cache:{key}",
            json.dumps(value, ensure_ascii=False, default=str),
            ex=ttl_sec,
        )

    async def close(self) -> None:
        await self._redis.aclose()
