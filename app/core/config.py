"""Typed application settings loaded from environment variables."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field


def _maybe_load_dotenv() -> None:
    """Load .env file if python-dotenv is installed without failing in minimal envs."""
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        return


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


class LLMConfig(BaseModel):
    base_url: str = "http://10.0.0.10:8000/v1"
    api_key: str = "internal-vllm-key"
    model: str = "deepseek-v4.1-flash"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout_sec: float = 60.0
    json_repair_retries: int = 2


class BGEConfig(BaseModel):
    embed_url: str = "http://10.0.0.11:8001/embed"
    embed_model: str = "BAAI/bge-m3"
    rerank_url: str = "http://10.0.0.12:8002/rerank"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    timeout_sec: float = 15.0
    batch_size: int = 16


class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    api_key: str | None = None
    rag_collection: str = "rag_docs"
    schema_collection: str = "sql_schemas"
    fewshot_collection: str = "sql_fewshots"
    dense_dim: int = 1024


class MySQLConfig(BaseModel):
    business_dsn: str = (
        "mysql+aiomysql://agent_ro:readonly_pass@localhost:3306/biz_analytics?charset=utf8mb4"
    )
    platform_dsn: str = (
        "mysql+aiomysql://agent_plat:plat_pass@localhost:3307/agent_platform?charset=utf8mb4"
    )
    query_timeout_ms: int = 5000
    pool_size: int = 10
    max_overflow: int = 10


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    llm_max_concurrency: int = 16
    cache_ttl_sec: int = 300
    thread_lock_ttl_ms: int = 30000


class RAGConfig(BaseModel):
    coarse_top_k: int = 30
    rerank_top_n: int = 5
    rerank_threshold: float = 0.35
    parent_max_chars: int = 1600
    child_max_chars: int = 450
    child_overlap_chars: int = 60


class SQLGuardConfig(BaseModel):
    max_rows: int = 200
    max_retries: int = 3
    explain_max_rows: int = 500_000
    fewshot_threshold: float = 0.72
    schema_top_k: int = 6
    fewshot_top_k: int = 3
    preview_rows: int = 20


class ContextConfig(BaseModel):
    recent_turns: int = 4
    summary_trigger_messages: int = 10
    max_rag_context_chars: int = 6000
    max_graph_steps: int = 8


class AppSettings(BaseModel):
    app_mode: Literal["mock", "prod"] = "mock"
    app_name: str = "dept-ai-agent"
    log_level: str = "INFO"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    bge: BGEConfig = Field(default_factory=BGEConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    mysql: MySQLConfig = Field(default_factory=MySQLConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    sql: SQLGuardConfig = Field(default_factory=SQLGuardConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)

    @classmethod
    def from_env(cls) -> "AppSettings":
        _maybe_load_dotenv()
        mode_raw = os.getenv("APP_MODE", "mock").lower()
        app_mode: Literal["mock", "prod"] = "prod" if mode_raw == "prod" else "mock"

        return cls(
            app_mode=app_mode,
            app_name=os.getenv("APP_NAME", "dept-ai-agent"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            llm=LLMConfig(
                base_url=os.getenv("LLM_BASE_URL", "http://10.0.0.10:8000/v1"),
                api_key=os.getenv("LLM_API_KEY", "internal-vllm-key"),
                model=os.getenv("LLM_MODEL", "deepseek-v4.1-flash"),
                temperature=_env_float("LLM_TEMPERATURE", 0.1),
                max_tokens=_env_int("LLM_MAX_TOKENS", 2048),
                timeout_sec=_env_float("LLM_TIMEOUT_SEC", 60.0),
            ),
            bge=BGEConfig(
                embed_url=os.getenv("BGE_EMBED_URL", "http://10.0.0.11:8001/embed"),
                embed_model=os.getenv("BGE_EMBED_MODEL", "BAAI/bge-m3"),
                rerank_url=os.getenv("BGE_RERANK_URL", "http://10.0.0.12:8002/rerank"),
                rerank_model=os.getenv("BGE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
                timeout_sec=_env_float("BGE_TIMEOUT_SEC", 15.0),
            ),
            qdrant=QdrantConfig(
                url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                api_key=os.getenv("QDRANT_API_KEY") or None,
                rag_collection=os.getenv("QDRANT_RAG_COLLECTION", "rag_docs"),
                schema_collection=os.getenv("QDRANT_SCHEMA_COLLECTION", "sql_schemas"),
                fewshot_collection=os.getenv("QDRANT_FEWSHOT_COLLECTION", "sql_fewshots"),
            ),
            mysql=MySQLConfig(
                business_dsn=os.getenv(
                    "BIZ_MYSQL_DSN",
                    "mysql+aiomysql://agent_ro:readonly_pass@localhost:3306/biz_analytics?charset=utf8mb4",
                ),
                platform_dsn=os.getenv(
                    "PLATFORM_MYSQL_DSN",
                    "mysql+aiomysql://agent_plat:plat_pass@localhost:3307/agent_platform?charset=utf8mb4",
                ),
                query_timeout_ms=_env_int("BIZ_MYSQL_TIMEOUT_MS", 5000),
            ),
            redis=RedisConfig(
                url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                llm_max_concurrency=_env_int("LLM_MAX_CONCURRENCY", 16),
                cache_ttl_sec=_env_int("CACHE_TTL_SEC", 300),
                thread_lock_ttl_ms=_env_int("THREAD_LOCK_TTL_MS", 30000),
            ),
            rag=RAGConfig(
                coarse_top_k=_env_int("RAG_COARSE_TOP_K", 30),
                rerank_top_n=_env_int("RAG_RERANK_TOP_N", 5),
                rerank_threshold=_env_float("RAG_RERANK_THRESHOLD", 0.35),
            ),
            sql=SQLGuardConfig(
                max_rows=_env_int("SQL_MAX_ROWS", 200),
                max_retries=_env_int("SQL_MAX_RETRIES", 3),
                explain_max_rows=_env_int("SQL_EXPLAIN_MAX_ROWS", 500_000),
                fewshot_threshold=_env_float("SQL_FEWSHOT_THRESHOLD", 0.72),
            ),
            context=ContextConfig(
                recent_turns=_env_int("CONTEXT_RECENT_TURNS", 4),
                summary_trigger_messages=_env_int("CONTEXT_SUMMARY_TRIGGER_MSGS", 10),
            ),
        )
