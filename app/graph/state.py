"""Global AgentState definition for LangGraph StateGraph."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    # Identity & session
    thread_id: str
    user_acl: dict[str, Any]
    query: str

    # Managed conversation memory
    messages: list[dict[str, str]]
    conversation_summary: str

    # Routing & loop control
    intent: Literal["rag_only", "sql_only", "rag_then_sql", "chitchat"]
    step_count: int
    max_steps: int

    # RAG branch
    rag_done: bool
    rewritten_queries: list[str]
    rag_context: str
    citations: list[dict[str, Any]]

    # Text-to-SQL branch
    recalled_schemas: list[dict[str, Any]]
    recalled_fewshots: list[dict[str, Any]]
    generated_sql: str
    validated_sql: str
    sql_error: str
    sql_retry_count: int
    max_sql_retries: int
    sql_result: dict[str, Any]
    data_summary: dict[str, Any]
    needs_metric_rag: bool

    # Final output & graceful degradation
    final_answer: str
    degraded_reason: str
