"""LangGraph StateGraph builder: Intent Router -> RAG / Text-to-SQL / Composite RAG->SQL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.core.config import AppSettings
from app.core.context import ContextManager
from app.core.interfaces import LLMClient, SQLRunner
from app.graph.nodes.rag_node import make_rag_node
from app.graph.nodes.router import make_router_node
from app.graph.nodes.sql_nodes import (
    make_sql_execute_node,
    make_sql_generate_node,
    make_sql_postprocess_node,
    make_sql_retrieve_context_node,
    make_sql_validate_node,
)
from app.graph.nodes.synthesize import make_synthesize_node
from app.graph.state import AgentState
from app.rag.retriever import EnterpriseRAGRetriever
from app.sql.postprocessor import SQLPostProcessor
from app.sql.schema_retriever import SQLContextRetriever
from app.sql.validator import SQLValidator


@dataclass
class GraphDeps:
    settings: AppSettings
    llm: LLMClient
    context_manager: ContextManager
    rag_retriever: EnterpriseRAGRetriever
    sql_retriever: SQLContextRetriever
    sql_validator: SQLValidator
    sql_runner: SQLRunner
    sql_postprocessor: SQLPostProcessor


def _route_after_router(state: AgentState) -> str:
    intent = state.get("intent", "rag_only")
    if intent in ("rag_only", "rag_then_sql"):
        return "rag_retrieve"
    if intent == "sql_only":
        return "sql_retrieve_context"
    return "synthesize"


def _route_after_rag(state: AgentState) -> str:
    intent = state.get("intent", "rag_only")
    step_count = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", 8))
    if intent == "rag_then_sql" and step_count < max_steps:
        return "sql_retrieve_context"
    return "synthesize"


def _route_after_sql_generate(state: AgentState) -> str:
    step_count = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", 8))
    if state.get("needs_metric_rag") and not state.get("rag_done") and step_count < max_steps:
        return "rag_retrieve"
    if state.get("sql_error"):
        retries = int(state.get("sql_retry_count", 0))
        max_retries = int(state.get("max_sql_retries", 3))
        if retries < max_retries and step_count < max_steps:
            return "sql_generate"
        return "synthesize"
    return "sql_validate"


def _route_after_sql_validate(state: AgentState) -> str:
    if not state.get("sql_error"):
        return "sql_execute"
    retries = int(state.get("sql_retry_count", 0))
    max_retries = int(state.get("max_sql_retries", 3))
    step_count = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", 8))
    if retries < max_retries and step_count < max_steps:
        return "sql_generate"
    return "synthesize"


def _route_after_sql_execute(state: AgentState) -> str:
    if not state.get("sql_error"):
        return "sql_postprocess"
    retries = int(state.get("sql_retry_count", 0))
    max_retries = int(state.get("max_sql_retries", 3))
    step_count = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", 8))
    if retries < max_retries and step_count < max_steps:
        return "sql_generate"
    return "synthesize"


def build_agent_graph(deps: GraphDeps, checkpointer: Any = None):
    """Compile the StateGraph strictly covering RAG, MySQL Text-to-SQL, and RAG->SQL synergy."""
    builder = StateGraph(AgentState)

    builder.add_node(
        "router",
        make_router_node(
            deps.llm,
            deps.context_manager,
            max_steps=deps.settings.context.max_graph_steps,
            max_sql_retries=deps.settings.sql.max_retries,
        ),
    )
    builder.add_node("rag_retrieve", make_rag_node(deps.rag_retriever, deps.context_manager))
    builder.add_node(
        "sql_retrieve_context", make_sql_retrieve_context_node(deps.sql_retriever)
    )
    builder.add_node("sql_generate", make_sql_generate_node(deps.llm))
    builder.add_node("sql_validate", make_sql_validate_node(deps.sql_validator))
    builder.add_node("sql_execute", make_sql_execute_node(deps.sql_runner, deps.settings.sql))
    builder.add_node("sql_postprocess", make_sql_postprocess_node(deps.sql_postprocessor))
    builder.add_node("synthesize", make_synthesize_node(deps.llm))

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "rag_retrieve": "rag_retrieve",
            "sql_retrieve_context": "sql_retrieve_context",
            "synthesize": "synthesize",
        },
    )
    builder.add_conditional_edges(
        "rag_retrieve",
        _route_after_rag,
        {
            "sql_retrieve_context": "sql_retrieve_context",
            "synthesize": "synthesize",
        },
    )
    builder.add_edge("sql_retrieve_context", "sql_generate")
    builder.add_conditional_edges(
        "sql_generate",
        _route_after_sql_generate,
        {
            "rag_retrieve": "rag_retrieve",
            "sql_generate": "sql_generate",
            "sql_validate": "sql_validate",
            "synthesize": "synthesize",
        },
    )
    builder.add_conditional_edges(
        "sql_validate",
        _route_after_sql_validate,
        {
            "sql_execute": "sql_execute",
            "sql_generate": "sql_generate",
            "synthesize": "synthesize",
        },
    )
    builder.add_conditional_edges(
        "sql_execute",
        _route_after_sql_execute,
        {
            "sql_postprocess": "sql_postprocess",
            "sql_generate": "sql_generate",
            "synthesize": "synthesize",
        },
    )
    builder.add_edge("sql_postprocess", "synthesize")
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=checkpointer)
