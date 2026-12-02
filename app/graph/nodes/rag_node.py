"""Enterprise RAG retrieval node."""

from __future__ import annotations

from typing import Any

from app.core.context import ContextManager
from app.core.schemas import UserACL
from app.graph.state import AgentState
from app.rag.retriever import EnterpriseRAGRetriever


def make_rag_node(retriever: EnterpriseRAGRetriever, context_manager: ContextManager):
    async def rag_retrieve_node(state: AgentState) -> dict[str, Any]:
        user_acl = UserACL.model_validate(state["user_acl"])
        history = list(state.get("messages") or [])[:-1]
        step_count = int(state.get("step_count", 0)) + 1

        try:
            out = await retriever.retrieve(state["query"], user_acl, history=history)
            compacted = context_manager.compact_rag_context(
                [out.context_text] if out.context_text else []
            )
            return {
                "step_count": step_count,
                "rag_done": True,
                "needs_metric_rag": False,
                "rewritten_queries": out.rewritten_queries,
                "rag_context": compacted,
                "citations": [c.model_dump() for c in out.citations],
            }
        except Exception as exc:
            return {
                "step_count": step_count,
                "rag_done": True,
                "needs_metric_rag": False,
                "rag_context": "",
                "citations": [],
                "degraded_reason": f"知识库检索服务异常，已降级处理：{exc}",
            }

    return rag_retrieve_node
