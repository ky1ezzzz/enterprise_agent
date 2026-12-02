"""Intent router node with context compression."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from app.core.context import ContextManager
from app.core.interfaces import LLMClient
from app.graph.state import AgentState


class RouterDecision(BaseModel):
    intent: Literal["rag_only", "sql_only", "rag_then_sql", "chitchat"]
    reason: str = ""


def make_router_node(llm: LLMClient, context_manager: ContextManager, max_steps: int, max_sql_retries: int):
    async def router_node(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        raw_messages = list(state.get("messages") or [])
        existing_summary = state.get("conversation_summary", "")

        compressed_msgs, new_summary = await context_manager.compress_history(
            raw_messages, existing_summary
        )
        # Append current user turn to sliding window.
        updated_messages = [*compressed_msgs, {"role": "user", "content": query}]

        hist_preview = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:200]}" for m in compressed_msgs[-4:]
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是部门级 AI Agent 的意图路由器。请根据用户问题判断执行路径：\n"
                    "- rag_only: 询问部门制度、流程、文档说明或纯指标口径解释；\n"
                    "- sql_only: 明确查询业务 MySQL 订单/销售/统计数据，且无需额外查文档口径；\n"
                    "- rag_then_sql: 既涉及业务口径/规则定义（如有效GMV、特殊过滤口径）又需要查 MySQL 出数；\n"
                    "- chitchat: 寒暄、感谢或与业务无关的通用问题。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"历史摘要：{new_summary or '无'}\n"
                    f"近期对话：\n{hist_preview or '无'}\n\n"
                    f"当前问题：{query}"
                ),
            },
        ]
        try:
            decision = await llm.chat_json(messages, RouterDecision, temperature=0.0)
            intent = decision.intent
        except Exception:
            intent = "rag_only"

        return {
            "intent": intent,
            "messages": updated_messages,
            "conversation_summary": new_summary,
            "step_count": 1,
            "max_steps": state.get("max_steps") or max_steps,
            "rag_done": False,
            "needs_metric_rag": False,
            "sql_retry_count": 0,
            "max_sql_retries": state.get("max_sql_retries") or max_sql_retries,
            "sql_error": "",
            "degraded_reason": "",
        }

    return router_node
