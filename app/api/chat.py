"""Chat SSE streaming and thread checkpoint inspection endpoints."""

from __future__ import annotations

import hashlib
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.deps import AppContainer, get_container, get_current_user_acl
from app.core.schemas import ChatRequest, SSEEvent, UserACL

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

_NODE_STAGE_LABELS = {
    "router": "正在识别意图并整理上下文...",
    "rag_retrieve": "正在检索部门授权知识库...",
    "sql_retrieve_context": "正在召回 MySQL 表结构与口径示例...",
    "sql_generate": "正在生成只读 SQL 查询...",
    "sql_validate": "正在执行 SQL 安全语法校验...",
    "sql_execute": "正在查询只读业务数据库...",
    "sql_postprocess": "正在统计结果并生成图表配置...",
    "synthesize": "正在汇总最终回答...",
}


def _build_cache_key(user_acl: UserACL, query: str) -> str:
    q_norm = " ".join(query.strip().lower().split())
    q_hash = hashlib.sha256(q_norm.encode("utf-8")).hexdigest()[:16]
    return f"{user_acl.cache_scope_key()}:{q_hash}"


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    user_acl: UserACL = Depends(get_current_user_acl),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    """Execute the LangGraph workflow with Redis thread lock, ACL-scoped cache, and SSE output."""
    cache_key = _build_cache_key(user_acl, body.query)

    async def event_generator() -> AsyncIterator[str]:
        try:
            # 1. Permission-scoped cache lookup (fast path for single-turn FAQ / repeated metrics).
            cached = await container.coordinator.get_cache(cache_key)
            if cached:
                yield SSEEvent(
                    event="status", data={"node": "cache", "message": "命中权限隔离缓存"}
                ).to_sse_frame()
                if cached.get("citations"):
                    yield SSEEvent(
                        event="citations", data={"citations": cached["citations"]}
                    ).to_sse_frame()
                if cached.get("validated_sql"):
                    yield SSEEvent(
                        event="sql", data={"sql": cached["validated_sql"]}
                    ).to_sse_frame()
                if cached.get("chart"):
                    yield SSEEvent(event="chart", data={"chart": cached["chart"]}).to_sse_frame()
                yield SSEEvent(
                    event="answer", data={"content": cached.get("final_answer", "")}
                ).to_sse_frame()
                yield SSEEvent(
                    event="done", data={"thread_id": body.thread_id, "cached": True}
                ).to_sse_frame()
                return

            # 2. Acquire per-thread distributed lock + GPU concurrency slot.
            async with container.coordinator.acquire_thread_lock(body.thread_id):
                async with container.coordinator.acquire_concurrency_slot():
                    config = {"configurable": {"thread_id": body.thread_id}}
                    initial_input: dict[str, Any] = {
                        "thread_id": body.thread_id,
                        "user_acl": user_acl.model_dump(),
                        "query": body.query,
                    }

                    final_payload: dict[str, Any] = {}
                    async for update in container.graph.astream(
                        initial_input, config=config, stream_mode="updates"
                    ):
                        if await request.is_disconnected():
                            return
                        for node_name, node_state in update.items():
                            label = _NODE_STAGE_LABELS.get(node_name, f"执行节点 {node_name}")
                            yield SSEEvent(
                                event="status", data={"node": node_name, "message": label}
                            ).to_sse_frame()

                            if node_name == "rag_retrieve" and node_state.get("citations"):
                                final_payload["citations"] = node_state["citations"]
                                yield SSEEvent(
                                    event="citations",
                                    data={"citations": node_state["citations"]},
                                ).to_sse_frame()

                            if node_name == "sql_validate" and node_state.get("validated_sql"):
                                final_payload["validated_sql"] = node_state["validated_sql"]
                                yield SSEEvent(
                                    event="sql", data={"sql": node_state["validated_sql"]}
                                ).to_sse_frame()

                            if node_name == "sql_postprocess":
                                summary = node_state.get("data_summary") or {}
                                if summary.get("chart"):
                                    final_payload["chart"] = summary["chart"]
                                    yield SSEEvent(
                                        event="chart", data={"chart": summary["chart"]}
                                    ).to_sse_frame()

                            if node_name == "synthesize":
                                final_payload["final_answer"] = node_state.get("final_answer", "")
                                yield SSEEvent(
                                    event="answer",
                                    data={
                                        "content": final_payload["final_answer"],
                                        "degraded_reason": node_state.get("degraded_reason", ""),
                                    },
                                ).to_sse_frame()

                    if final_payload.get("final_answer") and not final_payload.get("degraded_reason"):
                        await container.coordinator.set_cache(
                            cache_key,
                            final_payload,
                            ttl_sec=container.settings.redis.cache_ttl_sec,
                        )
                    yield SSEEvent(
                        event="done", data={"thread_id": body.thread_id, "cached": False}
                    ).to_sse_frame()
        except Exception as exc:
            yield SSEEvent(event="error", data={"message": str(exc)}).to_sse_frame()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{thread_id}/state")
async def get_thread_state(
    thread_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Inspect persisted LangGraph checkpoint state for a conversation thread."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await container.graph.aget_state(config)
    if snapshot is None or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")
    values = snapshot.values
    return {
        "thread_id": thread_id,
        "intent": values.get("intent"),
        "conversation_summary": values.get("conversation_summary", ""),
        "message_count": len(values.get("messages") or []),
        "validated_sql": values.get("validated_sql", ""),
        "citations_count": len(values.get("citations") or []),
    }
