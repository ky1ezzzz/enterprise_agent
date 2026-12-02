"""Final answer synthesis node with source citations, SQL transparency, and degradation."""

from __future__ import annotations

import json
from typing import Any

from app.core.interfaces import LLMClient
from app.graph.state import AgentState


def make_synthesize_node(llm: LLMClient):
    async def synthesize_node(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        rag_context = state.get("rag_context") or ""
        citations = state.get("citations") or []
        validated_sql = state.get("validated_sql") or ""
        data_summary = state.get("data_summary") or {}
        sql_error = state.get("sql_error") or ""
        degraded_reason = state.get("degraded_reason") or ""

        if not degraded_reason and sql_error:
            degraded_reason = f"数据库查询在重试后仍未成功（{sql_error}），已返回当前可用的口径信息。"

        prompt_parts = [f"用户问题：{query}"]
        if rag_context:
            prompt_parts.append(f"【授权知识库检索内容】:\n{rag_context}")
        if validated_sql and not sql_error:
            prompt_parts.append(f"【已执行的只读 SQL】:\n{validated_sql}")
        if data_summary:
            summary_for_llm = {
                "total_rows": data_summary.get("total_rows"),
                "numeric_stats": data_summary.get("numeric_stats"),
                "preview_rows": data_summary.get("preview_rows", [])[:10],
                "has_chart": bool(data_summary.get("chart")),
            }
            prompt_parts.append(
                f"【Python 统计汇总数据】:\n{json.dumps(summary_for_llm, ensure_ascii=False)}"
            )
        if degraded_reason:
            prompt_parts.append(f"【降级提示】:\n{degraded_reason}")

        messages = [
            {
                "role": "system",
                "content": (
                    "你是部门级私有化 AI 助手，专注于指标口径解答与只读数据分析。"
                    "请严格基于提供的【授权知识库检索内容】与【Python 统计汇总数据】作答，严禁编造数字或引用未检索到的制度；"
                    "若存在降级提示，请坦诚告知原因并展示已获取的部分信息。"
                ),
            },
            {"role": "user", "content": "\n\n".join(prompt_parts)},
        ]

        try:
            answer = await llm.chat(messages, temperature=0.1, max_tokens=1200)
        except Exception as exc:
            answer = f"当前大模型推理暂时不可用（{exc}）。"
            if data_summary:
                answer += f"\n\n已获取数据共 {data_summary.get('total_rows', 0)} 行。"

        if citations:
            refs = "\n".join(
                f"- [{c.get('doc_name')}]({c.get('source_url') or '#'}) — {c.get('section', '')}"
                for c in citations
            )
            answer = f"{answer}\n\n**参考文档来源**：\n{refs}"

        if validated_sql and not sql_error:
            answer = (
                f"{answer}\n\n<details>\n<summary>查看本次执行 SQL（只读校验通过）</summary>\n\n"
                f"```sql\n{validated_sql}\n```\n</details>"
            )

        updated_messages = list(state.get("messages") or [])
        updated_messages.append({"role": "assistant", "content": answer})

        return {
            "final_answer": answer,
            "degraded_reason": degraded_reason,
            "messages": updated_messages,
        }

    return synthesize_node
