"""Conversation context management: sliding window + rolling summary + payload compaction."""

from __future__ import annotations

from app.core.config import ContextConfig
from app.core.interfaces import LLMClient


class ContextManager:
    """Prevents context window bloat across multi-turn RAG & Text-to-SQL interactions."""

    def __init__(self, config: ContextConfig, llm: LLMClient) -> None:
        self._config = config
        self._llm = llm

    async def compress_history(
        self,
        messages: list[dict[str, str]],
        existing_summary: str = "",
    ) -> tuple[list[dict[str, str]], str]:
        """Keep the most recent N turns verbatim and roll older turns into a concise summary."""
        keep_count = self._config.recent_turns * 2
        if len(messages) <= self._config.summary_trigger_messages or len(messages) <= keep_count:
            return messages[-keep_count:] if len(messages) > keep_count else messages, existing_summary

        older = messages[:-keep_count]
        recent = messages[-keep_count:]

        formatted_older = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:500]}" for m in older
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "你是对话上下文压缩器。请把早期对话与已有摘要合并成简洁的中文摘要（不超过 300 字），"
                    "保留关键业务实体、时间范围、指标名称与权限/约束条件，忽略寒暄与冗余输出。"
                ),
            },
            {
                "role": "user",
                "content": f"已有摘要：{existing_summary or '无'}\n\n待压缩历史：\n{formatted_older}",
            },
        ]
        try:
            new_summary = await self._llm.chat(prompt, temperature=0.0, max_tokens=400)
            return recent, new_summary.strip()
        except Exception:
            # Degrade safely by keeping recent turns and retaining prior summary.
            return recent, existing_summary

    def compact_rag_context(self, chunks_text: list[str]) -> str:
        """Join recalled parent chunks up to configured character budget."""
        budget = self._config.max_rag_context_chars
        selected: list[str] = []
        used = 0
        for block in chunks_text:
            if used + len(block) > budget and selected:
                break
            selected.append(block[: max(200, budget - used)])
            used += len(selected[-1])
        return "\n\n---\n\n".join(selected)
