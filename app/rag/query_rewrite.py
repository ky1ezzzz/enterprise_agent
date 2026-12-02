"""Conditional multi-turn Query Rewriter with dual-query safeguard against drift."""

from __future__ import annotations

from app.core.interfaces import LLMClient

_REFERENTIAL_MARKERS = (
    "那",
    "它",
    "他",
    "她",
    "这个",
    "那个",
    "这些",
    "那些",
    "上面",
    "刚才",
    "呢",
    "怎么算",
    "多少",
)


class QueryRewriter:
    """Rewrites short/coreferential follow-ups while keeping standalone queries untouched."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    @staticmethod
    def needs_rewrite(query: str, history: list[dict[str, str]]) -> bool:
        if not history:
            return False
        stripped = query.strip()
        if len(stripped) <= 14:
            return True
        return any(marker in stripped for marker in _REFERENTIAL_MARKERS)

    async def rewrite(
        self,
        query: str,
        history: list[dict[str, str]],
    ) -> list[str]:
        """Return deduplicated `[rewritten_query, original_query]` for recall safety."""
        original = query.strip()
        if not self.needs_rewrite(original, history):
            return [original]

        recent = history[-6:]
        hist_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:300]}" for m in recent
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是企业检索 Query 改写助手。请结合最近对话补全当前问题的指代和省略，"
                    "输出一句独立、清晰、适合知识库检索的问句。"
                    "严格约束：只补全明确出现过的实体与上下文，不要引入原文未提及的概念，只输出改写后的问句本身。"
                ),
            },
            {
                "role": "user",
                "content": f"近期对话：\n{hist_text}\n\n当前问题：{original}",
            },
        ]
        try:
            rewritten = (await self._llm.chat(messages, temperature=0.0, max_tokens=128)).strip()
        except Exception:
            return [original]

        if not rewritten or rewritten == original:
            return [original]
        # Dual-query safety: search with both rewritten and original queries.
        return [rewritten, original]
