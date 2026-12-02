"""Private DeepSeek V4.1 Flash adapter via OpenAI-compatible vLLM/SGLang endpoint."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import LLMConfig

TModel = TypeVar("TModel", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_json_text(raw: str) -> str:
    """Strip markdown fences or surrounding prose to locate a JSON object."""
    text = raw.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class DeepSeekLLMClient:
    """Async client for private DeepSeek V4.1 Flash with Pydantic JSON repair loop."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is required in prod mode; install with `uv sync`"
            ) from exc

        self._config = config
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout_sec,
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        resp = await self._client.chat.completions.create(
            model=self._config.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self._config.temperature if temperature is None else temperature,
            max_tokens=self._config.max_tokens if max_tokens is None else max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[TModel],
        *,
        temperature: float = 0.0,
    ) -> TModel:
        """Request JSON matching `schema`, repairing malformed Flash outputs up to N retries."""
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        working_messages: list[dict[str, str]] = [
            *messages,
            {
                "role": "system",
                "content": (
                    "严格只输出合法的 JSON 对象（不要额外解释），必须符合如下 JSON Schema：\n"
                    f"{schema_hint}"
                ),
            },
        ]

        last_err: Exception | None = None
        last_raw = ""
        for attempt in range(self._config.json_repair_retries + 1):
            resp = await self._client.chat.completions.create(
                model=self._config.model,
                messages=working_messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=self._config.max_tokens,
                response_format={"type": "json_object"},
            )
            last_raw = (resp.choices[0].message.content or "").strip()
            candidate = _extract_json_text(last_raw)
            try:
                return schema.model_validate_json(candidate)
            except (ValidationError, ValueError) as exc:
                last_err = exc
                if attempt >= self._config.json_repair_retries:
                    break
                working_messages.append({"role": "assistant", "content": last_raw})
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"上一次输出未通过 JSON Schema 校验，错误信息：{exc}。"
                            "请直接修复并只返回合法 JSON 对象。"
                        ),
                    }
                )

        raise ValueError(
            f"DeepSeek structured output failed after retries: {last_err}; raw={last_raw[:200]}"
        )
