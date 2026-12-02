"""MySQL Text-to-SQL nodes: context retrieval, generation, AST validation, execution, post-process."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from app.core.config import SQLGuardConfig
from app.core.interfaces import LLMClient, SQLRunner
from app.core.schemas import SQLExecutionResult
from app.graph.state import AgentState
from app.sql.postprocessor import SQLPostProcessor
from app.sql.schema_retriever import SQLContextRetriever
from app.sql.validator import SQLValidator


class SQLGenOutput(BaseModel):
    sql: str = ""
    needs_metric_rag: bool = False
    explanation: str = ""


def make_sql_retrieve_context_node(schema_retriever: SQLContextRetriever):
    async def sql_retrieve_context_node(state: AgentState) -> dict[str, Any]:
        step_count = int(state.get("step_count", 0)) + 1
        try:
            bundle = await schema_retriever.retrieve(state["query"])
            return {
                "step_count": step_count,
                "recalled_schemas": [s.model_dump() for s in bundle.schemas],
                "recalled_fewshots": [f.model_dump() for f in bundle.fewshots],
            }
        except Exception as exc:
            return {
                "step_count": step_count,
                "recalled_schemas": [],
                "recalled_fewshots": [],
                "degraded_reason": f"Schema 检索异常：{exc}",
            }

    return sql_retrieve_context_node


def make_sql_generate_node(llm: LLMClient):
    async def sql_generate_node(state: AgentState) -> dict[str, Any]:
        step_count = int(state.get("step_count", 0)) + 1
        schemas_text = json.dumps(state.get("recalled_schemas") or [], ensure_ascii=False, indent=2)
        fewshots_text = json.dumps(
            state.get("recalled_fewshots") or [], ensure_ascii=False, indent=2
        )
        rag_context = state.get("rag_context") or "无额外业务口径文档"
        prev_sql = state.get("generated_sql") or ""
        sql_error = state.get("sql_error") or ""

        retry_hint = ""
        if sql_error:
            retry_hint = (
                f"\n\n【上次 SQL 校验/执行失败，请针对性修正】\n"
                f"失败 SQL：{prev_sql}\n"
                f"报错信息：{sql_error}\n"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是严谨的 MySQL Text-to-SQL 专家。请仅生成单条只读 SELECT 语句：\n"
                    "1. 严格使用提供的表结构、枚举说明与默认过滤条件（如 is_deleted = 0）；\n"
                    "2. 如果提供了【业务口径文档】，必须把其中的过滤口径写进 WHERE；\n"
                    "3. 如果问题里的业务指标含义模糊且尚未检索口径文档，可设 needs_metric_rag=true；\n"
                    "4. Few-shot 示例仅作表关联与口径参考，严格以当前用户问题为准。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{state['query']}\n\n"
                    f"【业务口径文档】:\n{rag_context}\n\n"
                    f"【候选表 Schema (含外键与枚举)】:\n{schemas_text}\n\n"
                    f"【高置信历史 SQL Few-shot】:\n{fewshots_text}"
                    f"{retry_hint}"
                ),
            },
        ]
        try:
            out = await llm.chat_json(messages, SQLGenOutput, temperature=0.0)
            return {
                "step_count": step_count,
                "generated_sql": out.sql,
                "needs_metric_rag": bool(out.needs_metric_rag and not state.get("rag_done")),
                "sql_error": "",
            }
        except Exception as exc:
            retries = int(state.get("sql_retry_count", 0)) + 1
            return {
                "step_count": step_count,
                "generated_sql": "",
                "needs_metric_rag": False,
                "sql_error": f"SQL 生成失败：{exc}",
                "sql_retry_count": retries,
            }

    return sql_generate_node


def make_sql_validate_node(validator: SQLValidator):
    async def sql_validate_node(state: AgentState) -> dict[str, Any]:
        step_count = int(state.get("step_count", 0)) + 1
        raw_sql = state.get("generated_sql", "")
        res = validator.validate(raw_sql)
        if res.ok:
            return {
                "step_count": step_count,
                "validated_sql": res.normalized_sql,
                "sql_error": "",
            }
        retries = int(state.get("sql_retry_count", 0)) + 1
        return {
            "step_count": step_count,
            "validated_sql": "",
            "sql_error": res.error,
            "sql_retry_count": retries,
        }

    return sql_validate_node


def make_sql_execute_node(runner: SQLRunner, sql_config: SQLGuardConfig):
    async def sql_execute_node(state: AgentState) -> dict[str, Any]:
        step_count = int(state.get("step_count", 0)) + 1
        sql = state.get("validated_sql", "")
        try:
            est_rows = await runner.explain(sql)
            if est_rows is not None and est_rows > sql_config.explain_max_rows:
                retries = int(state.get("sql_retry_count", 0)) + 1
                return {
                    "step_count": step_count,
                    "sql_error": (
                        f"EXPLAIN 预估扫描行数过大 ({est_rows} > {sql_config.explain_max_rows})，"
                        "请补充时间范围或过滤条件以利用索引"
                    ),
                    "sql_retry_count": retries,
                }
            exec_res = await runner.execute_readonly(sql)
            exec_res = exec_res.model_copy(update={"explain_rows": est_rows})
            return {
                "step_count": step_count,
                "sql_result": exec_res.model_dump(),
                "sql_error": "",
            }
        except Exception as exc:
            retries = int(state.get("sql_retry_count", 0)) + 1
            return {
                "step_count": step_count,
                "sql_error": f"MySQL 执行报错：{exc}",
                "sql_retry_count": retries,
            }

    return sql_execute_node


def make_sql_postprocess_node(postprocessor: SQLPostProcessor):
    async def sql_postprocess_node(state: AgentState) -> dict[str, Any]:
        step_count = int(state.get("step_count", 0)) + 1
        raw_res = state.get("sql_result")
        if not raw_res:
            return {"step_count": step_count}
        exec_res = SQLExecutionResult.model_validate(raw_res)
        summary = postprocessor.summarize(exec_res, question=state["query"])
        return {
            "step_count": step_count,
            "data_summary": summary.model_dump(),
        }

    return sql_postprocess_node
