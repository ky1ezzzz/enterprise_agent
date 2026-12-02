"""In-memory mock infrastructure adapters allowing zero-dependency local execution & testing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, TypeVar

from pydantic import BaseModel

from app.core.schemas import (
    EmbeddingPair,
    ForeignKeyRef,
    RetrievedChunk,
    SparseVector,
    SQLExecutionResult,
    SQLFewShot,
    TableSchema,
    UserACL,
)

TModel = TypeVar("TModel", bound=BaseModel)


def _hash_embed(text: str, dim: int = 32) -> list[float]:
    vec = [0.0] * dim
    for i in range(max(1, len(text) - 1)):
        gram = text[i : i + 2]
        idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _char_sparse(text: str) -> SparseVector:
    weights: dict[int, float] = {}
    for i in range(max(1, len(text) - 1)):
        gram = text[i : i + 2]
        idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16) % 10000
        weights[idx] = weights.get(idx, 0.0) + 1.0
    indices = sorted(weights.keys())
    return SparseVector(indices=indices, values=[weights[i] for i in indices])


class MockEmbeddingClient:
    async def embed_texts(self, texts: list[str]) -> list[EmbeddingPair]:
        return [EmbeddingPair(dense=_hash_embed(t), sparse=_char_sparse(t)) for t in texts]


class MockRerankerClient:
    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        q_chars = set(query)
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            overlap = len(q_chars & set(doc))
            score = min(0.99, 0.35 + overlap / max(len(q_chars) + 4, 1))
            scored.append((idx, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


class MockVectorStore:
    """In-memory Qdrant simulator supporting ACL pre-filtering, RRF-like scoring, schemas & few-shots."""

    def __init__(self) -> None:
        self._rag_points: dict[str, dict[str, Any]] = {}
        self._schemas: list[TableSchema] = [
            TableSchema(
                table_name="dwd_orders",
                description="部门业务订单明细表，记录每笔交易订单金额、状态、部门及下单日期。",
                columns=[
                    {"name": "order_id", "type": "BIGINT", "comment": "订单主键"},
                    {"name": "dept_id", "type": "VARCHAR(32)", "comment": "归属部门ID"},
                    {"name": "order_status", "type": "VARCHAR(16)", "comment": "状态: PAID/COMPLETED/CANCELLED/REFUNDED"},
                    {"name": "pay_amount", "type": "DECIMAL(12,2)", "comment": "实付金额(元)"},
                    {"name": "is_deleted", "type": "TINYINT", "comment": "软删除标记: 0正常 1删除"},
                    {"name": "created_date", "type": "DATE", "comment": "下单日期"},
                ],
                enum_notes={
                    "order_status": "PAID=已支付, COMPLETED=已完成, CANCELLED=已取消, REFUNDED=已退款",
                    "is_deleted": "默认必须加 is_deleted = 0",
                },
                default_filters=["is_deleted = 0"],
                foreign_keys=[
                    ForeignKeyRef(column="dept_id", ref_table="dim_departments", ref_column="dept_id")
                ],
            ),
            TableSchema(
                table_name="dim_departments",
                description="部门维表，包含部门ID、部门名称与业务线负责人。",
                columns=[
                    {"name": "dept_id", "type": "VARCHAR(32)", "comment": "部门ID"},
                    {"name": "dept_name", "type": "VARCHAR(64)", "comment": "部门名称"},
                    {"name": "biz_line", "type": "VARCHAR(64)", "comment": "所属业务线"},
                ],
                foreign_keys=[],
            ),
            TableSchema(
                table_name="dwd_order_refunds",
                description="订单退款明细表，通过 order_id 关联 dwd_orders。",
                columns=[
                    {"name": "refund_id", "type": "BIGINT", "comment": "退款ID"},
                    {"name": "order_id", "type": "BIGINT", "comment": "关联订单ID"},
                    {"name": "refund_amount", "type": "DECIMAL(12,2)", "comment": "退款金额"},
                    {"name": "refund_date", "type": "DATE", "comment": "退款日期"},
                ],
                foreign_keys=[
                    ForeignKeyRef(column="order_id", ref_table="dwd_orders", ref_column="order_id")
                ],
            ),
        ]
        self._fewshots: list[SQLFewShot] = [
            SQLFewShot(
                question="统计各部门最近有效GMV总额",
                sql=(
                    "SELECT d.dept_name, SUM(o.pay_amount) AS gmv "
                    "FROM dwd_orders o JOIN dim_departments d ON o.dept_id = d.dept_id "
                    "WHERE o.is_deleted = 0 AND o.order_status IN ('PAID', 'COMPLETED') "
                    "GROUP BY d.dept_name ORDER BY gmv DESC LIMIT 50"
                ),
                notes="有效GMV口径: 仅统计 PAID/COMPLETED 且 is_deleted = 0",
                score=0.88,
            ),
            SQLFewShot(
                question="按天查看近期订单量和实付金额趋势",
                sql=(
                    "SELECT created_date, COUNT(*) AS order_cnt, SUM(pay_amount) AS total_amount "
                    "FROM dwd_orders WHERE is_deleted = 0 AND order_status IN ('PAID', 'COMPLETED') "
                    "GROUP BY created_date ORDER BY created_date ASC LIMIT 60"
                ),
                notes="趋势图按 created_date 升序",
                score=0.82,
            ),
        ]
        self._seed_default_docs()

    def _seed_default_docs(self) -> None:
        embedder = MockEmbeddingClient()
        docs = [
            {
                "point_id": "pt-gmv-1",
                "doc_id": "doc-metric-gmv",
                "doc_name": "部门业务指标口径规范_v2.md",
                "parent_id": "doc-metric-gmv#p0",
                "section": "1. 有效GMV口径定义",
                "child_text": "有效GMV指已支付或已完成订单实付金额之和，必须过滤 is_deleted = 0 且 order_status IN ('PAID','COMPLETED')，剔除退款与取消单。",
                "parent_text": (
                    "# 1. 有效GMV口径定义\n"
                    "部门统计有效GMV时，数据来源为 `dwd_orders.pay_amount`，过滤条件必须包含 "
                    "`is_deleted = 0` 且 `order_status IN ('PAID', 'COMPLETED')`，不包含已取消(CANCELLED)及已退款(REFUNDED)订单。"
                ),
                "dept_ids": [],
                "roles": [],
                "owner_id": "system",
                "is_public": True,
                "source_url": "wiki://metrics/gmv",
            },
            {
                "point_id": "pt-travel-1",
                "doc_id": "doc-policy-travel",
                "doc_name": "部门差旅报销制度.md",
                "parent_id": "doc-policy-travel#p0",
                "section": "2. 普通员工与高管住宿标准",
                "child_text": "一线城市普通员工出差住宿上限 500 元/晚；高管（P8+/总监及以上）住宿上限 1200 元/晚，需附电子发票。",
                "parent_text": (
                    "# 2. 普通员工与高管住宿标准\n"
                    "- 普通员工：一线城市住宿上限 500 元/晚，二线城市 380 元/晚。\n"
                    "- 高管人员：一线城市住宿上限 1200 元/晚，支持实报实销审批通道。"
                ),
                "dept_ids": ["dept_a"],
                "roles": ["employee"],
                "owner_id": "hr_admin",
                "is_public": False,
                "source_url": "wiki://hr/travel-policy",
            },
            {
                "point_id": "pt-exec-1",
                "doc_id": "doc-hr-exec",
                "doc_name": "高管专项激励方案(机密).md",
                "parent_id": "doc-hr-exec#p0",
                "section": "1. 年度奖金池分配",
                "child_text": "高管年度激励池按部门净利润 8% 计提，仅限 exec 角色与 hr 部门查阅。",
                "parent_text": "# 1. 年度奖金池分配\n高管年度激励池按部门净利润 8% 计提，归属机密薪酬制度。",
                "dept_ids": ["hr"],
                "roles": ["exec"],
                "owner_id": "hr_director",
                "is_public": False,
                "source_url": "wiki://hr/exec-bonus",
            },
        ]
        for d in docs:
            dense = _hash_embed(d["child_text"])
            sparse = _char_sparse(d["child_text"])
            d_copy = dict(d)
            self._rag_points[d["point_id"]] = {
                "dense": dense,
                "sparse_indices": sparse.indices,
                "sparse_values": sparse.values,
                "payload": d_copy,
            }
        _ = embedder

    @staticmethod
    def _acl_matches(payload: dict[str, Any], user_acl: UserACL) -> bool:
        if payload.get("is_public"):
            return True
        if payload.get("owner_id") and payload.get("owner_id") == user_acl.user_id:
            return True
        if set(payload.get("dept_ids", [])) & set(user_acl.dept_ids):
            return True
        if set(payload.get("roles", [])) & set(user_acl.roles):
            return True
        return False

    async def hybrid_search(
        self,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        user_acl: UserACL,
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        sparse_set = set(sparse_indices)
        results: list[RetrievedChunk] = []
        for pid, pt in self._rag_points.items():
            pl = pt["payload"]
            # Pre-filtering simulation: enforce ACL BEFORE scoring & top_k truncation.
            if not self._acl_matches(pl, user_acl):
                continue
            d_score = _cosine(dense, pt["dense"])
            s_overlap = len(sparse_set & set(pt["sparse_indices"]))
            s_score = s_overlap / max(len(sparse_set) + 1, 1)
            combined = 0.65 * d_score + 0.35 * s_score
            results.append(
                RetrievedChunk(
                    point_id=pid,
                    doc_id=pl["doc_id"],
                    doc_name=pl["doc_name"],
                    parent_id=pl["parent_id"],
                    section=pl.get("section", ""),
                    child_text=pl["child_text"],
                    parent_text=pl["parent_text"],
                    page=pl.get("page"),
                    score=round(combined, 4),
                    source_url=pl.get("source_url", ""),
                    dept_ids=list(pl.get("dept_ids", [])),
                    roles=list(pl.get("roles", [])),
                    owner_id=pl.get("owner_id", ""),
                    is_public=bool(pl.get("is_public", False)),
                )
            )
        results.sort(key=lambda c: c.score, reverse=True)
        return results[:top_k]

    async def upsert_rag_chunks(self, chunks: list[dict[str, Any]]) -> None:
        for ch in chunks:
            self._rag_points[ch["point_id"]] = {
                "dense": ch["dense"],
                "sparse_indices": ch["sparse_indices"],
                "sparse_values": ch["sparse_values"],
                "payload": ch["payload"],
            }

    async def delete_by_doc_id(self, doc_id: str) -> None:
        to_del = [pid for pid, pt in self._rag_points.items() if pt["payload"].get("doc_id") == doc_id]
        for pid in to_del:
            del self._rag_points[pid]

    async def set_doc_acl(
        self,
        doc_id: str,
        *,
        dept_ids: list[str],
        roles: list[str],
        owner_id: str,
        is_public: bool,
    ) -> None:
        for pt in self._rag_points.values():
            if pt["payload"].get("doc_id") == doc_id:
                pt["payload"]["dept_ids"] = list(dept_ids)
                pt["payload"]["roles"] = list(roles)
                pt["payload"]["owner_id"] = owner_id
                pt["payload"]["is_public"] = is_public

    async def search_schemas(
        self,
        dense: list[float],
        *,
        top_k: int,
        query_text: str = "",
    ) -> list[TableSchema]:
        scored: list[TableSchema] = []
        for s in self._schemas:
            text = f"{s.table_name} {s.description} " + " ".join(c["name"] for c in s.columns)
            score = _cosine(dense, _hash_embed(text))
            if "订单" in query_text or "GMV" in query_text.upper() or "金额" in query_text:
                if s.table_name == "dwd_orders":
                    score += 0.4
            if "部门" in query_text and s.table_name == "dim_departments":
                score += 0.35
            scored.append(s.model_copy(update={"score": round(score, 4)}))
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

    async def search_fewshots(
        self,
        dense: list[float],
        *,
        top_k: int,
        score_threshold: float,
        query_text: str = "",
    ) -> list[SQLFewShot]:
        matched: list[SQLFewShot] = []
        for fs in self._fewshots:
            score = _cosine(dense, _hash_embed(fs.question))
            if ("GMV" in query_text.upper() or "部门" in query_text) and "GMV" in fs.question:
                score = max(score, 0.85)
            if score >= score_threshold:
                matched.append(fs.model_copy(update={"score": round(score, 4)}))
        matched.sort(key=lambda x: x.score, reverse=True)
        return matched[:top_k]


class MockSQLRunner:
    """Simulates read-only MySQL execution with optional first-call error injection for testing."""

    def __init__(self, fail_once_pattern: str = "__FAIL_ONCE__") -> None:
        self.fail_once_pattern = fail_once_pattern
        self._failed_once = False

    async def explain(self, sql: str) -> int | None:
        if "FULL_SCAN_HUGE" in sql:
            return 2_000_000
        return 1200

    async def execute_readonly(self, sql: str) -> SQLExecutionResult:
        if self.fail_once_pattern in sql and not self._failed_once:
            self._failed_once = True
            raise RuntimeError("Unknown column 'wrong_col' in 'field list'")

        if "created_date" in sql:
            rows = [
                {"created_date": "2026-11-28", "order_cnt": 42, "total_amount": 18500.0},
                {"created_date": "2026-11-29", "order_cnt": 51, "total_amount": 22400.0},
                {"created_date": "2026-11-30", "order_cnt": 63, "total_amount": 29100.0},
            ]
            cols = ["created_date", "order_cnt", "total_amount"]
        else:
            rows = [
                {"dept_name": "电商增长部", "gmv": 158400.0},
                {"dept_name": "企业服务部", "gmv": 94200.0},
                {"dept_name": "创新业务部", "gmv": 41800.0},
            ]
            cols = ["dept_name", "gmv"]

        return SQLExecutionResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=False,
            execution_ms=12.4,
            explain_rows=1200,
        )


class MockDocSyncRegistry:
    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}

    async def get_doc_hash(self, doc_id: str) -> str | None:
        return self._hashes.get(doc_id)

    async def save_doc_hash(self, doc_id: str, content_hash: str) -> None:
        self._hashes[doc_id] = content_hash


class MockCoordinator:
    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._sem = asyncio.Semaphore(16)
        self._cache: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def acquire_thread_lock(self, thread_id: str) -> AsyncIterator[None]:
        lock = self._locks.setdefault(thread_id, asyncio.Lock())
        async with lock:
            yield

    @asynccontextmanager
    async def acquire_concurrency_slot(self) -> AsyncIterator[None]:
        async with self._sem:
            yield

    async def get_cache(self, key: str) -> dict[str, Any] | None:
        return self._cache.get(key)

    async def set_cache(self, key: str, value: dict[str, Any], ttl_sec: int) -> None:
        _ = ttl_sec
        self._cache[key] = value


class MockLLMClient:
    """Deterministic mock for DeepSeek V4.1 Flash covering routing, rewrite, SQL gen & synthesis."""

    def __init__(self) -> None:
        self.sql_attempts = 0

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        _ = (temperature, max_tokens)
        sys_prompt = messages[0]["content"] if messages else ""
        user_prompt = messages[-1]["content"] if messages else ""

        if "对话上下文压缩器" in sys_prompt:
            return "历史摘要：用户围绕部门业务指标口径与差旅制度进行了多轮咨询。"

        if "Query 改写" in sys_prompt:
            if "高管" in user_prompt:
                return "高管差旅报销住宿标准是多少"
            return user_prompt.splitlines()[-1].strip()

        # Final answer synthesis
        return (
            "已根据授权知识库与只读数据库为您汇总结果：\n\n"
            f"{user_prompt[:400]}"
        )

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[TModel],
        *,
        temperature: float = 0.0,
    ) -> TModel:
        _ = temperature
        user_content = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        schema_name = schema.__name__

        if schema_name == "RouterDecision":
            if any(k in user_content for k in ("GMV", "口径", "有效")) and any(
                k in user_content for k in ("各部门", "统计", "查询", "多少", "趋势")
            ):
                data = {"intent": "rag_then_sql", "reason": "需先查RAG明确有效GMV口径再查MySQL"}
            elif any(k in user_content for k in ("报销", "制度", "文档", "口径", "高管", "激励")):
                data = {"intent": "rag_only", "reason": "属于部门制度与口径知识检索"}
            elif any(k in user_content for k in ("订单", "SQL", "统计", "各部门", "趋势", "金额")):
                data = {"intent": "sql_only", "reason": "直接查询业务MySQL指标"}
            else:
                data = {"intent": "chitchat", "reason": "通用对话或寒暄"}
            return schema.model_validate(data)

        if schema_name == "SQLGenOutput":
            self.sql_attempts += 1
            if "__TRIGGER_SELF_HEAL__" in user_content and "Unknown column" not in user_content:
                sql = "SELECT wrong_col AS `__FAIL_ONCE__` FROM dwd_orders LIMIT 10"
            elif "趋势" in user_content or "按天" in user_content:
                sql = (
                    "SELECT created_date, COUNT(*) AS order_cnt, SUM(pay_amount) AS total_amount "
                    "FROM dwd_orders WHERE is_deleted = 0 AND order_status IN ('PAID', 'COMPLETED') "
                    "GROUP BY created_date ORDER BY created_date ASC"
                )
            else:
                sql = (
                    "SELECT d.dept_name, SUM(o.pay_amount) AS gmv "
                    "FROM dwd_orders o JOIN dim_departments d ON o.dept_id = d.dept_id "
                    "WHERE o.is_deleted = 0 AND o.order_status IN ('PAID', 'COMPLETED') "
                    "GROUP BY d.dept_name ORDER BY gmv DESC"
                )
            return schema.model_validate(
                {"sql": sql, "needs_metric_rag": False, "explanation": "按标准有效GMV口径生成只读查询"}
            )

        return schema.model_validate(json.loads("{}"))
