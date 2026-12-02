"""Dynamic Schema retrieval with 1-hop FK/bridge-table completion and thresholded Few-shots."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import SQLGuardConfig
from app.core.interfaces import EmbeddingClient, VectorStore
from app.core.schemas import ForeignKeyRef, SQLFewShot, TableSchema


class SchemaGraph:
    """Maintains table metadata and FK adjacency for 1-hop join/bridge table completion."""

    def __init__(self, tables: list[TableSchema] | None = None) -> None:
        self._tables: dict[str, TableSchema] = {}
        self._adj: dict[str, set[str]] = {}
        if tables:
            for t in tables:
                self.register(t)

    def register(self, schema: TableSchema) -> None:
        self._tables[schema.table_name] = schema
        neighbors = self._adj.setdefault(schema.table_name, set())
        for fk in schema.foreign_keys:
            neighbors.add(fk.ref_table)
            self._adj.setdefault(fk.ref_table, set()).add(schema.table_name)

    def expand_one_hop(self, recalled: list[TableSchema]) -> list[TableSchema]:
        """Ensure related dimension/bridge tables referenced by FKs are included."""
        by_name: dict[str, TableSchema] = {t.table_name: t for t in recalled}
        for t in recalled:
            self.register(t)

        for name in list(by_name.keys()):
            for neighbor in self._adj.get(name, set()):
                if neighbor not in by_name and neighbor in self._tables:
                    by_name[neighbor] = self._tables[neighbor]
        return list(by_name.values())

    @classmethod
    def default_department_graph(cls) -> "SchemaGraph":
        """Pre-registered FK metadata for core departmental analytics tables."""
        return cls(
            [
                TableSchema(
                    table_name="dwd_orders",
                    description="部门业务订单明细表",
                    columns=[
                        {"name": "order_id", "type": "BIGINT", "comment": "订单主键"},
                        {"name": "dept_id", "type": "VARCHAR(32)", "comment": "部门ID"},
                        {"name": "order_status", "type": "VARCHAR(16)", "comment": "订单状态"},
                        {"name": "pay_amount", "type": "DECIMAL(12,2)", "comment": "实付金额"},
                        {"name": "is_deleted", "type": "TINYINT", "comment": "软删除标记"},
                        {"name": "created_date", "type": "DATE", "comment": "下单日期"},
                    ],
                    enum_notes={
                        "order_status": "PAID/COMPLETED/CANCELLED/REFUNDED",
                        "is_deleted": "0=有效, 1=已删除",
                    },
                    default_filters=["is_deleted = 0"],
                    foreign_keys=[
                        ForeignKeyRef(column="dept_id", ref_table="dim_departments", ref_column="dept_id")
                    ],
                ),
                TableSchema(
                    table_name="dim_departments",
                    description="部门维表",
                    columns=[
                        {"name": "dept_id", "type": "VARCHAR(32)", "comment": "部门ID"},
                        {"name": "dept_name", "type": "VARCHAR(64)", "comment": "部门名称"},
                        {"name": "biz_line", "type": "VARCHAR(64)", "comment": "业务线"},
                    ],
                ),
                TableSchema(
                    table_name="dwd_order_refunds",
                    description="订单退款明细表",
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
        )


@dataclass
class SQLContextBundle:
    schemas: list[TableSchema]
    fewshots: list[SQLFewShot]


class SQLContextRetriever:
    """Retrieves relevant MySQL schemas (+1-hop FK tables) and high-confidence Few-shots."""

    def __init__(
        self,
        config: SQLGuardConfig,
        embedder: EmbeddingClient,
        vector_store: VectorStore,
        schema_graph: SchemaGraph | None = None,
    ) -> None:
        self._config = config
        self._embedder = embedder
        self._vector_store = vector_store
        self._graph = schema_graph or SchemaGraph.default_department_graph()

    async def retrieve(self, query: str) -> SQLContextBundle:
        emb = (await self._embedder.embed_texts([query]))[0]
        recalled_schemas = await self._vector_store.search_schemas(
            emb.dense,
            top_k=self._config.schema_top_k,
            query_text=query,
        )
        expanded_schemas = self._graph.expand_one_hop(recalled_schemas)
        fewshots = await self._vector_store.search_fewshots(
            emb.dense,
            top_k=self._config.fewshot_top_k,
            score_threshold=self._config.fewshot_threshold,
            query_text=query,
        )
        return SQLContextBundle(schemas=expanded_schemas, fewshots=fewshots)
