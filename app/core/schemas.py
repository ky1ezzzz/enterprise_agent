"""Domain Pydantic schemas shared across API, Graph, RAG, SQL, and Infra layers."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class UserACL(BaseModel):
    """Caller identity and authorization attributes used for RAG pre-filtering & scoped cache."""

    user_id: str
    dept_ids: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)

    def cache_scope_key(self) -> str:
        """Deterministic permission fingerprint so cached answers never leak across ACL boundaries."""
        payload = {
            "depts": sorted(set(self.dept_ids)),
            "roles": sorted(set(self.roles)),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:16]


class ChatRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    stream: bool = True


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    doc_name: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    source_url: str = ""
    dept_ids: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    owner_id: str = ""
    is_public: bool = False


class ACLUpdateRequest(BaseModel):
    dept_ids: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    owner_id: str = ""
    is_public: bool = False


class SparseVector(BaseModel):
    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


class EmbeddingPair(BaseModel):
    dense: list[float]
    sparse: SparseVector


class Citation(BaseModel):
    doc_id: str
    doc_name: str
    section: str = ""
    page: int | None = None
    score: float = 0.0
    snippet: str = ""
    source_url: str = ""


class RetrievedChunk(BaseModel):
    point_id: str
    doc_id: str
    doc_name: str
    parent_id: str
    section: str = ""
    child_text: str
    parent_text: str
    page: int | None = None
    score: float = 0.0
    source_url: str = ""
    dept_ids: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    owner_id: str = ""
    is_public: bool = False


class ForeignKeyRef(BaseModel):
    column: str
    ref_table: str
    ref_column: str


class TableSchema(BaseModel):
    table_name: str
    description: str
    columns: list[dict[str, str]] = Field(default_factory=list)
    enum_notes: dict[str, str] = Field(default_factory=dict)
    default_filters: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyRef] = Field(default_factory=list)
    score: float = 0.0


class SQLFewShot(BaseModel):
    question: str
    sql: str
    notes: str = ""
    score: float = 0.0


class SQLValidationResult(BaseModel):
    ok: bool
    normalized_sql: str = ""
    error: str = ""
    engine: Literal["sqlglot", "fallback"] = "sqlglot"


class SQLExecutionResult(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_ms: float = 0.0
    explain_rows: int | None = None


class ChartSpec(BaseModel):
    chart_type: Literal["line", "bar", "pie"]
    title: str
    echarts_option: dict[str, Any]


class DataSummary(BaseModel):
    total_rows: int
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    numeric_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    chart: ChartSpec | None = None


class SSEEvent(BaseModel):
    event: Literal["status", "citations", "sql", "chart", "answer", "done", "error"]
    data: dict[str, Any]

    def to_sse_frame(self) -> str:
        payload = json.dumps(self.data, ensure_ascii=False, default=str)
        return f"event: {self.event}\ndata: {payload}\n\n"
