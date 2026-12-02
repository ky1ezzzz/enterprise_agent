"""Static SQL security validator: AST-first via sqlglot with strict read-only fallback."""

from __future__ import annotations

import re

from app.core.schemas import SQLValidationResult

_DANGEROUS_FUNCTIONS = {"SLEEP", "BENCHMARK", "LOAD_FILE", "GET_LOCK", "RELEASE_LOCK"}
_FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|CALL|EXEC|SET|SHOW|USE|LOCK|UNLOCK|INTO\s+OUTFILE|INTO\s+DUMPFILE)\b",
    re.IGNORECASE,
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"(?:--[^\r\n]*|#[^\r\n]*)")
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)(?:\s*,\s*(\d+))?\s*$", re.IGNORECASE)


class SQLValidator:
    """Validates generated MySQL SQL: single SELECT only, no dangerous ops, enforced LIMIT."""

    def __init__(self, max_rows: int = 200) -> None:
        self._max_rows = max_rows

    def validate(self, raw_sql: str) -> SQLValidationResult:
        cleaned = self._strip_markdown_fence(raw_sql).strip()
        if not cleaned:
            return SQLValidationResult(ok=False, error="SQL 为空")

        try:
            import sqlglot
            from sqlglot import exp

            return self._validate_with_sqlglot(cleaned, sqlglot, exp)
        except ImportError:
            return self._validate_fallback(cleaned)

    def _validate_with_sqlglot(self, sql: str, sqlglot: object, exp: object) -> SQLValidationResult:
        try:
            statements = sqlglot.parse(sql, read="mysql")  # type: ignore[attr-defined]
        except Exception as exc:
            return SQLValidationResult(ok=False, error=f"SQL 语法解析失败: {exc}", engine="sqlglot")

        statements = [s for s in statements if s is not None]
        if len(statements) != 1:
            return SQLValidationResult(
                ok=False,
                error="安全策略拦截：仅允许单条 SELECT 查询，禁止多语句拼接",
                engine="sqlglot",
            )

        stmt = statements[0]
        if not isinstance(stmt, (exp.Select, exp.Union)):  # type: ignore[attr-defined]
            return SQLValidationResult(
                ok=False,
                error=f"安全策略拦截：仅允许 SELECT 查询，禁止 {type(stmt).__name__}",
                engine="sqlglot",
            )

        # Walk AST to block INTO OUTFILE/DUMPFILE, DML/DDL nodes, and dangerous functions.
        for node in stmt.walk():
            if isinstance(node, exp.Into):  # type: ignore[attr-defined]
                return SQLValidationResult(
                    ok=False, error="安全策略拦截：禁止 INTO OUTFILE/DUMPFILE", engine="sqlglot"
                )
            if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter)):  # type: ignore[attr-defined]
                return SQLValidationResult(
                    ok=False, error="安全策略拦截：禁止包含写操作或 DDL 子句", engine="sqlglot"
                )
            if isinstance(node, exp.Anonymous):  # type: ignore[attr-defined]
                fn_name = str(node.name).upper()
                if fn_name in _DANGEROUS_FUNCTIONS:
                    return SQLValidationResult(
                        ok=False, error=f"安全策略拦截：禁止调用危险函数 {fn_name}()", engine="sqlglot"
                    )
            if isinstance(node, exp.Func):  # type: ignore[attr-defined]
                fn_name = (node.sql_name() if hasattr(node, "sql_name") else type(node).__name__).upper()
                if fn_name in _DANGEROUS_FUNCTIONS:
                    return SQLValidationResult(
                        ok=False, error=f"安全策略拦截：禁止调用危险函数 {fn_name}()", engine="sqlglot"
                    )

        # Strip comments and enforce LIMIT <= max_rows.
        stmt.comments = None
        limit_node = stmt.args.get("limit")
        if limit_node is None:
            stmt = stmt.limit(self._max_rows)
        else:
            try:
                limit_val = int(limit_node.expression.this)
                if limit_val > self._max_rows:
                    stmt = stmt.limit(self._max_rows)
            except Exception:
                stmt = stmt.limit(self._max_rows)

        normalized = stmt.sql(dialect="mysql", comments=False)
        return SQLValidationResult(ok=True, normalized_sql=normalized, engine="sqlglot")

    def _validate_fallback(self, sql: str) -> SQLValidationResult:
        """Strict fallback validator when sqlglot is not installed in minimal environments."""
        stripped = _BLOCK_COMMENT_RE.sub(" ", sql)
        stripped = _LINE_COMMENT_RE.sub(" ", stripped).strip()

        # Disallow trailing/embedded multiple statements.
        no_trailing = stripped.rstrip(";").strip()
        if ";" in self._mask_string_literals(no_trailing):
            return SQLValidationResult(
                ok=False,
                error="安全策略拦截：仅允许单条 SELECT 查询，禁止分号多语句注入",
                engine="fallback",
            )

        if not re.match(r"^(?:WITH\b|SELECT\b|\(\s*SELECT\b)", no_trailing, re.IGNORECASE):
            return SQLValidationResult(
                ok=False,
                error="安全策略拦截：仅允许 SELECT 查询",
                engine="fallback",
            )

        unquoted = self._mask_string_literals(no_trailing)
        kw_match = _FORBIDDEN_KEYWORDS_RE.search(unquoted)
        if kw_match:
            return SQLValidationResult(
                ok=False,
                error=f"安全策略拦截：检测到禁止关键字 {kw_match.group(1).upper()}",
                engine="fallback",
            )

        for fn in _DANGEROUS_FUNCTIONS:
            if re.search(rf"\b{fn}\s*\(", unquoted, re.IGNORECASE):
                return SQLValidationResult(
                    ok=False,
                    error=f"安全策略拦截：禁止调用危险函数 {fn}()",
                    engine="fallback",
                )

        # Enforce or cap LIMIT.
        lim_match = _LIMIT_RE.search(no_trailing)
        if lim_match:
            if lim_match.group(2) is not None:
                offset, count = int(lim_match.group(1)), int(lim_match.group(2))
                capped = min(count, self._max_rows)
                normalized = _LIMIT_RE.sub(f"LIMIT {offset}, {capped}", no_trailing)
            else:
                count = int(lim_match.group(1))
                capped = min(count, self._max_rows)
                normalized = _LIMIT_RE.sub(f"LIMIT {capped}", no_trailing)
        else:
            normalized = f"{no_trailing} LIMIT {self._max_rows}"

        return SQLValidationResult(ok=True, normalized_sql=normalized, engine="fallback")

    @staticmethod
    def _strip_markdown_fence(text: str) -> str:
        t = text.strip()
        if t.startswith("```"):
            lines = t.splitlines()
            if len(lines) >= 2:
                lines = lines[1:]
                if lines and lines[-1].strip().startswith("```"):
                    lines = lines[:-1]
                return "\n".join(lines).strip()
        return t

    @staticmethod
    def _mask_string_literals(sql: str) -> str:
        return re.sub(r"'([^'\\]|\\.)*'|\"([^\"\\]|\\.)*\"", "''", sql)
