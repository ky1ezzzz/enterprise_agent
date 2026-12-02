"""Python-side SQL result post-processing: statistics summary & ECharts JSON generation."""

from __future__ import annotations

from typing import Any

from app.core.schemas import ChartSpec, DataSummary, SQLExecutionResult


class SQLPostProcessor:
    """Computes aggregations in Python and builds ECharts config without LLM hallucinating rows."""

    def __init__(self, preview_rows: int = 20) -> None:
        self._preview_rows = preview_rows

    def summarize(self, result: SQLExecutionResult, question: str = "") -> DataSummary:
        rows = result.rows
        preview = rows[: self._preview_rows]
        numeric_stats = self._compute_numeric_stats(result.columns, rows)
        chart = self._build_chart_spec(result.columns, rows, question=question)
        return DataSummary(
            total_rows=result.row_count,
            preview_rows=preview,
            numeric_stats=numeric_stats,
            chart=chart,
        )

    @staticmethod
    def _compute_numeric_stats(
        columns: list[str], rows: list[dict[str, Any]]
    ) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        if not rows:
            return stats
        for col in columns:
            vals: list[float] = []
            for r in rows:
                v = r.get(col)
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            if vals:
                stats[col] = {
                    "min": round(min(vals), 2),
                    "max": round(max(vals), 2),
                    "sum": round(sum(vals), 2),
                    "avg": round(sum(vals) / len(vals), 2),
                }
        return stats

    @staticmethod
    def _build_chart_spec(
        columns: list[str], rows: list[dict[str, Any]], *, question: str
    ) -> ChartSpec | None:
        if len(rows) < 2 or len(columns) < 2:
            return None

        dim_col = columns[0]
        metric_cols = [
            col
            for col in columns[1:]
            if any(
                isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)
                for r in rows
            )
        ]
        if not metric_cols:
            return None

        x_values = [str(r.get(dim_col, "")) for r in rows]
        dim_lower = dim_col.lower()
        is_time_dim = any(k in dim_lower for k in ("date", "day", "month", "week", "time"))

        if is_time_dim:
            chart_type = "line"
            series = [
                {
                    "name": m,
                    "type": "line",
                    "smooth": True,
                    "data": [r.get(m, 0) for r in rows],
                }
                for m in metric_cols
            ]
            option = {
                "tooltip": {"trigger": "axis"},
                "legend": {"data": metric_cols},
                "xAxis": {"type": "category", "data": x_values},
                "yAxis": {"type": "value"},
                "series": series,
            }
        elif len(metric_cols) == 1 and len(rows) <= 6 and ("占比" in question or "分布" in question):
            chart_type = "pie"
            m = metric_cols[0]
            option = {
                "tooltip": {"trigger": "item"},
                "series": [
                    {
                        "name": m,
                        "type": "pie",
                        "radius": "60%",
                        "data": [
                            {"name": str(r.get(dim_col, "")), "value": r.get(m, 0)}
                            for r in rows
                        ],
                    }
                ],
            }
        else:
            chart_type = "bar"
            series = [
                {
                    "name": m,
                    "type": "bar",
                    "data": [r.get(m, 0) for r in rows],
                }
                for m in metric_cols
            ]
            option = {
                "tooltip": {"trigger": "axis"},
                "legend": {"data": metric_cols},
                "xAxis": {"type": "category", "data": x_values},
                "yAxis": {"type": "value"},
                "series": series,
            }

        return ChartSpec(
            chart_type=chart_type,
            title=question[:40] or "数据查询结果图表",
            echarts_option=option,
        )
