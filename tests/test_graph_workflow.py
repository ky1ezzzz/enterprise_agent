"""End-to-end tests for LangGraph workflow (RAG, RAG->SQL composite, self-heal) & FastAPI SSE."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.api.deps import build_container
from app.core.config import AppSettings
from app.core.schemas import UserACL
from app.main import create_app


class TestGraphWorkflowAndAPI(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.settings = AppSettings(app_mode="mock")
        self.container = build_container(self.settings)

    async def test_rag_then_sql_composite_workflow(self) -> None:
        user_acl = UserACL(user_id="u100", dept_ids=["dept_a"], roles=["employee"])
        state = await self.container.graph.ainvoke(
            {
                "thread_id": "t-composite-1",
                "user_acl": user_acl.model_dump(),
                "query": "先查一下有效GMV口径，再统计各部门有效GMV总额",
            },
            config={"configurable": {"thread_id": "t-composite-1"}},
        )
        self.assertEqual(state["intent"], "rag_then_sql")
        self.assertTrue(state["rag_done"])
        self.assertTrue(state["citations"])
        self.assertIn("LIMIT 200", state["validated_sql"].upper())
        self.assertEqual(state["data_summary"]["total_rows"], 3)
        self.assertEqual(state["data_summary"]["chart"]["chart_type"], "bar")
        self.assertIn("参考文档来源", state["final_answer"])
        self.assertIn("查看本次执行 SQL", state["final_answer"])

    async def test_sql_self_healing_retry_succeeds(self) -> None:
        user_acl = UserACL(user_id="u101", dept_ids=["dept_a"], roles=["employee"])
        state = await self.container.graph.ainvoke(
            {
                "thread_id": "t-heal-1",
                "user_acl": user_acl.model_dump(),
                "query": "__TRIGGER_SELF_HEAL__ 统计各部门订单金额",
            },
            config={"configurable": {"thread_id": "t-heal-1"}},
        )
        # First SQL hits MockSQLRunner failure once, feeds error back, second attempt succeeds.
        self.assertEqual(state["sql_retry_count"], 1)
        self.assertEqual(state["sql_error"], "")
        self.assertEqual(state["degraded_reason"], "")
        self.assertEqual(state["data_summary"]["total_rows"], 3)

    def test_fastapi_healthz_and_sse_stream(self) -> None:
        app = create_app(self.settings)
        with TestClient(app) as client:
            health = client.get("/healthz")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["mode"], "mock")

            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                headers={
                    "X-User-Id": "u200",
                    "X-Dept-Ids": "dept_a",
                    "X-Roles": "employee",
                },
                json={
                    "thread_id": "t-sse-1",
                    "query": "按天统计订单实付金额趋势",
                    "stream": True,
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                body = "".join(resp.iter_text())

            self.assertIn("event: status", body)
            self.assertIn("event: sql", body)
            self.assertIn("event: chart", body)
            self.assertIn("event: answer", body)
            self.assertIn("event: done", body)

            state_resp = client.get("/api/v1/chat/t-sse-1/state")
            self.assertEqual(state_resp.status_code, 200)
            self.assertEqual(state_resp.json()["thread_id"], "t-sse-1")


if __name__ == "__main__":
    unittest.main()
