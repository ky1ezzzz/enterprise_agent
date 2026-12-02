"""Unit tests for Enterprise RAG: Parent-Child chunking, incremental sync, rewrite, and ACL."""

from __future__ import annotations

import unittest

from app.core.config import RAGConfig
from app.core.schemas import DocumentIngestRequest, UserACL
from app.infra.mocks import (
    MockDocSyncRegistry,
    MockEmbeddingClient,
    MockLLMClient,
    MockRerankerClient,
    MockVectorStore,
)
from app.rag.ingestion import IncrementalSyncService, ParentChildChunker
from app.rag.query_rewrite import QueryRewriter
from app.rag.retriever import EnterpriseRAGRetriever


class TestRAGPipeline(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.cfg = RAGConfig(child_max_chars=120, parent_max_chars=500, rerank_threshold=0.1)
        self.embedder = MockEmbeddingClient()
        self.reranker = MockRerankerClient()
        self.store = MockVectorStore()
        self.registry = MockDocSyncRegistry()
        self.llm = MockLLMClient()

    def test_parent_child_chunker_keeps_table_intact(self) -> None:
        md = (
            "# 报销标准\n\n普通说明段落。\n\n"
            "| 城市等级 | 普通员工 | 高管 |\n"
            "| --- | --- | --- |\n"
            "| 一线城市 | 500 | 1200 |\n"
            "| 二线城市 | 380 | 900 |\n"
        )
        chunker = ParentChildChunker(self.cfg)
        pairs = chunker.chunk("doc-table", md)
        self.assertTrue(pairs)
        table_chunks = [p.child_text for p in pairs if "| 城市等级 |" in p.child_text]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("| 二线城市 | 380 | 900 |", table_chunks[0])

    async def test_incremental_sync_and_inplace_acl_update(self) -> None:
        sync = IncrementalSyncService(self.cfg, self.embedder, self.store, self.registry)
        req = DocumentIngestRequest(
            doc_id="doc-new-1",
            doc_name="测试文档.md",
            content="# 标题\n这是测试部门内部规范内容。",
            dept_ids=["dept_b"],
            roles=["analyst"],
            owner_id="u1",
            is_public=False,
        )
        first = await sync.sync_document(req)
        self.assertEqual(first["status"], "synced")
        self.assertGreater(first["chunks_indexed"], 0)

        second = await sync.sync_document(req)
        self.assertEqual(second["status"], "skipped")

        # Update ACL in-place without re-embedding, then verify user access changes.
        await sync.update_acl(
            "doc-new-1", dept_ids=["dept_b", "dept_c"], roles=["analyst"], owner_id="u1", is_public=False
        )
        retriever = EnterpriseRAGRetriever(
            self.cfg, self.llm, self.embedder, self.reranker, self.store
        )
        out_c = await retriever.retrieve(
            "测试部门内部规范内容", UserACL(user_id="u_c", dept_ids=["dept_c"], roles=[])
        )
        self.assertTrue(any(c.doc_id == "doc-new-1" for c in out_c.citations))

    async def test_acl_prefilter_blocks_unauthorized_user(self) -> None:
        retriever = EnterpriseRAGRetriever(
            self.cfg, self.llm, self.embedder, self.reranker, self.store
        )
        normal_user = UserACL(user_id="u_normal", dept_ids=["dept_a"], roles=["employee"])
        exec_user = UserACL(user_id="u_exec", dept_ids=["hr"], roles=["exec"])

        res_normal = await retriever.retrieve("高管年度激励池净利润分配", normal_user)
        self.assertFalse(any(c.doc_id == "doc-hr-exec" for c in res_normal.citations))

        res_exec = await retriever.retrieve("高管年度激励池净利润分配", exec_user)
        self.assertTrue(any(c.doc_id == "doc-hr-exec" for c in res_exec.citations))

    async def test_conditional_query_rewrite(self) -> None:
        rewriter = QueryRewriter(self.llm)
        standalone = await rewriter.rewrite("部门有效GMV口径是如何定义的请详细说明", history=[])
        self.assertEqual(len(standalone), 1)

        followup = await rewriter.rewrite(
            "那高管呢？",
            history=[{"role": "user", "content": "一线城市普通员工出差住宿报销上限是多少？"}],
        )
        self.assertEqual(len(followup), 2)
        self.assertIn("高管", followup[0])
        self.assertEqual(followup[1], "那高管呢？")


if __name__ == "__main__":
    unittest.main()
