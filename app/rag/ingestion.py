"""Document parsing, table-preserving Parent-Child chunking, and SHA256 incremental sync."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Any

from app.core.config import RAGConfig
from app.core.interfaces import DocSyncRegistry, EmbeddingClient, VectorStore
from app.core.schemas import DocumentIngestRequest

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass
class ChunkPair:
    point_id: str
    parent_id: str
    section: str
    parent_text: str
    child_text: str


class DocumentParser:
    """Extensible parser keeping Markdown headings and tables intact."""

    def parse_to_markdown(self, content: str, filename: str = "") -> str:
        lower = filename.lower()
        if lower.endswith((".md", ".markdown", ".txt", "")):
            return content.replace("\r\n", "\n").strip()
        # Extension hook for PyMuPDF / python-docx in offline worker or CPU thread pool.
        return content.replace("\r\n", "\n").strip()


class ParentChildChunker:
    """Splits documents by heading hierarchy and preserves Markdown tables without mid-cut."""

    def __init__(self, config: RAGConfig) -> None:
        self._config = config

    def chunk(self, doc_id: str, markdown_text: str) -> list[ChunkPair]:
        sections = self._split_by_headings(markdown_text)
        pairs: list[ChunkPair] = []
        p_idx = 0
        for section_path, body in sections:
            for parent_text in self._split_preserving_tables(body, self._config.parent_max_chars):
                parent_id = f"{doc_id}#p{p_idx}"
                p_idx += 1
                full_parent = f"[{section_path}]\n{parent_text}" if section_path else parent_text
                children = self._split_preserving_tables(
                    parent_text,
                    self._config.child_max_chars,
                    overlap=self._config.child_overlap_chars,
                )
                for c_idx, child_text in enumerate(children):
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{parent_id}#c{c_idx}"))
                    pairs.append(
                        ChunkPair(
                            point_id=point_id,
                            parent_id=parent_id,
                            section=section_path or "正文",
                            parent_text=full_parent,
                            child_text=child_text,
                        )
                    )
        return pairs

    def _split_by_headings(self, text: str) -> list[tuple[str, str]]:
        lines = text.splitlines()
        stack: list[tuple[int, str]] = []
        sections: list[tuple[str, str]] = []
        buf: list[str] = []

        def flush() -> None:
            content = "\n".join(buf).strip()
            if content:
                path = " > ".join(title for _, title in stack)
                sections.append((path, content))
            buf.clear()

        for line in lines:
            match = _HEADING_RE.match(line.strip())
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
            else:
                buf.append(line)
        flush()
        return sections or [("正文", text.strip())]

    def _split_preserving_tables(
        self,
        text: str,
        max_chars: int,
        *,
        overlap: int = 0,
    ) -> list[str]:
        """Group contiguous Markdown table lines as atomic blocks so tables stay intact."""
        blocks = self._group_blocks(text)
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for block in blocks:
            is_table = block.lstrip().startswith("|")
            block_len = len(block)

            if current and current_len + block_len + 2 > max_chars:
                chunks.append("\n\n".join(current))
                if overlap > 0 and not is_table and current[-1] and not current[-1].lstrip().startswith("|"):
                    tail = current[-1][-overlap:]
                    current = [tail]
                    current_len = len(tail)
                else:
                    current = []
                    current_len = 0

            if block_len > max_chars and not is_table:
                # Split oversized plain paragraph cleanly by characters.
                for pos in range(0, block_len, max(1, max_chars - overlap)):
                    piece = block[pos : pos + max_chars]
                    if current:
                        chunks.append("\n\n".join(current))
                        current = []
                        current_len = 0
                    chunks.append(piece)
            else:
                current.append(block)
                current_len += block_len + 2

        if current:
            chunks.append("\n\n".join(current))
        return [c for c in chunks if c.strip()]

    @staticmethod
    def _group_blocks(text: str) -> list[str]:
        lines = text.splitlines()
        blocks: list[str] = []
        buf: list[str] = []
        in_table = False

        def flush() -> None:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf.clear()

        for line in lines:
            stripped = line.strip()
            is_table_line = stripped.startswith("|") and "|" in stripped[1:]
            if is_table_line:
                if not in_table:
                    flush()
                    in_table = True
                buf.append(line)
            else:
                if in_table:
                    flush()
                    in_table = False
                if not stripped:
                    flush()
                else:
                    buf.append(line)
        flush()
        return [b for b in blocks if b]


class IncrementalSyncService:
    """Handles SHA256-based incremental document ingestion and in-place ACL updates."""

    def __init__(
        self,
        config: RAGConfig,
        embedder: EmbeddingClient,
        vector_store: VectorStore,
        registry: DocSyncRegistry,
    ) -> None:
        self._parser = DocumentParser()
        self._chunker = ParentChildChunker(config)
        self._embedder = embedder
        self._vector_store = vector_store
        self._registry = registry

    @staticmethod
    def compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    async def sync_document(self, req: DocumentIngestRequest) -> dict[str, Any]:
        markdown = self._parser.parse_to_markdown(req.content, req.doc_name)
        new_hash = self.compute_hash(markdown)
        old_hash = await self._registry.get_doc_hash(req.doc_id)

        if old_hash == new_hash:
            return {
                "doc_id": req.doc_id,
                "status": "skipped",
                "chunks_indexed": 0,
                "content_hash": new_hash,
            }

        # Delete stale points first so updated/removed sections leave zero dirty chunks.
        if old_hash is not None:
            await self._vector_store.delete_by_doc_id(req.doc_id)

        pairs = self._chunker.chunk(req.doc_id, markdown)
        embeddings = await self._embedder.embed_texts([p.child_text for p in pairs])

        points_payload: list[dict[str, Any]] = []
        for pair, emb in zip(pairs, embeddings):
            points_payload.append(
                {
                    "point_id": pair.point_id,
                    "dense": emb.dense,
                    "sparse_indices": emb.sparse.indices,
                    "sparse_values": emb.sparse.values,
                    "payload": {
                        "doc_id": req.doc_id,
                        "doc_name": req.doc_name,
                        "parent_id": pair.parent_id,
                        "section": pair.section,
                        "child_text": pair.child_text,
                        "parent_text": pair.parent_text,
                        "source_url": req.source_url,
                        "dept_ids": req.dept_ids,
                        "roles": req.roles,
                        "owner_id": req.owner_id,
                        "is_public": req.is_public,
                        "content_hash": new_hash,
                    },
                }
            )

        await self._vector_store.upsert_rag_chunks(points_payload)
        await self._registry.save_doc_hash(req.doc_id, new_hash)
        return {
            "doc_id": req.doc_id,
            "status": "synced",
            "chunks_indexed": len(points_payload),
            "content_hash": new_hash,
        }

    async def update_acl(
        self,
        doc_id: str,
        *,
        dept_ids: list[str],
        roles: list[str],
        owner_id: str,
        is_public: bool,
    ) -> None:
        """Update document ACL payload in Qdrant in-place without re-embedding."""
        await self._vector_store.set_doc_acl(
            doc_id,
            dept_ids=dept_ids,
            roles=roles,
            owner_id=owner_id,
            is_public=is_public,
        )
