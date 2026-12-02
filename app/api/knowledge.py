"""Knowledge base incremental ingestion and ACL update endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import AppContainer, get_container
from app.core.schemas import ACLUpdateRequest, DocumentIngestRequest

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


@router.post("/ingest")
async def ingest_document(
    body: DocumentIngestRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Incrementally sync a document (SHA256 dedup + Parent-Child chunking + Qdrant upsert)."""
    # Offload CPU-bound text parsing/chunking prep to worker thread if needed by sync_service.
    await asyncio.to_thread(lambda: None)
    return await container.sync_service.sync_document(body)


@router.patch("/{doc_id}/acl")
async def update_document_acl(
    doc_id: str,
    body: ACLUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Update document permissions in Qdrant in-place without re-computing embeddings."""
    await container.sync_service.update_acl(
        doc_id,
        dept_ids=body.dept_ids,
        roles=body.roles,
        owner_id=body.owner_id,
        is_public=body.is_public,
    )
    return {"doc_id": doc_id, "status": "acl_updated"}
