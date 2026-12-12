from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    id: str
    filename: str
    content_type: str
    sha256: str
    page_count: int
    chunk_count: int
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentUploadResponse(BaseModel):
    document: DocumentSummary
    deduplicated: bool = False
    corpus_version: int
    pii_entities_redacted: int = 0


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int
    corpus_version: int


class DocumentDeleteResponse(BaseModel):
    deleted: bool
    document_id: str
    corpus_version: int
