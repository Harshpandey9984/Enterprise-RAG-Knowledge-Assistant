from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.query import Citation


class ExportFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "md"
    TXT = "txt"
    JSON = "json"


class ExportRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=16000)
    answer: str = Field(..., min_length=1, max_length=100000)
    format: ExportFormat = ExportFormat.PDF
    answer_source: str = "rag"
    mode: str = "hybrid_rerank"
    citations: list[Citation] = Field(default_factory=list)
