from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from app.schemas.query import Citation


class ExportFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "md"
    TXT = "txt"
    JSON = "json"


class ExportTurn(BaseModel):
    question: str = Field(..., min_length=1, max_length=16000)
    answer: str = Field(..., min_length=1, max_length=100000)
    answer_source: str = "rag"
    mode: str = "hybrid_rerank"
    citations: list[Citation] = Field(default_factory=list)


class ExportRequest(BaseModel):
    question: str | None = Field(default=None, min_length=1, max_length=16000)
    answer: str | None = Field(default=None, min_length=1, max_length=100000)
    title: str | None = Field(default=None, max_length=256)
    part_number: int | None = Field(default=None, ge=1, le=200)
    turns: list[ExportTurn] = Field(default_factory=list, max_length=100)
    format: ExportFormat = ExportFormat.PDF
    answer_source: str = "rag"
    mode: str = "hybrid_rerank"
    citations: list[Citation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_content_present(self) -> ExportRequest:
        if self.turns:
            return self
        if not (self.question and self.answer):
            raise ValueError("Provide either non-empty 'turns' or both 'question' and 'answer'.")
        return self

    def resolved_turns(self) -> list[ExportTurn]:
        if self.turns:
            return self.turns
        assert self.question is not None and self.answer is not None
        return [
            ExportTurn(
                question=self.question,
                answer=self.answer,
                answer_source=self.answer_source,
                mode=self.mode,
                citations=self.citations,
            )
        ]
