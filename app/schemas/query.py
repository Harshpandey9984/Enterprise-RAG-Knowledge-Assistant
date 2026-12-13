from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    VECTOR = "vector"
    FTS = "fts"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    vector_score: float | None = None
    fts_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0


class Citation(BaseModel):
    index: int = Field(..., ge=1)
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    score: float
    excerpt: str


class LatencyBreakdown(BaseModel):
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class GuardrailReport(BaseModel):
    injection_flagged: bool = False
    injection_rules: list[str] = Field(default_factory=list)
    context_sanitized_chunks: int = 0
    pii_redacted_query: dict[str, int] = Field(default_factory=dict)
    pii_redacted_context: dict[str, int] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=32000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=16000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = None
    use_cache: bool = True
    general_fallback: bool = False
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class QueryResponse(BaseModel):
    answer: str
    grounded: bool
    answer_source: Literal["rag", "general_llm", "fallback"] = "rag"
    citations: list[Citation] = Field(default_factory=list)
    used_citation_indices: list[int] = Field(default_factory=list)
    mode: RetrievalMode
    cache_hit: bool = False
    corpus_version: int
    latency: LatencyBreakdown
    guardrails: GuardrailReport
