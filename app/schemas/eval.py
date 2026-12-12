from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.query import RetrievalMode


class ModeEvalMetrics(BaseModel):
    mode: RetrievalMode
    num_queries: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float


class EvalReport(BaseModel):
    corpus_documents: int
    corpus_chunks: int
    answerable_queries: int
    unanswerable_queries: int = 0
    unanswerable_fallback_accuracy: float | None = None
    injection_block_rate: float | None = None
    modes: list[ModeEvalMetrics] = Field(default_factory=list)
