from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessageItem(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    answer_source: str | None = None
    mode: str | None = None
    corpus_version: int | None = None
    cache_hit: bool = False
    citations: list[dict[str, Any]] = Field(default_factory=list)
    latency: dict[str, Any] = Field(default_factory=dict)
    guardrails: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ChatSessionSummary(BaseModel):
    id: str
    title: str
    mode: str = "hybrid_rerank"
    general_fallback: bool = True
    message_count: int = 0
    preview: str = ""
    created_at: datetime
    updated_at: datetime


class ChatSessionDetail(BaseModel):
    id: str
    title: str
    mode: str = "hybrid_rerank"
    general_fallback: bool = True
    created_at: datetime
    updated_at: datetime
    messages: list[ChatMessageItem] = Field(default_factory=list)


class ChatListResponse(BaseModel):
    sessions: list[ChatSessionSummary]
    total: int


class CreateChatRequest(BaseModel):
    id: str | None = Field(default=None, max_length=64)
    title: str = Field(default="New Research Chat", min_length=1, max_length=256)
    mode: str = Field(default="hybrid_rerank", max_length=32)
    general_fallback: bool = True


class RenameChatRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)


class AppendTurnRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=16000)
    answer: str = Field(..., min_length=1, max_length=64000)
    answer_source: str = Field(default="general_llm", max_length=32)
    mode: str = Field(default="hybrid_rerank", max_length=32)
    corpus_version: int | None = None
    cache_hit: bool = False
    citations: list[dict[str, Any]] = Field(default_factory=list)
    latency: dict[str, Any] = Field(default_factory=dict)
    guardrails: dict[str, Any] = Field(default_factory=dict)
    title: str | None = Field(default=None, max_length=256)
