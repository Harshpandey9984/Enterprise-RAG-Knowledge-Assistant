from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

from app.generation.prompts import strip_export_command_clauses
from app.schemas.chats import ChatMessageItem, ChatSessionDetail, ChatSessionSummary


def _derive_title(question: str) -> str:
    clean = strip_export_command_clauses(question).strip()
    clean = " ".join(clean.split())
    if not clean:
        return "New Research Chat"
    return clean[:72] + ("..." if len(clean) > 72 else "")


def _preview_text(messages: list[ChatMessageItem]) -> str:
    if not messages:
        return ""
    last = messages[-1].content.strip()
    flat = " ".join(last.split())
    return flat[:110] + ("..." if len(flat) > 110 else "")


class ChatRepository(Protocol):
    """Persistence backend for multi-turn chat sessions and search history."""

    def list_sessions(self, *, search: str | None = None, limit: int = 50) -> list[ChatSessionSummary]: ...

    def create_session(
        self,
        *,
        session_id: str | None = None,
        title: str = "New Research Chat",
        mode: str = "hybrid_rerank",
        general_fallback: bool = True,
    ) -> ChatSessionDetail: ...

    def get_session(self, session_id: str) -> ChatSessionDetail | None: ...

    def rename_session(self, session_id: str, title: str) -> ChatSessionSummary | None: ...

    def delete_session(self, session_id: str) -> bool: ...

    def append_turn(
        self,
        session_id: str,
        *,
        question: str,
        answer: str,
        answer_source: str = "general_llm",
        mode: str = "hybrid_rerank",
        corpus_version: int | None = None,
        cache_hit: bool = False,
        citations: list[dict[str, Any]] | None = None,
        latency: dict[str, Any] | None = None,
        guardrails: dict[str, Any] | None = None,
        title: str | None = None,
    ) -> ChatSessionDetail: ...


class InMemoryChatRepository:
    """In-memory chat session store for unit tests and offline mode."""

    def __init__(self) -> None:
        self._sessions: dict[str, ChatSessionDetail] = {}

    def list_sessions(self, *, search: str | None = None, limit: int = 50) -> list[ChatSessionSummary]:
        needle = (search or "").strip().lower()
        items = list(self._sessions.values())
        items.sort(key=lambda s: s.updated_at, reverse=True)
        out: list[ChatSessionSummary] = []
        for s in items:
            if needle:
                in_title = needle in s.title.lower()
                in_msgs = any(needle in m.content.lower() for m in s.messages)
                if not (in_title or in_msgs):
                    continue
            out.append(
                ChatSessionSummary(
                    id=s.id,
                    title=s.title,
                    mode=s.mode,
                    general_fallback=s.general_fallback,
                    message_count=len(s.messages),
                    preview=_preview_text(s.messages),
                    created_at=s.created_at,
                    updated_at=s.updated_at,
                )
            )
            if len(out) >= limit:
                break
        return out

    def create_session(
        self,
        *,
        session_id: str | None = None,
        title: str = "New Research Chat",
        mode: str = "hybrid_rerank",
        general_fallback: bool = True,
    ) -> ChatSessionDetail:
        sid = session_id or str(uuid4())
        if sid in self._sessions:
            return self._sessions[sid]
        now = datetime.now(UTC)
        detail = ChatSessionDetail(
            id=sid,
            title=title.strip() or "New Research Chat",
            mode=mode,
            general_fallback=general_fallback,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self._sessions[sid] = detail
        return detail

    def get_session(self, session_id: str) -> ChatSessionDetail | None:
        return self._sessions.get(session_id)

    def rename_session(self, session_id: str, title: str) -> ChatSessionSummary | None:
        detail = self._sessions.get(session_id)
        if detail is None:
            return None
        detail.title = title.strip() or detail.title
        detail.updated_at = datetime.now(UTC)
        return ChatSessionSummary(
            id=detail.id,
            title=detail.title,
            mode=detail.mode,
            general_fallback=detail.general_fallback,
            message_count=len(detail.messages),
            preview=_preview_text(detail.messages),
            created_at=detail.created_at,
            updated_at=detail.updated_at,
        )

    def delete_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def append_turn(
        self,
        session_id: str,
        *,
        question: str,
        answer: str,
        answer_source: str = "general_llm",
        mode: str = "hybrid_rerank",
        corpus_version: int | None = None,
        cache_hit: bool = False,
        citations: list[dict[str, Any]] | None = None,
        latency: dict[str, Any] | None = None,
        guardrails: dict[str, Any] | None = None,
        title: str | None = None,
    ) -> ChatSessionDetail:
        detail = self._sessions.get(session_id)
        if detail is None:
            detail = self.create_session(
                session_id=session_id,
                title=title or _derive_title(question),
                mode=mode,
            )
        elif not detail.messages and detail.title == "New Research Chat":
            detail.title = title or _derive_title(question)

        now = datetime.now(UTC)
        detail.messages.append(
            ChatMessageItem(
                id=str(uuid4()),
                role="user",
                content=question,
                mode=mode,
                created_at=now,
            )
        )
        detail.messages.append(
            ChatMessageItem(
                id=str(uuid4()),
                role="assistant",
                content=answer,
                answer_source=answer_source,
                mode=mode,
                corpus_version=corpus_version,
                cache_hit=cache_hit,
                citations=list(citations or []),
                latency=dict(latency or {}),
                guardrails=dict(guardrails or {}),
                created_at=now,
            )
        )
        detail.mode = mode
        detail.updated_at = now
        return detail
