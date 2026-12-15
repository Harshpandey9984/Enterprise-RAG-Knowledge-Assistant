from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from app.db.chat_repository import _derive_title, _preview_text
from app.db.models import ChatMessageRecord, ChatSessionRecord
from app.schemas.chats import ChatMessageItem, ChatSessionDetail, ChatSessionSummary


class PostgresChatRepository:
    """PostgreSQL persistence for chat sessions and multi-turn conversation history."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_msg_item(row: ChatMessageRecord) -> ChatMessageItem:
        return ChatMessageItem(
            id=row.id,
            role="user" if row.role == "user" else "assistant",
            content=row.content,
            answer_source=row.answer_source,
            mode=row.mode,
            corpus_version=row.corpus_version,
            cache_hit=row.cache_hit,
            citations=list(row.citations_json or []),
            latency=dict(row.latency_json or {}),
            guardrails=dict(row.guardrails_json or {}),
            created_at=row.created_at,
        )

    @classmethod
    def _to_detail(cls, row: ChatSessionRecord) -> ChatSessionDetail:
        msgs = [cls._to_msg_item(m) for m in row.messages]
        return ChatSessionDetail(
            id=row.id,
            title=row.title,
            mode=row.mode,
            general_fallback=row.general_fallback,
            created_at=row.created_at,
            updated_at=row.updated_at,
            messages=msgs,
        )

    def list_sessions(self, *, search: str | None = None, limit: int = 50) -> list[ChatSessionSummary]:
        needle = (search or "").strip().lower()
        with self._session_factory() as session:
            stmt = (
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .order_by(ChatSessionRecord.updated_at.desc())
                .limit(max(limit * 3, 150) if needle else limit)
            )
            rows = session.scalars(stmt).all()
            out: list[ChatSessionSummary] = []
            for r in rows:
                msgs = [self._to_msg_item(m) for m in r.messages]
                if needle and needle not in r.title.lower() and not any(
                    needle in m.content.lower() for m in msgs
                ):
                    continue
                out.append(
                    ChatSessionSummary(
                        id=r.id,
                        title=r.title,
                        mode=r.mode,
                        general_fallback=r.general_fallback,
                        message_count=len(msgs),
                        preview=_preview_text(msgs),
                        created_at=r.created_at,
                        updated_at=r.updated_at,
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
        with self._session_factory() as session:
            existing = session.scalar(
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .where(ChatSessionRecord.id == sid)
            )
            if existing is not None:
                return self._to_detail(existing)
            now = datetime.now(UTC)
            rec = ChatSessionRecord(
                id=sid,
                title=title.strip() or "New Research Chat",
                mode=mode,
                general_fallback=general_fallback,
                created_at=now,
                updated_at=now,
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return ChatSessionDetail(
                id=rec.id,
                title=rec.title,
                mode=rec.mode,
                general_fallback=rec.general_fallback,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
                messages=[],
            )

    def get_session(self, session_id: str) -> ChatSessionDetail | None:
        with self._session_factory() as session:
            rec = session.scalar(
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .where(ChatSessionRecord.id == session_id)
            )
            return self._to_detail(rec) if rec is not None else None

    def rename_session(self, session_id: str, title: str) -> ChatSessionSummary | None:
        with self._session_factory() as session:
            rec = session.scalar(
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .where(ChatSessionRecord.id == session_id)
            )
            if rec is None:
                return None
            rec.title = title.strip() or rec.title
            rec.updated_at = datetime.now(UTC)
            session.commit()
            msgs = [self._to_msg_item(m) for m in rec.messages]
            return ChatSessionSummary(
                id=rec.id,
                title=rec.title,
                mode=rec.mode,
                general_fallback=rec.general_fallback,
                message_count=len(msgs),
                preview=_preview_text(msgs),
                created_at=rec.created_at,
                updated_at=rec.updated_at,
            )

    def delete_session(self, session_id: str) -> bool:
        with self._session_factory() as session:
            rec = session.get(ChatSessionRecord, session_id)
            if rec is None:
                return False
            session.delete(rec)
            session.commit()
            return True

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
        with self._session_factory() as session:
            rec = session.scalar(
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .where(ChatSessionRecord.id == session_id)
            )
            now = datetime.now(UTC)
            if rec is None:
                rec = ChatSessionRecord(
                    id=session_id,
                    title=title or _derive_title(question),
                    mode=mode,
                    general_fallback=True,
                    created_at=now,
                    updated_at=now,
                )
                session.add(rec)
                next_seq = 0
            else:
                if not rec.messages and rec.title == "New Research Chat":
                    rec.title = title or _derive_title(question)
                next_seq = max((m.seq for m in rec.messages), default=-1) + 1

            user_msg = ChatMessageRecord(
                id=str(uuid4()),
                session_id=rec.id,
                seq=next_seq,
                role="user",
                content=question,
                mode=mode,
                created_at=now,
            )
            asst_msg = ChatMessageRecord(
                id=str(uuid4()),
                session_id=rec.id,
                seq=next_seq + 1,
                role="assistant",
                content=answer,
                answer_source=answer_source,
                mode=mode,
                corpus_version=corpus_version,
                cache_hit=cache_hit,
                citations_json=list(citations or []),
                latency_json=dict(latency or {}),
                guardrails_json=dict(guardrails or {}),
                created_at=now,
            )
            rec.mode = mode
            rec.updated_at = now
            session.add(user_msg)
            session.add(asst_msg)
            session.commit()

            refreshed = session.scalar(
                select(ChatSessionRecord)
                .options(selectinload(ChatSessionRecord.messages))
                .where(ChatSessionRecord.id == session_id)
            )
            assert refreshed is not None
            return self._to_detail(refreshed)
