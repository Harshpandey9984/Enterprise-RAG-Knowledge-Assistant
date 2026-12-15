from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.api.deps import AppContainer, get_container
from app.schemas.chats import (
    AppendTurnRequest,
    ChatListResponse,
    ChatSessionDetail,
    ChatSessionSummary,
    CreateChatRequest,
    RenameChatRequest,
)

router = APIRouter(prefix="/chats", tags=["chats"])


@router.get("", response_model=ChatListResponse)
def list_chats(
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> ChatListResponse:
    sessions = container.chat_repository.list_sessions(search=q, limit=limit)
    return ChatListResponse(sessions=sessions, total=len(sessions))


@router.post("", response_model=ChatSessionDetail, status_code=status.HTTP_201_CREATED)
def create_chat(
    payload: CreateChatRequest,
    container: AppContainer = Depends(get_container),
) -> ChatSessionDetail:
    return container.chat_repository.create_session(
        session_id=payload.id,
        title=payload.title,
        mode=payload.mode,
        general_fallback=payload.general_fallback,
    )


@router.get("/{session_id}", response_model=ChatSessionDetail)
def get_chat(
    session_id: str,
    container: AppContainer = Depends(get_container),
) -> ChatSessionDetail:
    detail = container.chat_repository.get_session(session_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return detail


@router.patch("/{session_id}", response_model=ChatSessionSummary)
def rename_chat(
    session_id: str,
    payload: RenameChatRequest,
    container: AppContainer = Depends(get_container),
) -> ChatSessionSummary:
    summary = container.chat_repository.rename_session(session_id, payload.title)
    if summary is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return summary


@router.post("/{session_id}/turns", response_model=ChatSessionDetail)
def append_chat_turn(
    session_id: str,
    payload: AppendTurnRequest,
    container: AppContainer = Depends(get_container),
) -> ChatSessionDetail:
    return container.chat_repository.append_turn(
        session_id,
        question=payload.question,
        answer=payload.answer,
        answer_source=payload.answer_source,
        mode=payload.mode,
        corpus_version=payload.corpus_version,
        cache_hit=payload.cache_hit,
        citations=payload.citations,
        latency=payload.latency,
        guardrails=payload.guardrails,
        title=payload.title,
    )


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(
    session_id: str,
    container: AppContainer = Depends(get_container),
) -> Response:
    deleted = container.chat_repository.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
