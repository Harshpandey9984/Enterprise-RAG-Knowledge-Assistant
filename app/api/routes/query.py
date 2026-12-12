from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse

from app.api.deps import AppContainer, get_container
from app.schemas.query import QueryRequest, QueryResponse

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_knowledge_base(
    payload: QueryRequest,
    response: Response,
    container: AppContainer = Depends(get_container),
) -> QueryResponse:
    result = await container.rag_service.answer(payload)
    response.headers["X-Cache"] = "HIT" if result.cache_hit else "MISS"
    response.headers["X-Corpus-Version"] = str(result.corpus_version)
    return result


@router.post("/stream")
async def stream_knowledge_base(
    payload: QueryRequest,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    return StreamingResponse(
        container.rag_service.stream_answer(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
