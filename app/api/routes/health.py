from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import AppContainer, get_container

router = APIRouter(tags=["observability"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready(
    response: Response,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    db_ok = container.repository.health_check()
    cache_ok = container.cache.health_check()
    all_ok = db_ok and cache_ok
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if all_ok else "degraded",
        "checks": {
            "database": "ok" if db_ok else "unavailable",
            "cache": "ok" if cache_ok else "unavailable",
        },
        "corpus_version": container.cache.get_corpus_version(),
        "indexed_chunks": container.repository.count_chunks(),
    }


@router.get("/metrics")
def metrics(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    docs = container.repository.list_documents()
    return {
        "corpus_version": container.cache.get_corpus_version(),
        "documents_total": len(docs),
        "chunks_total": container.repository.count_chunks(),
        "embedding_backend": container.settings.embedding_backend,
        "reranker_backend": container.settings.reranker_backend,
        "default_retrieval_mode": container.settings.default_retrieval_mode,
        "general_chat_ready": container.llm.supports_general_chat,
    }
