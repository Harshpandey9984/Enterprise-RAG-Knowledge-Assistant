from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.deps import AppContainer
from app.api.routes import chats, documents, health, query
from app.api.routes import eval as eval_routes
from app.api.routes import export as export_routes
from app.cache.redis_cache import CacheBackend, InMemoryCacheBackend, RedisCacheBackend
from app.core.config import Settings, get_settings
from app.core.exceptions import RagError
from app.core.logging import configure_logging, request_id_ctx
from app.db.chat_repository import ChatRepository, InMemoryChatRepository
from app.db.repository import (
    InMemoryVectorFTSRepository,
    VectorFTSRepository,
)
from app.eval.runner import EvaluationRunner
from app.generation.llm import LLMClient, build_llm_client
from app.guardrails.injection import PromptInjectionFilter
from app.guardrails.pii import PIIRedactor
from app.ingestion.service import IngestionService
from app.retrieval.embeddings import EmbeddingProvider, build_embedder
from app.retrieval.reranker import RerankerProvider, build_reranker
from app.retrieval.service import RetrievalService
from app.services.rag_service import RagService

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_container(
    settings: Settings,
    *,
    repository: VectorFTSRepository | None = None,
    chat_repository: ChatRepository | None = None,
    cache: CacheBackend | None = None,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    llm: LLMClient | None = None,
) -> AppContainer:
    session_factory = None
    if repository is None:
        if settings.app_env == "test":
            repository = InMemoryVectorFTSRepository()
        else:
            from app.db.postgres_repository import PostgresVectorFTSRepository
            from app.db.session import create_db_engine, create_session_factory, init_database

            engine = create_db_engine(settings.database_url)
            init_database(engine)
            session_factory = create_session_factory(engine)
            repository = PostgresVectorFTSRepository(session_factory)

    if chat_repository is None:
        if settings.app_env == "test" or session_factory is None:
            chat_repository = InMemoryChatRepository()
        else:
            from app.db.postgres_chat_repository import PostgresChatRepository

            chat_repository = PostgresChatRepository(session_factory)

    if cache is None:
        if settings.app_env == "test":
            cache = InMemoryCacheBackend()
        else:
            cache = RedisCacheBackend(settings.redis_url)

    if embedder is None:
        embedder = build_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
            preload=settings.preload_models,
        )

    if reranker is None:
        reranker = build_reranker(
            backend=settings.reranker_backend,
            model_name=settings.reranker_model,
            preload=settings.preload_models,
        )

    if llm is None:
        llm = build_llm_client(settings)
        if not llm.supports_general_chat:
            logger.info("No LLM API key configured; using local ExtractiveFallbackLLM.")

    pii_redactor = PIIRedactor()
    injection_filter = PromptInjectionFilter()
    retrieval_service = RetrievalService(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
        rrf_k=settings.rrf_k,
        candidate_top_k=settings.candidate_top_k,
    )
    ingestion_service = IngestionService(
        repository=repository,
        embedder=embedder,
        cache=cache,
        pii_redactor=pii_redactor,
        settings=settings,
    )
    rag_service = RagService(
        retrieval=retrieval_service,
        llm=llm,
        cache=cache,
        injection_filter=injection_filter,
        pii_redactor=pii_redactor,
        settings=settings,
    )
    eval_runner = EvaluationRunner(
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        settings=settings,
    )
    return AppContainer(
        settings=settings,
        repository=repository,
        cache=cache,
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        pii_redactor=pii_redactor,
        injection_filter=injection_filter,
        retrieval_service=retrieval_service,
        ingestion_service=ingestion_service,
        rag_service=rag_service,
        eval_runner=eval_runner,
        chat_repository=chat_repository,
    )


def create_app(
    *,
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "container"):
            app.state.container = container or build_container(resolved_settings)
        logger.info("Enterprise RAG Knowledge Assistant initialized.")
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version="1.0.0",
        description=(
            "Production-grade Enterprise RAG Knowledge Assistant featuring pgvector HNSW + PostgreSQL FTS "
            "hybrid search, Reciprocal Rank Fusion, Cross-Encoder reranking, Claude API citations, "
            "prompt-injection & PII guardrails, Redis corpus-version caching, and SSE streaming."
        ),
        lifespan=lifespan,
    )
    if container is not None:
        app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        token = request_id_ctx.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000.0:.2f}"
            return response
        finally:
            request_id_ctx.reset(token)

    @app.exception_handler(RagError)
    async def rag_error_handler(_request: Request, exc: RagError) -> JSONResponse:
        content: dict[str, object] = {
            "error": exc.error_code,
            "detail": str(exc),
        }
        matched_rules = getattr(exc, "matched_rules", None)
        if matched_rules:
            content["matched_rules"] = matched_rules
        return JSONResponse(status_code=exc.status_code, content=content)

    app.include_router(health.router)
    app.include_router(documents.router, prefix=resolved_settings.api_prefix)
    app.include_router(query.router, prefix=resolved_settings.api_prefix)
    app.include_router(chats.router, prefix=resolved_settings.api_prefix)
    app.include_router(eval_routes.router, prefix=resolved_settings.api_prefix)
    app.include_router(export_routes.router, prefix=resolved_settings.api_prefix)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_playground() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
