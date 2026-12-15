from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.cache.redis_cache import CacheBackend
from app.core.config import Settings
from app.db.chat_repository import ChatRepository
from app.db.repository import VectorFTSRepository
from app.eval.runner import EvaluationRunner
from app.generation.llm import LLMClient
from app.guardrails.injection import PromptInjectionFilter
from app.guardrails.pii import PIIRedactor
from app.ingestion.service import IngestionService
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.reranker import RerankerProvider
from app.retrieval.service import RetrievalService
from app.services.rag_service import RagService


@dataclass(slots=True)
class AppContainer:
    settings: Settings
    repository: VectorFTSRepository
    cache: CacheBackend
    embedder: EmbeddingProvider
    reranker: RerankerProvider
    llm: LLMClient
    pii_redactor: PIIRedactor
    injection_filter: PromptInjectionFilter
    retrieval_service: RetrievalService
    ingestion_service: IngestionService
    rag_service: RagService
    eval_runner: EvaluationRunner
    chat_repository: ChatRepository


def get_container(request: Request) -> AppContainer:
    return request.app.state.container
