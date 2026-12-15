from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Enterprise RAG Knowledge Assistant"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"

    # Storage & Cache
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag_db"
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = Field(default=3600, ge=1)

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        if isinstance(value, str):
            if value.startswith("postgres://"):
                return "postgresql+psycopg://" + value[len("postgres://") :]
            if value.startswith("postgresql://"):
                return "postgresql+psycopg://" + value[len("postgresql://") :]
        return value

    # LLM Providers (Claude primary; optional OpenAI / Groq / Gemini fallback)
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"
    anthropic_max_tokens: int = Field(default=4096, ge=64, le=16384)
    anthropic_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Embeddings & Reranking
    embedding_backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=64, le=4096)
    reranker_backend: Literal["cross_encoder", "lexical"] = "cross_encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    preload_models: bool = False

    # Chunking & Hybrid Retrieval
    chunk_size_chars: int = Field(default=500, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=80, ge=0, le=1000)
    rrf_k: int = Field(default=60, ge=1)
    candidate_top_k: int = Field(default=20, ge=5, le=100)
    final_top_k: int = Field(default=5, ge=1, le=20)
    min_relevance_score: float = Field(default=0.15, ge=0.0, le=1.0)
    default_retrieval_mode: Literal["vector", "fts", "hybrid_rrf", "hybrid_rerank"] = (
        "hybrid_rerank"
    )

    # Guardrails
    enable_prompt_injection_filter: bool = True
    block_on_injection: bool = True
    enable_pii_redaction: bool = True
    redact_pii_before_llm: bool = True
    redact_pii_in_storage: bool = False
    max_upload_mb: int = Field(default=25, ge=1, le=200)


@lru_cache
def get_settings() -> Settings:
    return Settings()
