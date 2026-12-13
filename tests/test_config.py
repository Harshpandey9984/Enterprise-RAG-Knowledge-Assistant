from __future__ import annotations

from app.core.config import Settings
from app.generation.llm import (
    AnthropicClaudeClient,
    ExtractiveFallbackLLM,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    build_llm_client,
)


def test_database_url_normalizes_render_postgres_schemes() -> None:
    s1 = Settings(app_env="test", database_url="postgres://user:pass@dpg-host:5432/rag_db")
    assert s1.database_url == "postgresql+psycopg://user:pass@dpg-host:5432/rag_db"

    s2 = Settings(app_env="test", database_url="postgresql://user:pass@dpg-host:5432/rag_db")
    assert s2.database_url == "postgresql+psycopg://user:pass@dpg-host:5432/rag_db"

    s3 = Settings(app_env="test", database_url="postgresql+psycopg://user:pass@localhost:5432/rag_db")
    assert s3.database_url == "postgresql+psycopg://user:pass@localhost:5432/rag_db"


def test_build_llm_client_selects_configured_provider() -> None:
    assert isinstance(build_llm_client(Settings(app_env="test")), ExtractiveFallbackLLM)
    assert isinstance(
        build_llm_client(Settings(app_env="test", anthropic_api_key="sk-ant-test")),
        AnthropicClaudeClient,
    )
    assert isinstance(
        build_llm_client(Settings(app_env="test", openai_api_key="sk-openai-test")),
        OpenAICompatibleLLMClient,
    )
    assert isinstance(
        build_llm_client(Settings(app_env="test", groq_api_key="gsk-test")),
        OpenAICompatibleLLMClient,
    )
    assert isinstance(
        build_llm_client(Settings(app_env="test", gemini_api_key="AIza-test")),
        GeminiLLMClient,
    )
