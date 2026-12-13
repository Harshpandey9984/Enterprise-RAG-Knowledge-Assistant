from __future__ import annotations

from app.core.config import Settings


def test_database_url_normalizes_render_postgres_schemes() -> None:
    s1 = Settings(app_env="test", database_url="postgres://user:pass@dpg-host:5432/rag_db")
    assert s1.database_url == "postgresql+psycopg://user:pass@dpg-host:5432/rag_db"

    s2 = Settings(app_env="test", database_url="postgresql://user:pass@dpg-host:5432/rag_db")
    assert s2.database_url == "postgresql+psycopg://user:pass@dpg-host:5432/rag_db"

    s3 = Settings(app_env="test", database_url="postgresql+psycopg://user:pass@localhost:5432/rag_db")
    assert s3.database_url == "postgresql+psycopg://user:pass@localhost:5432/rag_db"
