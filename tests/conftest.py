from __future__ import annotations

import pytest
from app.cache.redis_cache import InMemoryCacheBackend
from app.core.config import Settings
from app.db.repository import InMemoryVectorFTSRepository
from app.generation.llm import ExtractiveFallbackLLM, LLMClient
from app.main import build_container, create_app
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.reranker import LexicalCrossEncoderReranker
from fastapi.testclient import TestClient


def make_minimal_pdf(pages_text: list[str]) -> bytes:
    """Construct a valid multi-page PDF byte stream without external dependencies."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    num_pages = len(pages_text)
    page_obj_nums = [3 + i * 2 for i in range(num_pages)]
    font_obj_num = 3 + num_pages * 2

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{n} 0 R" for n in page_obj_nums).encode("ascii")
    objects.append(
        b"2 0 obj\n<< /Type /Pages /Kids [" + kids + f"] /Count {num_pages} >>\nendobj\n".encode("ascii")
    )

    for i, text in enumerate(pages_text):
        p_num = 3 + i * 2
        c_num = p_num + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_obj = (
            f"{p_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {c_num} 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> >>\nendobj\n"
        ).encode("ascii")
        content_obj = (
            f"{c_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    objects.append(
        f"{font_obj_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "ascii"
        )
    )

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    body.extend(b"".join(xref))
    body.extend(trailer)
    return bytes(body)


def make_test_settings(**overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "embedding_backend": "hash",
        "reranker_backend": "lexical",
        "min_relevance_score": 0.12,
        "chunk_size_chars": 400,
        "chunk_overlap_chars": 60,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_test_client(
    *,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> tuple[TestClient, InMemoryVectorFTSRepository, InMemoryCacheBackend]:
    cfg = settings or make_test_settings()
    repo = InMemoryVectorFTSRepository()
    cache = InMemoryCacheBackend()
    container = build_container(
        cfg,
        repository=repo,
        cache=cache,
        embedder=DeterministicHashEmbedder(dimension=cfg.embedding_dim),
        reranker=LexicalCrossEncoderReranker(),
        llm=llm or ExtractiveFallbackLLM(),
    )
    app = create_app(settings=cfg, container=container)
    return TestClient(app), repo, cache


@pytest.fixture
def test_client() -> TestClient:
    client, _repo, _cache = make_test_client()
    return client
