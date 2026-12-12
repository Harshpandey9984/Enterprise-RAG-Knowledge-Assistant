from __future__ import annotations

import pytest
from app.schemas.query import QueryRequest, RetrievalMode
from tests.conftest import make_test_client


def test_redis_style_cache_invalidates_on_corpus_version_bump() -> None:
    client, _repo, cache = make_test_client()

    up1 = client.post(
        "/api/v1/documents",
        files={"file": ("runbook.txt", b"pgvector uses HNSW with m=16 and ef_construction=64.", "text/plain")},
    )
    assert up1.status_code == 201
    v_after_upload = up1.json()["corpus_version"]
    assert v_after_upload == 2

    q_payload = {"question": "What parameters does pgvector HNSW use?", "mode": "hybrid_rerank"}
    r1 = client.post("/api/v1/query", json=q_payload)
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False
    assert r1.headers["X-Cache"] == "MISS"

    r2 = client.post("/api/v1/query", json=q_payload)
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True
    assert r2.headers["X-Cache"] == "HIT"

    # Uploading a second doc bumps corpus_version, invalidating previous cached answers
    up2 = client.post(
        "/api/v1/documents",
        files={"file": ("extra.txt", b"Redis uses AOF persistence.", "text/plain")},
    )
    assert up2.json()["corpus_version"] == v_after_upload + 1

    r3 = client.post("/api/v1/query", json=q_payload)
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False
    assert r3.json()["corpus_version"] == cache.get_corpus_version()


@pytest.mark.asyncio
async def test_query_cache_key_normalizes_whitespace_and_case() -> None:
    _client, _repo, cache = make_test_client()
    req_a = QueryRequest(question="What is the SLA?", mode=RetrievalMode.HYBRID_RERANK)
    req_b = QueryRequest(question="  what   is the sla? ", mode=RetrievalMode.HYBRID_RERANK)
    k1 = cache.make_query_key(
        corpus_version=1,
        mode=req_a.mode.value,
        top_k=req_a.top_k,
        query=req_a.question,
    )
    k2 = cache.make_query_key(
        corpus_version=1,
        mode=req_b.mode.value,
        top_k=req_b.top_k,
        query=req_b.question,
    )
    assert k1 == k2
