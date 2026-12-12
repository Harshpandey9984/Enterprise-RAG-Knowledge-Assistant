from __future__ import annotations

from app.db.repository import ChunkInput, InMemoryVectorFTSRepository
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import LexicalCrossEncoderReranker
from app.retrieval.service import RetrievalService
from app.schemas.query import RetrievalMode, RetrievedChunk


def _chunk(cid: str, text: str, *, vec: float | None = None, fts: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="doc-1",
        filename="policy.md",
        page_number=1,
        chunk_index=0,
        content=text,
        vector_score=vec,
        fts_score=fts,
        final_score=vec or fts or 0.0,
    )


def test_reciprocal_rank_fusion_combines_ranks_correctly() -> None:
    vec_list = [_chunk("A", "alpha", vec=0.9), _chunk("B", "beta", vec=0.8)]
    fts_list = [_chunk("B", "beta", fts=3.2), _chunk("C", "gamma", fts=2.1)]

    merged = reciprocal_rank_fusion([vec_list, fts_list], rrf_k=60, top_n=10)
    assert merged[0].chunk_id == "B"
    expected_b = 1.0 / (60 + 2) + 1.0 / (60 + 1)
    assert abs((merged[0].rrf_score or 0.0) - expected_b) < 1e-9
    assert merged[0].vector_score == 0.8
    assert merged[0].fts_score == 3.2


def test_hybrid_rerank_reranks_top_20_down_to_best_5() -> None:
    repo = InMemoryVectorFTSRepository()
    embedder = DeterministicHashEmbedder(dimension=384)
    reranker = LexicalCrossEncoderReranker()

    chunks_text = [f"Generic boilerplate cloud documentation section {i}." for i in range(25)]
    chunks_text[17] = (
        "Error code ERR_RATE_QUOTA_429 is returned when tenant rate limits are exceeded."
    )
    embeddings = embedder.embed_documents(chunks_text)
    repo.create_document(
        document_id="doc-big",
        filename="api_spec.md",
        content_type="text/markdown",
        sha256="abc123",
        page_count=1,
        metadata={},
        chunks=[
            ChunkInput(
                chunk_id=f"doc-big:1:{i}",
                page_number=1,
                chunk_index=i,
                content=txt,
                embedding=emb,
                metadata={},
            )
            for i, (txt, emb) in enumerate(zip(chunks_text, embeddings, strict=True))
        ],
    )

    service = RetrievalService(
        repository=repo,
        embedder=embedder,
        reranker=reranker,
        rrf_k=60,
        candidate_top_k=20,
    )
    for mode in (
        RetrievalMode.VECTOR,
        RetrievalMode.FTS,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.HYBRID_RERANK,
    ):
        res = service.retrieve("What triggers ERR_RATE_QUOTA_429?", mode=mode, top_k=5)
        assert len(res.chunks) <= 5
        assert res.chunks[0].chunk_id == "doc-big:1:17"
