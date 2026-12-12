from __future__ import annotations

import time
from dataclasses import dataclass

from app.db.repository import VectorFTSRepository
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import RerankerProvider
from app.schemas.query import RetrievalMode, RetrievedChunk


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    retrieval_ms: float
    rerank_ms: float


class RetrievalService:
    """Executes all 4 retrieval modes: vector, fts, hybrid_rrf, and hybrid_rerank."""

    def __init__(
        self,
        *,
        repository: VectorFTSRepository,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
        rrf_k: int = 60,
        candidate_top_k: int = 20,
    ) -> None:
        self._repo = repository
        self._embedder = embedder
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._candidate_top_k = candidate_top_k

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()

        if mode == RetrievalMode.VECTOR:
            q_vec = self._embedder.embed_query(query)
            chunks = self._repo.vector_search(q_vec, limit=top_k, document_ids=document_ids)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(chunks=chunks, retrieval_ms=retrieval_ms, rerank_ms=0.0)

        if mode == RetrievalMode.FTS:
            chunks = self._repo.fts_search(query, limit=top_k, document_ids=document_ids)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(chunks=chunks, retrieval_ms=retrieval_ms, rerank_ms=0.0)

        # Hybrid retrieval: vector + FTS merged via Reciprocal Rank Fusion
        cand_limit = max(self._candidate_top_k, top_k)
        q_vec = self._embedder.embed_query(query)
        vec_hits = self._repo.vector_search(q_vec, limit=cand_limit, document_ids=document_ids)
        fts_hits = self._repo.fts_search(query, limit=cand_limit, document_ids=document_ids)

        if mode == RetrievalMode.HYBRID_RRF:
            merged = reciprocal_rank_fusion(
                [vec_hits, fts_hits],
                rrf_k=self._rrf_k,
                top_n=top_k,
            )
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(chunks=merged, retrieval_ms=retrieval_ms, rerank_ms=0.0)

        # HYBRID_RERANK: RRF top-20 candidates -> Cross-Encoder reranks down to top-5
        merged_candidates = reciprocal_rank_fusion(
            [vec_hits, fts_hits],
            rrf_k=self._rrf_k,
            top_n=cand_limit,
        )
        t_rerank_start = time.perf_counter()
        retrieval_ms = (t_rerank_start - t0) * 1000.0
        reranked = self._reranker.rerank(query, merged_candidates, top_k=top_k)
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
        return RetrievalResult(chunks=reranked, retrieval_ms=retrieval_ms, rerank_ms=rerank_ms)
