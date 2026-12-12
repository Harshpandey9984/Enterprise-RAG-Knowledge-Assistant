from __future__ import annotations

from app.schemas.query import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[RetrievedChunk]:
    """Merge multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_{L} 1 / (rrf_k + rank_L(d)), where rank_L(d) is 1-based.
    """
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for result_list in ranked_lists:
        for rank, chunk in enumerate(result_list, start=1):
            rrf_contrib = 1.0 / (rrf_k + rank)
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + rrf_contrib

            existing = fused.get(chunk.chunk_id)
            if existing is None:
                fused[chunk.chunk_id] = chunk.model_copy()
            else:
                if chunk.vector_score is not None:
                    existing.vector_score = chunk.vector_score
                if chunk.fts_score is not None:
                    existing.fts_score = chunk.fts_score

    merged: list[RetrievedChunk] = []
    for chunk_id, chunk in fused.items():
        rrf = scores[chunk_id]
        chunk.rrf_score = rrf
        chunk.final_score = rrf
        merged.append(chunk)

    merged.sort(
        key=lambda c: (
            c.rrf_score or 0.0,
            max(c.vector_score or 0.0, c.fts_score or 0.0),
            c.chunk_id,
        ),
        reverse=True,
    )
    return merged[:top_n]
