from __future__ import annotations

import math
import re
from typing import Protocol

from app.schemas.query import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "how", "in", "into", "is", "it",
        "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
        "were", "what", "when", "where", "which", "who", "why", "will", "with",
    }
)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class RerankerProvider(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Production cross-encoder reranker (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        preload: bool = False,
    ) -> None:
        self._model_name = model_name
        self._model = None
        if preload:
            self._get_model()

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, c.content) for c in candidates]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        reranked: list[RetrievedChunk] = []
        for chunk, raw in zip(candidates, raw_scores, strict=True):
            updated = chunk.model_copy()
            prob = _sigmoid(float(raw))
            updated.rerank_score = prob
            updated.final_score = prob
            reranked.append(updated)

        reranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]


class LexicalCrossEncoderReranker:
    """Deterministic pair-interaction reranker for offline tests and CI without PyTorch."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_all = _TOKEN_RE.findall(query.lower())
        q_tokens = [t for t in q_all if t not in _STOPWORDS] or q_all
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        q_lower = " ".join(q_tokens)

        reranked: list[RetrievedChunk] = []
        for chunk in candidates:
            c_all = _TOKEN_RE.findall(chunk.content.lower())
            c_tokens = [t for t in c_all if t not in _STOPWORDS] or c_all
            c_set = set(c_tokens)
            c_bigrams = set(zip(c_tokens, c_tokens[1:], strict=False))
            c_lower = " ".join(c_tokens)

            overlap_count = len(q_set & c_set)
            token_recall = overlap_count / max(len(q_set), 1)
            bigram_recall = len(q_bigrams & c_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0
            exact_phrase = 1.0 if (len(q_lower) >= 6 and q_lower in c_lower) else 0.0
            prior = min((chunk.rrf_score or chunk.final_score or 0.0) * 10.0, 1.0)

            if overlap_count == 0:
                score = 0.05 * prior
            else:
                score = 0.55 * token_recall + 0.25 * bigram_recall + 0.15 * exact_phrase + 0.05 * prior
            score = max(0.0, min(1.0, score))

            updated = chunk.model_copy()
            updated.rerank_score = score
            updated.final_score = score
            reranked.append(updated)

        reranked.sort(key=lambda c: (c.rerank_score or 0.0, c.rrf_score or 0.0), reverse=True)
        return reranked[:top_k]


def build_reranker(
    backend: str,
    model_name: str,
    preload: bool = False,
) -> RerankerProvider:
    if backend == "lexical":
        return LexicalCrossEncoderReranker()
    return CrossEncoderReranker(model_name=model_name, preload=preload)
