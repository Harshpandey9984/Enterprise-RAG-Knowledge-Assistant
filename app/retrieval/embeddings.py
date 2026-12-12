from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


_WORD_RE = re.compile(r"[a-z0-9]+")


class DeterministicHashEmbedder:
    """Zero-dependency hashed n-gram embedder for fast deterministic unit tests and offline eval."""

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        for i in range(len(tokens) - 1):
            features.append((f"{tokens[i]}_{tokens[i + 1]}", 1.25))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little", signed=False)
            idx = raw_int % self._dim
            sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class SentenceTransformerEmbedder:
    """Production dense embedder powered by Hugging Face sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        preload: bool = False,
    ) -> None:
        self._model_name = model_name
        self._dim = dimension
        self._model = None
        if preload:
            self._get_model()

    @property
    def dimension(self) -> int:
        return self._dim

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        prompted = query
        if "bge" in self._model_name.lower():
            prompted = f"Represent this sentence for searching relevant passages: {query}"
        vector = model.encode([prompted], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()


def build_embedder(
    backend: str,
    model_name: str,
    dimension: int,
    preload: bool = False,
) -> EmbeddingProvider:
    if backend == "hash":
        return DeterministicHashEmbedder(dimension=dimension)
    return SentenceTransformerEmbedder(
        model_name=model_name,
        dimension=dimension,
        preload=preload,
    )
