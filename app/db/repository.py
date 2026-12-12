from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

from app.schemas.documents import DocumentSummary
from app.schemas.query import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(text_value: str) -> list[str]:
    return _TOKEN_RE.findall(text_value.lower())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(slots=True)
class ChunkInput:
    chunk_id: str
    page_number: int
    chunk_index: int
    content: str
    embedding: list[float]
    metadata: dict[str, Any]


class VectorFTSRepository(Protocol):
    """Repository abstraction supporting pgvector + Postgres FTS and in-memory testing."""

    def get_by_sha256(self, sha256: str) -> DocumentSummary | None: ...

    def create_document(
        self,
        *,
        document_id: str,
        filename: str,
        content_type: str,
        sha256: str,
        page_count: int,
        metadata: dict[str, Any],
        chunks: list[ChunkInput],
    ) -> DocumentSummary: ...

    def list_documents(self) -> list[DocumentSummary]: ...

    def delete_document(self, document_id: str) -> bool: ...

    def count_chunks(self) -> int: ...

    def vector_search(
        self,
        query_embedding: list[float],
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def fts_search(
        self,
        query_text: str,
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def health_check(self) -> bool: ...


@dataclass(slots=True)
class _StoredInMemoryChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    embedding: list[float]
    tokens: list[str]
    term_counts: Counter[str]


class InMemoryVectorFTSRepository:
    """In-memory vector + BM25 full-text repository for unit tests and offline evaluation."""

    def __init__(self) -> None:
        self._documents: dict[str, DocumentSummary] = {}
        self._chunks: dict[str, _StoredInMemoryChunk] = {}

    def get_by_sha256(self, sha256: str) -> DocumentSummary | None:
        for doc in self._documents.values():
            if doc.sha256 == sha256:
                return doc
        return None

    def create_document(
        self,
        *,
        document_id: str,
        filename: str,
        content_type: str,
        sha256: str,
        page_count: int,
        metadata: dict[str, Any],
        chunks: list[ChunkInput],
    ) -> DocumentSummary:
        doc_id = document_id or str(uuid4())
        summary = DocumentSummary(
            id=doc_id,
            filename=filename,
            content_type=content_type,
            sha256=sha256,
            page_count=page_count,
            chunk_count=len(chunks),
            created_at=datetime.now(UTC),
            metadata=metadata,
        )
        self._documents[doc_id] = summary
        for c in chunks:
            tokens = tokenize_text(c.content)
            self._chunks[c.chunk_id] = _StoredInMemoryChunk(
                chunk_id=c.chunk_id,
                document_id=doc_id,
                filename=filename,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                content=c.content,
                embedding=list(c.embedding),
                tokens=tokens,
                term_counts=Counter(tokens),
            )
        return summary

    def list_documents(self) -> list[DocumentSummary]:
        return sorted(self._documents.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id: str) -> bool:
        if document_id not in self._documents:
            return False
        del self._documents[document_id]
        to_delete = [cid for cid, c in self._chunks.items() if c.document_id == document_id]
        for cid in to_delete:
            del self._chunks[cid]
        return True

    def count_chunks(self) -> int:
        return len(self._chunks)

    def vector_search(
        self,
        query_embedding: list[float],
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        allowed = set(document_ids) if document_ids else None
        scored: list[tuple[float, _StoredInMemoryChunk]] = []
        for chunk in self._chunks.values():
            if allowed is not None and chunk.document_id not in allowed:
                continue
            sim = _cosine_similarity(query_embedding, chunk.embedding)
            scored.append((sim, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                vector_score=float(score),
                final_score=float(score),
            )
            for score, chunk in scored[:limit]
        ]

    def fts_search(
        self,
        query_text: str,
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize_text(query_text)
        if not q_tokens:
            return []
        allowed = set(document_ids) if document_ids else None
        candidates = [
            c
            for c in self._chunks.values()
            if allowed is None or c.document_id in allowed
        ]
        if not candidates:
            return []

        n_docs = len(candidates)
        avg_dl = sum(len(c.tokens) for c in candidates) / max(n_docs, 1)
        k1 = 1.5
        b = 0.75

        df: dict[str, int] = {}
        unique_q = set(q_tokens)
        for term in unique_q:
            df[term] = sum(1 for c in candidates if c.term_counts[term] > 0)

        scored: list[tuple[float, _StoredInMemoryChunk]] = []
        for chunk in candidates:
            dl = max(len(chunk.tokens), 1)
            score = 0.0
            for term in unique_q:
                tf = chunk.term_counts[term]
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                fts_score=float(score),
                final_score=float(score),
            )
            for score, chunk in scored[:limit]
        ]

    def health_check(self) -> bool:
        return True
