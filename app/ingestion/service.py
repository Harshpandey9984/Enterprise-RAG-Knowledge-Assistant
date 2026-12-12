from __future__ import annotations

import hashlib
from uuid import uuid4

from app.cache.redis_cache import CacheBackend
from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError, PayloadTooLargeError
from app.db.repository import ChunkInput, VectorFTSRepository
from app.guardrails.pii import PIIRedactor
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import parse_document
from app.retrieval.embeddings import EmbeddingProvider
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)


class IngestionService:
    """Handles document parsing, PII policy, chunking, embedding, persistence, and cache invalidation."""

    def __init__(
        self,
        *,
        repository: VectorFTSRepository,
        embedder: EmbeddingProvider,
        cache: CacheBackend,
        pii_redactor: PIIRedactor,
        settings: Settings,
    ) -> None:
        self._repo = repository
        self._embedder = embedder
        self._cache = cache
        self._pii = pii_redactor
        self._settings = settings

    def ingest_file(
        self,
        *,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> DocumentUploadResponse:
        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise PayloadTooLargeError(
                f"File exceeds maximum allowed size of {self._settings.max_upload_mb} MB."
            )

        sha256 = hashlib.sha256(content).hexdigest()
        existing = self._repo.get_by_sha256(sha256)
        if existing is not None:
            return DocumentUploadResponse(
                document=existing,
                deduplicated=True,
                corpus_version=self._cache.get_corpus_version(),
                pii_entities_redacted=0,
            )

        parsed = parse_document(filename=filename, content=content, content_type=content_type)
        document_id = str(uuid4())
        chunks = chunk_document(
            parsed,
            document_id=document_id,
            chunk_size_chars=self._settings.chunk_size_chars,
            chunk_overlap_chars=self._settings.chunk_overlap_chars,
        )

        pii_count = 0
        chunk_texts: list[str] = []
        for chunk in chunks:
            text = chunk.content
            if self._settings.enable_pii_redaction and self._settings.redact_pii_in_storage:
                res = self._pii.redact(text)
                text = res.redacted_text
                pii_count += res.total_redactions
                chunk.content = text
            chunk_texts.append(text)

        embeddings = self._embedder.embed_documents(chunk_texts)
        chunk_inputs = [
            ChunkInput(
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding=embedding,
                metadata={"filename": parsed.filename, "page_number": chunk.page_number},
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        summary = self._repo.create_document(
            document_id=document_id,
            filename=parsed.filename,
            content_type=parsed.content_type,
            sha256=sha256,
            page_count=parsed.page_count,
            metadata={"size_bytes": len(content)},
            chunks=chunk_inputs,
        )
        new_version = self._cache.bump_corpus_version()
        return DocumentUploadResponse(
            document=summary,
            deduplicated=False,
            corpus_version=new_version,
            pii_entities_redacted=pii_count,
        )

    def list_documents(self) -> DocumentListResponse:
        docs = self._repo.list_documents()
        return DocumentListResponse(
            documents=docs,
            total=len(docs),
            corpus_version=self._cache.get_corpus_version(),
        )

    def delete_document(self, document_id: str) -> DocumentDeleteResponse:
        deleted = self._repo.delete_document(document_id)
        if not deleted:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
        new_version = self._cache.bump_corpus_version()
        return DocumentDeleteResponse(
            deleted=True,
            document_id=document_id,
            corpus_version=new_version,
        )
