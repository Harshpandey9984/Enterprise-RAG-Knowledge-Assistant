from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import DocumentChunkRecord, DocumentRecord
from app.db.repository import ChunkInput, tokenize_text
from app.schemas.documents import DocumentSummary
from app.schemas.query import RetrievedChunk


class PostgresVectorFTSRepository:
    """Production repository backed by PostgreSQL + pgvector HNSW + GIN FTS."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_summary(row: DocumentRecord) -> DocumentSummary:
        return DocumentSummary(
            id=row.id,
            filename=row.filename,
            content_type=row.content_type,
            sha256=row.sha256,
            page_count=row.page_count,
            chunk_count=row.chunk_count,
            created_at=row.created_at,
            metadata=row.metadata_json,
        )

    def get_by_sha256(self, sha256: str) -> DocumentSummary | None:
        with self._session_factory() as session:
            row = session.scalar(select(DocumentRecord).where(DocumentRecord.sha256 == sha256))
            return self._to_summary(row) if row else None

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
        with self._session_factory() as session:
            doc = DocumentRecord(
                id=document_id or str(uuid4()),
                filename=filename,
                content_type=content_type,
                sha256=sha256,
                page_count=page_count,
                chunk_count=len(chunks),
                metadata_json=metadata,
            )
            session.add(doc)
            for chunk in chunks:
                session.add(
                    DocumentChunkRecord(
                        id=chunk.chunk_id,
                        document_id=doc.id,
                        filename=filename,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        embedding=chunk.embedding,
                        metadata_json=chunk.metadata,
                    )
                )
            session.commit()
            session.refresh(doc)
            return self._to_summary(doc)

    def list_documents(self) -> list[DocumentSummary]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(DocumentRecord).order_by(DocumentRecord.created_at.desc())
            ).all()
            return [self._to_summary(r) for r in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._session_factory() as session:
            row = session.get(DocumentRecord, document_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    def count_chunks(self) -> int:
        with self._session_factory() as session:
            return int(session.scalar(select(func.count(DocumentChunkRecord.id))) or 0)

    def vector_search(
        self,
        query_embedding: list[float],
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        with self._session_factory() as session:
            session.execute(text("SET LOCAL hnsw.ef_search = 64"))
            distance = DocumentChunkRecord.embedding.cosine_distance(query_embedding)
            similarity = (1.0 - distance).label("vector_score")
            stmt = select(DocumentChunkRecord, similarity)
            if document_ids:
                stmt = stmt.where(DocumentChunkRecord.document_id.in_(document_ids))
            stmt = stmt.order_by(distance.asc()).limit(limit)
            rows = session.execute(stmt).all()
            return [
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    vector_score=float(score),
                    final_score=float(score),
                )
                for chunk, score in rows
            ]

    def fts_search(
        self,
        query_text: str,
        *,
        limit: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        cleaned = " ".join(tokenize_text(query_text))
        if not cleaned:
            return []
        with self._session_factory() as session:
            ts_query = func.websearch_to_tsquery("english", query_text)
            rank = func.ts_rank_cd(DocumentChunkRecord.content_tsv, ts_query).label("fts_score")
            stmt = (
                select(DocumentChunkRecord, rank)
                .where(DocumentChunkRecord.content_tsv.op("@@")(ts_query))
            )
            if document_ids:
                stmt = stmt.where(DocumentChunkRecord.document_id.in_(document_ids))
            stmt = stmt.order_by(rank.desc()).limit(limit)
            rows = session.execute(stmt).all()
            return [
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    fts_score=float(score),
                    final_score=float(score),
                )
                for chunk, score in rows
            ]

    def health_check(self) -> bool:
        try:
            with self._session_factory() as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
