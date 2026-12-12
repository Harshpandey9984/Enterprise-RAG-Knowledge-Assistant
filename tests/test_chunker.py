from __future__ import annotations

import pytest
from app.core.exceptions import DocumentParseError, UnsupportedDocumentError
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import parse_document
from tests.conftest import make_minimal_pdf


def test_parse_pdf_extracts_multipage_text() -> None:
    pdf_bytes = make_minimal_pdf(
        [
            "Page one discusses pgvector HNSW indexing.",
            "Page two covers Redis corpus-version cache invalidation.",
        ]
    )
    parsed = parse_document("architecture.pdf", pdf_bytes, "application/pdf")
    assert parsed.page_count == 2
    assert "pgvector HNSW" in parsed.pages[0].text
    assert "Redis corpus-version" in parsed.pages[1].text


def test_parse_rejects_unsupported_extension_and_empty_file() -> None:
    with pytest.raises(UnsupportedDocumentError):
        parse_document("payload.exe", b"binary")

    with pytest.raises(DocumentParseError):
        parse_document("empty.txt", b"   \n  ")


def test_chunk_document_preserves_overlap_and_page_provenance() -> None:
    content = (
        "Sentence one establishes the enterprise SLA of 99.95 percent availability. "
        "Sentence two specifies PostgreSQL synchronous replication across zones. "
        "Sentence three defines Redis persistence using AOF everysec mode. "
        "Sentence four requires escalation within 15 minutes for SEV-1 incidents."
    )
    parsed = parse_document("sla.txt", content.encode("utf-8"))
    chunks = chunk_document(
        parsed,
        document_id="doc-1",
        chunk_size_chars=170,
        chunk_overlap_chars=50,
    )
    assert len(chunks) >= 2
    assert all(c.page_number == 1 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Ensure overlap carries context from chunk 0 into chunk 1
    assert any(word in chunks[1].content for word in chunks[0].content.split()[-6:])
