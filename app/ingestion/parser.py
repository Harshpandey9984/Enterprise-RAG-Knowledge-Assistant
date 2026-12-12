from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.core.exceptions import DocumentParseError, UnsupportedDocumentError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/octet-stream",
}


@dataclass(slots=True)
class ParsedPage:
    page_number: int
    text: str


@dataclass(slots=True)
class ParsedDocument:
    filename: str
    content_type: str
    pages: list[ParsedPage]

    @property
    def page_count(self) -> int:
        return len(self.pages)


def _normalize_text(raw: str) -> str:
    # Normalize line endings and collapse excessive blank lines while keeping paragraph boundaries
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_document(filename: str, content: bytes, content_type: str | None = None) -> ParsedDocument:
    """Parse PDF, TXT, or Markdown bytes into structured per-page text."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file extension '{ext or 'none'}'. Supported formats: PDF, TXT, MD."
        )

    if not content:
        raise DocumentParseError("Uploaded file is empty.")

    resolved_ct = content_type or (
        "application/pdf" if ext == ".pdf" else "text/markdown" if ext == ".md" else "text/plain"
    )

    if ext == ".pdf":
        return _parse_pdf(filename=filename, content=content, content_type=resolved_ct)
    return _parse_text(filename=filename, content=content, content_type=resolved_ct)


def _parse_pdf(*, filename: str, content: bytes, content_type: str) -> ParsedDocument:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Failed to read PDF '{filename}': {exc}") from exc

    pages: list[ParsedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""
        normalized = _normalize_text(raw_text)
        if normalized:
            pages.append(ParsedPage(page_number=idx, text=normalized))

    if not pages:
        raise DocumentParseError(
            f"PDF '{filename}' contains no extractable text (scanned image PDFs require OCR)."
        )

    return ParsedDocument(filename=filename, content_type=content_type, pages=pages)


def _parse_text(*, filename: str, content: bytes, content_type: str) -> ParsedDocument:
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError:
        decoded = content.decode("latin-1", errors="replace")

    raw_pages = decoded.split("\f")
    pages: list[ParsedPage] = []
    for idx, raw_page in enumerate(raw_pages, start=1):
        normalized = _normalize_text(raw_page)
        if normalized:
            pages.append(ParsedPage(page_number=idx, text=normalized))

    if not pages:
        raise DocumentParseError(f"Text file '{filename}' contains no non-whitespace content.")

    return ParsedDocument(filename=filename, content_type=content_type, pages=pages)
