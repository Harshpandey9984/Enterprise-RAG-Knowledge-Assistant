from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.parser import ParsedDocument


@dataclass(slots=True)
class TextChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    content: str


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _split_long_segment(text: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph/sentence cleanly on word boundaries."""
    words = text.split()
    if not words:
        return []
    segments: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > max_chars:
            segments.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added
    if current:
        segments.append(" ".join(current))
    return segments


def chunk_document(
    parsed: ParsedDocument,
    *,
    document_id: str,
    chunk_size_chars: int = 1000,
    chunk_overlap_chars: int = 180,
) -> list[TextChunk]:
    """Split a parsed document into overlapping sentence-aware chunks with page provenance."""
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")
    if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be >= 0 and < chunk_size_chars")

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in parsed.pages:
        raw_units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(page.text) if u.strip()]
        units: list[str] = []
        for unit in raw_units:
            if len(unit) > chunk_size_chars:
                units.extend(_split_long_segment(unit, chunk_size_chars))
            else:
                units.append(unit)

        current_units: list[str] = []
        current_len = 0

        for unit in units:
            sep_len = 1 if current_units else 0
            if current_units and current_len + sep_len + len(unit) > chunk_size_chars:
                chunk_text = " ".join(current_units).strip()
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}:{page.page_number}:{global_idx}",
                        page_number=page.page_number,
                        chunk_index=global_idx,
                        content=chunk_text,
                    )
                )
                global_idx += 1

                # Build overlap tail from most recent units up to chunk_overlap_chars
                overlap_units: list[str] = []
                overlap_len = 0
                if chunk_overlap_chars > 0:
                    for prev_unit in reversed(current_units):
                        candidate_len = overlap_len + len(prev_unit) + (1 if overlap_units else 0)
                        if candidate_len > chunk_overlap_chars and overlap_units:
                            break
                        if len(prev_unit) > chunk_overlap_chars and not overlap_units:
                            # Take tail words of an oversized unit
                            tail = prev_unit[-chunk_overlap_chars:].lstrip()
                            space_idx = tail.find(" ")
                            if space_idx != -1 and space_idx + 1 < len(tail):
                                tail = tail[space_idx + 1 :]
                            if tail:
                                overlap_units.insert(0, tail)
                            break
                        overlap_units.insert(0, prev_unit)
                        overlap_len = candidate_len

                current_units = overlap_units
                current_len = sum(len(u) for u in current_units) + max(len(current_units) - 1, 0)

            current_units.append(unit)
            current_len += (1 if len(current_units) > 1 else 0) + len(unit)

        if current_units:
            chunk_text = " ".join(current_units).strip()
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}:{page.page_number}:{global_idx}",
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    content=chunk_text,
                )
            )
            global_idx += 1

    return chunks
