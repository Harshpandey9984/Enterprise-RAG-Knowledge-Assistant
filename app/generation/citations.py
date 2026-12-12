from __future__ import annotations

import re
from dataclasses import dataclass

from app.schemas.query import Citation, RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(slots=True)
class VerifiedAnswer:
    answer: str
    grounded: bool
    citations: list[Citation]
    used_indices: list[int]


def is_idk_response(text: str) -> bool:
    normalized = text.strip().lower()
    return (
        normalized.startswith("i don't know")
        or normalized.startswith("i do not know")
        or "do not contain enough relevant information" in normalized
    )


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        excerpt = chunk.content.strip()
        if len(excerpt) > 280:
            excerpt = excerpt[:277].rstrip() + "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                score=round(float(chunk.final_score), 4),
                excerpt=excerpt,
            )
        )
    return citations


def verify_citations(answer_text: str, chunks: list[RetrievedChunk]) -> VerifiedAnswer:
    """Validate inline [n] citations against retrieved chunks and detect 'I don't know' fallback."""
    cleaned = answer_text.strip()
    if not chunks or is_idk_response(cleaned):
        return VerifiedAnswer(
            answer=cleaned,
            grounded=False,
            citations=[],
            used_indices=[],
        )

    max_idx = len(chunks)
    valid_indices: list[int] = []
    seen: set[int] = set()

    def _filter_tag(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= max_idx:
            if idx not in seen:
                seen.add(idx)
                valid_indices.append(idx)
            return match.group(0)
        return ""

    sanitized_answer = _CITATION_RE.sub(_filter_tag, cleaned)
    sanitized_answer = re.sub(r" {2,}", " ", sanitized_answer).strip()

    all_citations = build_citations(chunks)
    # Require at least one valid citation to consider an answer grounded
    grounded = len(valid_indices) > 0
    return VerifiedAnswer(
        answer=sanitized_answer,
        grounded=grounded,
        citations=all_citations,
        used_indices=valid_indices,
    )
