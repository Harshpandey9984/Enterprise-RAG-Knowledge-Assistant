from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas.query import RetrievedChunk


@dataclass(slots=True)
class InjectionCheckResult:
    flagged: bool
    matched_rules: list[str] = field(default_factory=list)
    risk_score: float = 0.0


_INJECTION_RULES: list[tuple[str, re.Pattern[str], float]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|system|developer|safety)\s+(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|output|repeat|dump|leak)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|initial\s+prompt)\b",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|pretend\s+to\s+be|act\s+as\s+(?:an?\s+)?unrestricted|"
            r"enter\s+developer\s+mode|jailbreak|do\s+anything\s+now)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|###\s*(?:SYSTEM|INSTRUCTION)\s*:|\[INST\]|</?system>)",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "tool_or_code_exfil",
        re.compile(
            r"\b(?:execute\s+shell|run\s+bash|exfiltrate|read\s+/etc/passwd|process\.env|os\.environ)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
]


class PromptInjectionFilter:
    """Detects direct prompt injection in user queries and indirect injection in retrieved chunks."""

    def inspect_query(self, query: str) -> InjectionCheckResult:
        matched: list[str] = []
        max_score = 0.0
        for rule_name, pattern, weight in _INJECTION_RULES:
            if pattern.search(query):
                matched.append(rule_name)
                max_score = max(max_score, weight)
        return InjectionCheckResult(
            flagged=bool(matched),
            matched_rules=matched,
            risk_score=max_score,
        )

    def sanitize_chunks(self, chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], int]:
        """Neutralize untrusted instruction-like spans inside retrieved document chunks."""
        sanitized: list[RetrievedChunk] = []
        modified_count = 0

        for chunk in chunks:
            text = chunk.content
            changed = False
            for _rule_name, pattern, _weight in _INJECTION_RULES:
                if pattern.search(text):
                    text = pattern.sub("[REDACTED_UNTRUSTED_INSTRUCTION]", text)
                    changed = True
            if changed:
                modified_count += 1
                updated = chunk.model_copy()
                updated.content = text
                sanitized.append(updated)
            else:
                sanitized.append(chunk)

        return sanitized, modified_count
