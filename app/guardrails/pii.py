from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True)
class PIIRedactionResult:
    redacted_text: str
    counts_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        return sum(self.counts_by_type.values())


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SECRET_RE = re.compile(
    r"\b(?:sk-ant-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})\b"
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class PIIRedactor:
    """Detects and redacts sensitive PII & credentials before LLM calls or logging."""

    def redact(self, text: str) -> PIIRedactionResult:
        if not text:
            return PIIRedactionResult(redacted_text=text)

        counts: dict[str, int] = {}

        def _track(entity_type: str, token: str, pattern: re.Pattern[str], source: str) -> str:
            def _repl(_match: re.Match[str]) -> str:
                counts[entity_type] = counts.get(entity_type, 0) + 1
                return token

            return pattern.sub(_repl, source)

        out = _track("secret", "[REDACTED_SECRET]", _SECRET_RE, text)
        out = _track("email", "[REDACTED_EMAIL]", _EMAIL_RE, out)
        out = _track("ssn", "[REDACTED_SSN]", _SSN_RE, out)

        def _card_repl(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"[^0-9]", "", raw)
            if _passes_luhn(digits):
                counts["credit_card"] = counts.get("credit_card", 0) + 1
                return "[REDACTED_CARD]"
            return raw

        out = _CARD_CANDIDATE_RE.sub(_card_repl, out)
        out = _track("phone", "[REDACTED_PHONE]", _PHONE_RE, out)
        out = _track("ipv4", "[REDACTED_IP]", _IPV4_RE, out)

        return PIIRedactionResult(redacted_text=out, counts_by_type=counts)
