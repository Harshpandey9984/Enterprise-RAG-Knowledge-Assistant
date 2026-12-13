from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from typing import Protocol

from app.generation.prompts import IDK_FALLBACK_ANSWER


class LLMClient(Protocol):
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...

    async def stream(self, *, system_prompt: str, user_prompt: str) -> AsyncIterator[str]: ...


class AnthropicClaudeClient:
    """Async Anthropic Claude API client supporting both standard and SSE streaming responses."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return "".join(parts).strip()

    async def stream(self, *, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text


_BLOCK_RE = re.compile(
    r"\[(\d+)\]\s+Source:[^\n]+\n(.*?)(?=\n\n---\n\n|\n\nQuestion:|\Z)",
    re.DOTALL,
)
_QUESTION_RE = re.compile(r"Question:\s*(.+?)\n\nAnswer", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "how", "in", "into", "is", "it",
        "its", "of", "on", "or", "that", "the", "their", "this", "to", "was",
        "were", "what", "when", "where", "which", "who", "why", "will", "with",
    }
)


class ExtractiveFallbackLLM:
    """Local grounded extractive generator used when ANTHROPIC_API_KEY is unset."""

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        blocks = _BLOCK_RE.findall(user_prompt)
        q_match = _QUESTION_RE.search(user_prompt)
        question = q_match.group(1) if q_match else ""
        q_tokens = {
            t
            for t in _TOKEN_RE.findall(question.lower())
            if len(t) > 2 and t not in _STOPWORDS
        }

        if not blocks or not q_tokens:
            return IDK_FALLBACK_ANSWER

        min_hits = 2 if len(q_tokens) >= 4 else 1
        scored_sentences: list[tuple[float, str, str]] = []
        for idx_str, body in blocks:
            block_tokens = set(_TOKEN_RE.findall(body.lower()))
            block_hits = len(q_tokens & block_tokens)
            if block_hits < min_hits:
                continue
            block_overlap = block_hits / max(len(q_tokens), 1)
            sentences = re.split(r"(?<=[.!?])\s+", body.strip())
            for sent in sentences:
                s = sent.strip()
                if len(s) < 15:
                    continue
                s_tokens = set(_TOKEN_RE.findall(s.lower()))
                hits = len(q_tokens & s_tokens)
                if hits >= 1:
                    sent_overlap = hits / max(len(q_tokens), 1)
                    scored_sentences.append((sent_overlap + 0.25 * block_overlap, idx_str, s))

        if not scored_sentences:
            return IDK_FALLBACK_ANSWER

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        chosen: list[str] = []
        seen_text: set[str] = set()
        for _score, idx_str, sent in scored_sentences[:3]:
            if sent in seen_text:
                continue
            seen_text.add(sent)
            chosen.append(f"{sent.rstrip('.')} [{idx_str}].")

        return " ".join(chosen) if chosen else IDK_FALLBACK_ANSWER

    async def stream(self, *, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        full = await self.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        words = full.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(0)


class ScriptedLLM:
    """Deterministic LLM stub for unit tests."""

    def __init__(self, response_text: str) -> None:
        self._response = response_text

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return self._response

    async def stream(self, *, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        for token in self._response.split(" "):
            yield token + " "
            await asyncio.sleep(0)
