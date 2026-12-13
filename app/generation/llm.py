from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from app.core.config import Settings
from app.generation.prompts import IDK_FALLBACK_ANSWER, NO_LLM_KEY_GENERAL_HINT


class LLMClient(Protocol):
    @property
    def supports_general_chat(self) -> bool: ...

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str: ...

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]: ...


def _build_message_list(user_prompt: str, messages: list[dict[str, str]] | None) -> list[dict[str, str]]:
    if messages:
        return [*messages, {"role": "user", "content": user_prompt}]
    return [{"role": "user", "content": user_prompt}]


class AnthropicClaudeClient:
    """Async Anthropic Claude API client supporting standard and SSE streaming responses."""

    supports_general_chat = True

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

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=_build_message_list(user_prompt, messages),
        )
        parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        return "".join(parts).strip()

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=_build_message_list(user_prompt, messages),
        ) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text


class OpenAICompatibleLLMClient:
    """Async OpenAI / Groq / OpenAI-compatible Chat Completions client via httpx."""

    supports_general_chat = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None,
        stream: bool,
    ) -> dict[str, object]:
        full_messages = [{"role": "system", "content": system_prompt}]
        full_messages.extend(_build_message_list(user_prompt, messages))
        return {
            "model": self._model,
            "messages": full_messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "stream": stream,
        }

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=self._payload(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    messages=messages,
                    stream=False,
                ),
            )
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        async with httpx.AsyncClient(timeout=60.0) as client, client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers=self._headers(),
            json=self._payload(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                messages=messages,
                stream=True,
            ),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                text = delta.get("content")
                if text:
                    yield text


class GeminiLLMClient:
    """Async Google Gemini REST API client with fast model failover on 404/429/503."""

    supports_general_chat = True
    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._client: httpx.AsyncClient | None = None
        self._discovered_models: list[str] | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=8.0),
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _payload(
        self,
        *,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None,
        disable_thinking: bool = True,
    ) -> dict[str, object]:
        contents: list[dict[str, object]] = []
        for msg in _build_message_list(user_prompt, messages):
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        gen_cfg: dict[str, object] = {
            "maxOutputTokens": max(self._max_tokens, 4096),
            "temperature": self._temperature,
        }
        if disable_thinking:
            lower = model_name.lower()
            if "gemini-3" in lower or "gemini-4" in lower:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
            elif "gemini-2.5" in lower:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

    async def _get_candidate_models(self, client: httpx.AsyncClient) -> list[str]:
        if self._discovered_models is not None:
            return self._discovered_models
        resp = await client.get(f"{self._BASE_URL}/models", headers=self._headers())
        if resp.status_code != 200:
            return []
        models = resp.json().get("models", [])
        candidates: list[str] = []
        for m in models:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = (m.get("name") or "").removeprefix("models/")
            lower = name.lower()
            if not lower.startswith("gemini"):
                continue
            if any(
                skip in lower
                for skip in ("embedding", "image", "tts", "audio", "robotics", "computer", "live")
            ):
                continue
            candidates.append(name)

        # Rank fast low-latency Flash-Lite / Flash models first (newest first within tier)
        lite_models = [c for c in reversed(candidates) if "flash-lite" in c.lower()]
        flash_models = [
            c for c in reversed(candidates) if "flash" in c.lower() and "flash-lite" not in c.lower()
        ]
        other_models = [c for c in reversed(candidates) if "flash" not in c.lower()]
        ordered = [*lite_models, *flash_models, *other_models]
        self._discovered_models = ordered
        return ordered

    async def _next_fallback_model(
        self, client: httpx.AsyncClient, tried: set[str]
    ) -> str | None:
        candidates = await self._get_candidate_models(client)
        for cand in candidates:
            if cand not in tried:
                return cand
        return None

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        client = self._get_client()
        current_model = self._model
        tried: set[str] = set()
        disable_thinking = True

        for _ in range(5):
            tried.add(current_model)
            payload = self._payload(
                model_name=current_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                messages=messages,
                disable_thinking=disable_thinking,
            )
            url = f"{self._BASE_URL}/models/{current_model}:generateContent"
            resp = await client.post(url, headers=self._headers(), json=payload)
            if resp.status_code == 400 and disable_thinking:
                disable_thinking = False
                continue
            if resp.status_code in (404, 429, 500, 502, 503, 504):
                nxt = await self._next_fallback_model(client, tried)
                if nxt:
                    current_model = nxt
                    disable_thinking = True
                    continue
                if resp.status_code in (429, 502, 503, 504):
                    await asyncio.sleep(0.4)
                    resp = await client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            self._model = current_model
            data = resp.json()
            break

        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        current_model = self._model
        tried: set[str] = set()
        disable_thinking = True

        for _ in range(5):
            tried.add(current_model)
            payload = self._payload(
                model_name=current_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                messages=messages,
                disable_thinking=disable_thinking,
            )
            url = f"{self._BASE_URL}/models/{current_model}:streamGenerateContent?alt=sse"
            async with client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code == 400 and disable_thinking:
                    disable_thinking = False
                    continue
                if resp.status_code in (404, 429, 500, 502, 503, 504):
                    nxt = await self._next_fallback_model(client, tried)
                    if nxt:
                        current_model = nxt
                        disable_thinking = True
                        continue
                resp.raise_for_status()
                self._model = current_model
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    chunk = json.loads(raw)
                    parts = chunk.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    for p in parts:
                        if p.get("thought"):
                            continue
                        text = p.get("text")
                        if text:
                            yield text
                return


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
    """Local grounded extractive generator used when no external LLM API key is set."""

    supports_general_chat = False

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        blocks = _BLOCK_RE.findall(user_prompt)
        if not blocks:
            return (
                NO_LLM_KEY_GENERAL_HINT
                if "Context Passages:" not in user_prompt
                else IDK_FALLBACK_ANSWER
            )

        q_match = _QUESTION_RE.search(user_prompt)
        question = q_match.group(1) if q_match else ""
        q_tokens = {
            t
            for t in _TOKEN_RE.findall(question.lower())
            if len(t) > 2 and t not in _STOPWORDS
        }

        if not q_tokens:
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

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        full = await self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            messages=messages,
        )
        words = full.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(0)


class ScriptedLLM:
    """Deterministic LLM stub for unit tests."""

    supports_general_chat = True

    def __init__(self, response_text: str) -> None:
        self._response = response_text

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        return self._response

    async def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        messages: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        for token in self._response.split(" "):
            yield token + " "
            await asyncio.sleep(0)


def build_llm_client(settings: Settings) -> LLMClient:
    """Select the configured LLM backend (Claude > OpenAI > Groq > Gemini > Local Fallback)."""
    if settings.anthropic_api_key.strip():
        return AnthropicClaudeClient(
            api_key=settings.anthropic_api_key.strip(),
            model=settings.anthropic_model,
            max_tokens=settings.anthropic_max_tokens,
            temperature=settings.anthropic_temperature,
        )
    if settings.openai_api_key.strip():
        return OpenAICompatibleLLMClient(
            api_key=settings.openai_api_key.strip(),
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            max_tokens=settings.anthropic_max_tokens,
            temperature=settings.anthropic_temperature,
        )
    if settings.groq_api_key.strip():
        return OpenAICompatibleLLMClient(
            api_key=settings.groq_api_key.strip(),
            base_url="https://api.groq.com/openai/v1",
            model=settings.groq_model,
            max_tokens=settings.anthropic_max_tokens,
            temperature=settings.anthropic_temperature,
        )
    if settings.gemini_api_key.strip():
        return GeminiLLMClient(
            api_key=settings.gemini_api_key.strip(),
            model=settings.gemini_model,
            max_tokens=settings.anthropic_max_tokens,
            temperature=settings.anthropic_temperature,
        )
    return ExtractiveFallbackLLM()
