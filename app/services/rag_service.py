from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from functools import partial

import anyio

from app.cache.redis_cache import CacheBackend
from app.core.config import Settings
from app.core.exceptions import PromptInjectionDetectedError, UpstreamLLMError
from app.generation.citations import build_citations, verify_citations
from app.generation.llm import LLMClient
from app.generation.prompts import (
    CITATION_SYSTEM_PROMPT,
    GENERAL_ASSISTANT_SYSTEM_PROMPT,
    HYBRID_CHAT_AND_RAG_SYSTEM_PROMPT,
    IDK_FALLBACK_ANSWER,
    build_user_prompt,
    strip_export_command_clauses,
)
from app.guardrails.injection import PromptInjectionFilter
from app.guardrails.pii import PIIRedactor
from app.retrieval.service import RetrievalService
from app.schemas.query import (
    ChatTurn,
    GuardrailReport,
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class RagService:
    """End-to-end Enterprise RAG orchestrator with guardrails, Redis cache, hybrid retrieval, and SSE."""

    _DOC_INTENT_RE = re.compile(
        r"\b(doc|docs|document|documents|pdf|file|files|uploaded|attachment|policy|runbook|sla|handbook|report|syllabus)\b",
        re.IGNORECASE,
    )
    _CITE_MARKER_RE = re.compile(r"\[\d+\]")

    def __init__(
        self,
        *,
        retrieval: RetrievalService,
        llm: LLMClient,
        cache: CacheBackend,
        injection_filter: PromptInjectionFilter,
        pii_redactor: PIIRedactor,
        settings: Settings,
    ) -> None:
        self._retrieval = retrieval
        self._llm = llm
        self._cache = cache
        self._injection = injection_filter
        self._pii = pii_redactor
        self._settings = settings

    def _apply_query_guardrails(self, question: str) -> tuple[str, GuardrailReport]:
        report = GuardrailReport()
        if self._settings.enable_prompt_injection_filter:
            check = self._injection.inspect_query(question)
            if check.flagged:
                report.injection_flagged = True
                report.injection_rules = check.matched_rules
                if self._settings.block_on_injection:
                    raise PromptInjectionDetectedError(
                        "Query blocked by prompt-injection guardrail.",
                        matched_rules=check.matched_rules,
                    )

        cleaned_question = question
        if self._settings.enable_pii_redaction:
            pii_res = self._pii.redact(question)
            cleaned_question = pii_res.redacted_text
            report.pii_redacted_query = pii_res.counts_by_type

        return cleaned_question, report

    def _apply_context_guardrails(
        self,
        chunks: list[RetrievedChunk],
        report: GuardrailReport,
    ) -> list[RetrievedChunk]:
        working = chunks
        if self._settings.enable_prompt_injection_filter:
            working, sanitized_count = self._injection.sanitize_chunks(working)
            report.context_sanitized_chunks = sanitized_count

        if self._settings.enable_pii_redaction and self._settings.redact_pii_before_llm:
            redacted_chunks: list[RetrievedChunk] = []
            ctx_counts: dict[str, int] = {}
            for chunk in working:
                pii_res = self._pii.redact(chunk.content)
                for k, v in pii_res.counts_by_type.items():
                    ctx_counts[k] = ctx_counts.get(k, 0) + v
                updated = chunk.model_copy()
                updated.content = pii_res.redacted_text
                redacted_chunks.append(updated)
            report.pii_redacted_context = ctx_counts
            working = redacted_chunks

        return working

    def _build_retrieval_query(self, question: str, history: list[dict[str, str]]) -> str:
        """Anchor short follow-ups with the primary conversation topic so unrelated docs don't hijack."""
        if not history or len(question.split()) > 10:
            return question
        user_turns = [
            strip_export_command_clauses(m["content"]).strip()
            for m in history
            if m.get("role") == "user" and m.get("content", "").strip()
        ]
        if not user_turns:
            return question
        anchor = user_turns[0][:140]
        latest = user_turns[-1][:140]
        parts = [anchor]
        if latest != anchor:
            parts.append(latest)
        parts.append(question)
        return " ".join(parts)

    def _compute_rag_threshold(
        self,
        *,
        question: str,
        use_hybrid_chat: bool,
        document_ids: list[str] | None,
        history: list[dict[str, str]],
    ) -> float:
        if not (use_hybrid_chat and not document_ids):
            return self._settings.min_relevance_score
        if history:
            prior_assistant_has_cites = any(
                m.get("role") == "assistant" and bool(self._CITE_MARKER_RE.search(m.get("content", "")))
                for m in history
            )
            if not prior_assistant_has_cites and not self._DOC_INTENT_RE.search(question):
                return max(self._settings.min_relevance_score, 0.50)
        return max(self._settings.min_relevance_score, 0.25)

    def _sanitize_history(self, history: list[ChatTurn]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for turn in history:
            content = turn.content
            if self._settings.enable_pii_redaction:
                content = self._pii.redact(content).redacted_text
            messages.append({"role": turn.role, "content": content})
        return messages

    async def answer(self, request: QueryRequest) -> QueryResponse:
        t_start = time.perf_counter()
        cleaned_question, guardrails = self._apply_query_guardrails(request.question)
        model_question = strip_export_command_clauses(cleaned_question)
        safe_history = self._sanitize_history(request.history)

        corpus_version = self._cache.get_corpus_version()
        use_cache = request.use_cache and not safe_history
        cache_key = self._cache.make_query_key(
            corpus_version=corpus_version,
            mode=request.mode.value,
            top_k=request.top_k,
            query=cleaned_question,
            document_ids=request.document_ids,
            general_fallback=request.general_fallback,
        )

        if use_cache:
            cached = self._cache.get_json(cache_key)
            if cached is not None:
                resp = QueryResponse.model_validate(cached)
                resp.cache_hit = True
                resp.latency.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return resp

        retrieval_query = self._build_retrieval_query(model_question, safe_history)
        retrieval_res = await anyio.to_thread.run_sync(
            partial(
                self._retrieval.retrieve,
                retrieval_query,
                mode=request.mode,
                top_k=request.top_k,
                document_ids=request.document_ids,
            )
        )

        chunks = retrieval_res.chunks
        use_hybrid_chat = request.general_fallback and self._llm.supports_general_chat
        rag_threshold = self._compute_rag_threshold(
            question=model_question,
            use_hybrid_chat=use_hybrid_chat,
            document_ids=request.document_ids,
            history=safe_history,
        )
        if not chunks or chunks[0].final_score < rag_threshold:
            if request.general_fallback:
                t_gen = time.perf_counter()
                try:
                    general_answer = await self._llm.generate(
                        system_prompt=GENERAL_ASSISTANT_SYSTEM_PROMPT,
                        user_prompt=model_question,
                        messages=safe_history,
                    )
                except Exception as exc:
                    raise UpstreamLLMError(f"LLM generation failed: {type(exc).__name__}: {exc}") from exc
                generation_ms = (time.perf_counter() - t_gen) * 1000.0
                total_ms = (time.perf_counter() - t_start) * 1000.0
                resp = QueryResponse(
                    answer=general_answer,
                    grounded=False,
                    answer_source="general_llm",
                    citations=[],
                    used_citation_indices=[],
                    mode=request.mode,
                    cache_hit=False,
                    corpus_version=corpus_version,
                    latency=LatencyBreakdown(
                        retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                        rerank_ms=round(retrieval_res.rerank_ms, 2),
                        generation_ms=round(generation_ms, 2),
                        total_ms=round(total_ms, 2),
                    ),
                    guardrails=guardrails,
                )
                if use_cache and self._llm.supports_general_chat:
                    self._cache.set_json(
                        cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
                    )
                return resp

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            resp = QueryResponse(
                answer=IDK_FALLBACK_ANSWER,
                grounded=False,
                answer_source="fallback",
                citations=[],
                used_citation_indices=[],
                mode=request.mode,
                cache_hit=False,
                corpus_version=corpus_version,
                latency=LatencyBreakdown(
                    retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                    rerank_ms=round(retrieval_res.rerank_ms, 2),
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                guardrails=guardrails,
            )
            if use_cache:
                self._cache.set_json(
                    cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
                )
            return resp

        safe_chunks = self._apply_context_guardrails(chunks, guardrails)
        user_prompt = build_user_prompt(model_question, safe_chunks)
        use_hybrid_chat = request.general_fallback and self._llm.supports_general_chat
        sys_prompt = HYBRID_CHAT_AND_RAG_SYSTEM_PROMPT if use_hybrid_chat else CITATION_SYSTEM_PROMPT

        t_gen = time.perf_counter()
        try:
            raw_answer = await self._llm.generate(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                messages=safe_history or None,
            )
        except Exception as exc:
            raise UpstreamLLMError(f"LLM generation failed: {type(exc).__name__}: {exc}") from exc
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        verified = verify_citations(raw_answer, safe_chunks)
        if use_hybrid_chat and not verified.grounded:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            resp = QueryResponse(
                answer=verified.answer,
                grounded=False,
                answer_source="general_llm",
                citations=[],
                used_citation_indices=[],
                mode=request.mode,
                cache_hit=False,
                corpus_version=corpus_version,
                latency=LatencyBreakdown(
                    retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                    rerank_ms=round(retrieval_res.rerank_ms, 2),
                    generation_ms=round(generation_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
                guardrails=guardrails,
            )
            if use_cache:
                self._cache.set_json(
                    cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
                )
            return resp

        total_ms = (time.perf_counter() - t_start) * 1000.0
        answer_source = "rag" if verified.grounded else "fallback"
        resp = QueryResponse(
            answer=verified.answer,
            grounded=verified.grounded,
            answer_source=answer_source,
            citations=verified.citations,
            used_citation_indices=verified.used_indices,
            mode=request.mode,
            cache_hit=False,
            corpus_version=corpus_version,
            latency=LatencyBreakdown(
                retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                rerank_ms=round(retrieval_res.rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            guardrails=guardrails,
        )
        if use_cache:
            self._cache.set_json(
                cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
            )
        return resp

    async def stream_answer(self, request: QueryRequest) -> AsyncIterator[str]:
        """Yield Server-Sent Events (metadata, token*, done | error) for a RAG query."""
        t_start = time.perf_counter()
        try:
            cleaned_question, guardrails = self._apply_query_guardrails(request.question)
        except PromptInjectionDetectedError as exc:
            yield _format_sse(
                "error",
                {"error": exc.error_code, "message": str(exc), "rules": exc.matched_rules},
            )
            return

        model_question = strip_export_command_clauses(cleaned_question)
        safe_history = self._sanitize_history(request.history)
        corpus_version = self._cache.get_corpus_version()
        use_cache = request.use_cache and not safe_history
        cache_key = self._cache.make_query_key(
            corpus_version=corpus_version,
            mode=request.mode.value,
            top_k=request.top_k,
            query=cleaned_question,
            document_ids=request.document_ids,
            general_fallback=request.general_fallback,
        )

        if use_cache:
            cached = self._cache.get_json(cache_key)
            if cached is not None:
                resp = QueryResponse.model_validate(cached)
                resp.cache_hit = True
                yield _format_sse(
                    "metadata",
                    {
                        "cache_hit": True,
                        "corpus_version": corpus_version,
                        "mode": request.mode.value,
                        "answer_source": resp.answer_source,
                        "citations": [c.model_dump(mode="json") for c in resp.citations],
                        "guardrails": resp.guardrails.model_dump(mode="json"),
                    },
                )
                for chunk_tok in resp.answer.split(" "):
                    yield _format_sse("token", {"text": chunk_tok + " "})
                resp.latency.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                yield _format_sse("done", resp.model_dump(mode="json"))
                return

        retrieval_query = self._build_retrieval_query(model_question, safe_history)
        retrieval_res = await anyio.to_thread.run_sync(
            partial(
                self._retrieval.retrieve,
                retrieval_query,
                mode=request.mode,
                top_k=request.top_k,
                document_ids=request.document_ids,
            )
        )
        chunks = retrieval_res.chunks
        use_hybrid_chat = request.general_fallback and self._llm.supports_general_chat
        rag_threshold = self._compute_rag_threshold(
            question=model_question,
            use_hybrid_chat=use_hybrid_chat,
            document_ids=request.document_ids,
            history=safe_history,
        )

        if not chunks or chunks[0].final_score < rag_threshold:
            if request.general_fallback:
                yield _format_sse(
                    "metadata",
                    {
                        "cache_hit": False,
                        "corpus_version": corpus_version,
                        "mode": request.mode.value,
                        "answer_source": "general_llm",
                        "citations": [],
                        "guardrails": guardrails.model_dump(mode="json"),
                    },
                )
                t_gen = time.perf_counter()
                collected_gen: list[str] = []
                try:
                    async for token in self._llm.stream(
                        system_prompt=GENERAL_ASSISTANT_SYSTEM_PROMPT,
                        user_prompt=model_question,
                        messages=safe_history,
                    ):
                        collected_gen.append(token)
                        yield _format_sse("token", {"text": token})
                except Exception as exc:
                    yield _format_sse(
                        "error",
                        {"error": "upstream_llm_error", "message": f"LLM stream failed: {exc}"},
                    )
                    return
                generation_ms = (time.perf_counter() - t_gen) * 1000.0
                total_ms = (time.perf_counter() - t_start) * 1000.0
                resp = QueryResponse(
                    answer="".join(collected_gen).strip(),
                    grounded=False,
                    answer_source="general_llm",
                    citations=[],
                    used_citation_indices=[],
                    mode=request.mode,
                    cache_hit=False,
                    corpus_version=corpus_version,
                    latency=LatencyBreakdown(
                        retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                        rerank_ms=round(retrieval_res.rerank_ms, 2),
                        generation_ms=round(generation_ms, 2),
                        total_ms=round(total_ms, 2),
                    ),
                    guardrails=guardrails,
                )
                if use_cache and self._llm.supports_general_chat:
                    self._cache.set_json(
                        cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
                    )
                yield _format_sse("done", resp.model_dump(mode="json"))
                return

            yield _format_sse(
                "metadata",
                {
                    "cache_hit": False,
                    "corpus_version": corpus_version,
                    "mode": request.mode.value,
                    "answer_source": "fallback",
                    "citations": [],
                    "guardrails": guardrails.model_dump(mode="json"),
                },
            )
            yield _format_sse("token", {"text": IDK_FALLBACK_ANSWER})
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            resp = QueryResponse(
                answer=IDK_FALLBACK_ANSWER,
                grounded=False,
                answer_source="fallback",
                citations=[],
                used_citation_indices=[],
                mode=request.mode,
                cache_hit=False,
                corpus_version=corpus_version,
                latency=LatencyBreakdown(
                    retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                    rerank_ms=round(retrieval_res.rerank_ms, 2),
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                guardrails=guardrails,
            )
            if use_cache:
                self._cache.set_json(
                    cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
                )
            yield _format_sse("done", resp.model_dump(mode="json"))
            return

        safe_chunks = self._apply_context_guardrails(chunks, guardrails)
        pre_citations = build_citations(safe_chunks)
        yield _format_sse(
            "metadata",
            {
                "cache_hit": False,
                "corpus_version": corpus_version,
                "mode": request.mode.value,
                "answer_source": "rag",
                "citations": [c.model_dump(mode="json") for c in pre_citations],
                "guardrails": guardrails.model_dump(mode="json"),
            },
        )

        user_prompt = build_user_prompt(model_question, safe_chunks)
        use_hybrid_chat = request.general_fallback and self._llm.supports_general_chat
        sys_prompt = HYBRID_CHAT_AND_RAG_SYSTEM_PROMPT if use_hybrid_chat else CITATION_SYSTEM_PROMPT
        t_gen = time.perf_counter()
        collected: list[str] = []
        try:
            async for token in self._llm.stream(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                messages=safe_history or None,
            ):
                collected.append(token)
                yield _format_sse("token", {"text": token})
        except Exception as exc:
            yield _format_sse(
                "error",
                {"error": "upstream_llm_error", "message": f"LLM stream failed: {exc}"},
            )
            return
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        verified = verify_citations("".join(collected), safe_chunks)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        is_general_answer = use_hybrid_chat and not verified.grounded
        resp = QueryResponse(
            answer=verified.answer,
            grounded=verified.grounded,
            answer_source="general_llm" if is_general_answer else ("rag" if verified.grounded else "fallback"),
            citations=[] if is_general_answer else verified.citations,
            used_citation_indices=verified.used_indices,
            mode=request.mode,
            cache_hit=False,
            corpus_version=corpus_version,
            latency=LatencyBreakdown(
                retrieval_ms=round(retrieval_res.retrieval_ms, 2),
                rerank_ms=round(retrieval_res.rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            guardrails=guardrails,
        )
        if use_cache:
            self._cache.set_json(
                cache_key, resp.model_dump(mode="json"), self._settings.cache_ttl_seconds
            )
        yield _format_sse("done", resp.model_dump(mode="json"))
