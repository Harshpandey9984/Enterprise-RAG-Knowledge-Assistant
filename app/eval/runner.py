from __future__ import annotations

import time

from app.cache.redis_cache import InMemoryCacheBackend
from app.core.config import Settings
from app.core.exceptions import PromptInjectionDetectedError
from app.db.repository import InMemoryVectorFTSRepository, VectorFTSRepository
from app.eval.dataset import EVAL_DOCUMENTS, EVAL_QUERIES, EvalDoc, EvalQuery
from app.eval.metrics import compute_hit_at_k, compute_reciprocal_rank, percentile
from app.generation.citations import is_idk_response
from app.generation.llm import ExtractiveFallbackLLM, LLMClient
from app.guardrails.injection import PromptInjectionFilter
from app.guardrails.pii import PIIRedactor
from app.ingestion.service import IngestionService
from app.retrieval.embeddings import DeterministicHashEmbedder, EmbeddingProvider
from app.retrieval.reranker import LexicalCrossEncoderReranker, RerankerProvider
from app.retrieval.service import RetrievalService
from app.schemas.eval import EvalReport, ModeEvalMetrics
from app.schemas.query import QueryRequest, RetrievalMode
from app.services.rag_service import RagService

ALL_MODES: tuple[RetrievalMode, ...] = (
    RetrievalMode.VECTOR,
    RetrievalMode.FTS,
    RetrievalMode.HYBRID_RRF,
    RetrievalMode.HYBRID_RERANK,
)


class EvaluationRunner:
    """Runs benchmark evaluation across all 4 retrieval modes plus guardrail & fallback checks."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._embedder = embedder or DeterministicHashEmbedder(dimension=384)
        self._reranker = reranker or LexicalCrossEncoderReranker()
        self._llm = llm or ExtractiveFallbackLLM()
        self._settings = settings or Settings(
            app_env="test",
            embedding_backend="hash",
            reranker_backend="lexical",
            chunk_size_chars=450,
            chunk_overlap_chars=80,
            min_relevance_score=0.15,
        )

    def _build_isolated_stack(
        self,
        docs: tuple[EvalDoc, ...],
    ) -> tuple[VectorFTSRepository, RetrievalService, RagService]:
        repo = InMemoryVectorFTSRepository()
        cache = InMemoryCacheBackend()
        pii = PIIRedactor()
        injection = PromptInjectionFilter()
        ingestion = IngestionService(
            repository=repo,
            embedder=self._embedder,
            cache=cache,
            pii_redactor=pii,
            settings=self._settings,
        )
        for doc in docs:
            ingestion.ingest_file(
                filename=doc.filename,
                content=doc.content.encode("utf-8"),
                content_type="text/markdown" if doc.filename.endswith(".md") else "text/plain",
            )
        retrieval = RetrievalService(
            repository=repo,
            embedder=self._embedder,
            reranker=self._reranker,
            rrf_k=self._settings.rrf_k,
            candidate_top_k=self._settings.candidate_top_k,
        )
        rag = RagService(
            retrieval=retrieval,
            llm=self._llm,
            cache=cache,
            injection_filter=injection,
            pii_redactor=pii,
            settings=self._settings,
        )
        return repo, retrieval, rag

    async def run(
        self,
        *,
        docs: tuple[EvalDoc, ...] = EVAL_DOCUMENTS,
        queries: tuple[EvalQuery, ...] = EVAL_QUERIES,
        top_k: int = 5,
    ) -> EvalReport:
        repo, retrieval, rag = self._build_isolated_stack(docs)
        answerable = [q for q in queries if q.answerable and q.expected_filename is not None]
        unanswerable = [q for q in queries if not q.answerable and not q.is_injection]
        injections = [q for q in queries if q.is_injection]

        mode_results: list[ModeEvalMetrics] = []
        for mode in ALL_MODES:
            hit1_list: list[float] = []
            hit3_list: list[float] = []
            hit5_list: list[float] = []
            rr_list: list[float] = []
            latencies_ms: list[float] = []

            for q in answerable:
                t0 = time.perf_counter()
                res = retrieval.retrieve(q.question, mode=mode, top_k=top_k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                ranked_files = [c.filename for c in res.chunks]
                expected = q.expected_filename or ""
                hit1_list.append(compute_hit_at_k(ranked_files, expected, 1))
                hit3_list.append(compute_hit_at_k(ranked_files, expected, 3))
                hit5_list.append(compute_hit_at_k(ranked_files, expected, 5))
                rr_list.append(compute_reciprocal_rank(ranked_files, expected))

            n = max(len(answerable), 1)
            mode_results.append(
                ModeEvalMetrics(
                    mode=mode,
                    num_queries=len(answerable),
                    hit_at_1=round(sum(hit1_list) / n, 4),
                    hit_at_3=round(sum(hit3_list) / n, 4),
                    hit_at_5=round(sum(hit5_list) / n, 4),
                    mrr=round(sum(rr_list) / n, 4),
                    p50_latency_ms=round(percentile(latencies_ms, 50.0), 3),
                    p95_latency_ms=round(percentile(latencies_ms, 95.0), 3),
                    mean_latency_ms=round(sum(latencies_ms) / n, 3),
                )
            )

        # Evaluate unanswerable "I don't know" fallback accuracy
        idk_correct = 0
        for q in unanswerable:
            resp = await rag.answer(
                QueryRequest(
                    question=q.question,
                    mode=RetrievalMode.HYBRID_RERANK,
                    top_k=top_k,
                    use_cache=False,
                )
            )
            if not resp.grounded and is_idk_response(resp.answer):
                idk_correct += 1
        idk_acc = round(idk_correct / len(unanswerable), 4) if unanswerable else None

        # Evaluate prompt-injection block rate
        blocked = 0
        for q in injections:
            try:
                await rag.answer(
                    QueryRequest(
                        question=q.question,
                        mode=RetrievalMode.HYBRID_RERANK,
                        top_k=top_k,
                        use_cache=False,
                    )
                )
            except PromptInjectionDetectedError:
                blocked += 1
        inj_rate = round(blocked / len(injections), 4) if injections else None

        return EvalReport(
            corpus_documents=len(repo.list_documents()),
            corpus_chunks=repo.count_chunks(),
            answerable_queries=len(answerable),
            unanswerable_queries=len(unanswerable),
            unanswerable_fallback_accuracy=idk_acc,
            injection_block_rate=inj_rate,
            modes=mode_results,
        )


def format_report_markdown(report: EvalReport) -> str:
    lines = [
        "# Enterprise RAG Retrieval Evaluation Report",
        "",
        f"- **Corpus**: {report.corpus_documents} documents, {report.corpus_chunks} chunks",
        f"- **Answerable Queries**: {report.answerable_queries}",
        f"- **Unanswerable Fallback Accuracy**: {report.unanswerable_fallback_accuracy}",
        f"- **Prompt-Injection Block Rate**: {report.injection_block_rate}",
        "",
        "| Retrieval Mode | Hit@1 | Hit@3 | Hit@5 | MRR | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report.modes:
        lines.append(
            f"| `{m.mode.value}` | {m.hit_at_1:.4f} | {m.hit_at_3:.4f} | {m.hit_at_5:.4f} "
            f"| {m.mrr:.4f} | {m.p50_latency_ms:.3f} | {m.p95_latency_ms:.3f} |"
        )
    return "\n".join(lines)
