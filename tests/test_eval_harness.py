from __future__ import annotations

import pytest
from app.eval.metrics import compute_hit_at_k, compute_reciprocal_rank, percentile
from app.eval.runner import EvaluationRunner, format_report_markdown


def test_eval_metrics_math() -> None:
    ranked = ["a.md", "b.md", "c.md"]
    assert compute_hit_at_k(ranked, "b.md", 1) == 0.0
    assert compute_hit_at_k(ranked, "b.md", 3) == 1.0
    assert compute_reciprocal_rank(ranked, "b.md") == 0.5
    assert compute_reciprocal_rank(ranked, "missing.md") == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert round(percentile([10.0, 20.0, 30.0, 40.0], 95.0), 2) == 38.5


@pytest.mark.asyncio
async def test_evaluation_runner_reports_all_4_retrieval_modes() -> None:
    runner = EvaluationRunner()
    report = await runner.run()

    assert report.corpus_documents == 6
    assert report.corpus_chunks > report.corpus_documents
    assert report.answerable_queries == 16
    assert len(report.modes) == 4
    assert [m.mode.value for m in report.modes] == [
        "vector",
        "fts",
        "hybrid_rrf",
        "hybrid_rerank",
    ]
    for mode_metrics in report.modes:
        assert 0.0 <= mode_metrics.hit_at_1 <= mode_metrics.hit_at_3 <= mode_metrics.hit_at_5 <= 1.0
        assert 0.0 <= mode_metrics.mrr <= 1.0
        assert mode_metrics.p50_latency_ms <= mode_metrics.p95_latency_ms

    assert report.unanswerable_fallback_accuracy == 1.0
    assert report.injection_block_rate == 1.0
    md = format_report_markdown(report)
    assert "hybrid_rerank" in md
