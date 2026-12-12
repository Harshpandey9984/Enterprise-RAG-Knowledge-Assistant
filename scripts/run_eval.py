from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.core.config import Settings
from app.eval.runner import EvaluationRunner, format_report_markdown
from app.retrieval.embeddings import build_embedder
from app.retrieval.reranker import build_reranker


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-mode Enterprise RAG evaluation harness.")
    parser.add_argument(
        "--backend",
        choices=["offline", "models"],
        default="offline",
        help="Use 'offline' for deterministic hash+lexical CI evaluation or 'models' for HuggingFace Sentence-Transformers + Cross-Encoder.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the JSON evaluation report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to save the Markdown evaluation report.",
    )
    args = parser.parse_args()

    if args.backend == "models":
        settings = Settings(
            app_env="test",
            embedding_backend="sentence_transformers",
            reranker_backend="cross_encoder",
            chunk_size_chars=450,
            chunk_overlap_chars=80,
        )
    else:
        settings = Settings(
            app_env="test",
            embedding_backend="hash",
            reranker_backend="lexical",
            chunk_size_chars=450,
            chunk_overlap_chars=80,
        )

    embedder = build_embedder(
        backend=settings.embedding_backend,
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    reranker = build_reranker(
        backend=settings.reranker_backend,
        model_name=settings.reranker_model,
    )
    runner = EvaluationRunner(embedder=embedder, reranker=reranker, settings=settings)
    report = await runner.run()
    md = format_report_markdown(report)
    print(md)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(_main())
