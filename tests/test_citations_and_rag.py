from __future__ import annotations

from app.generation.citations import verify_citations
from app.generation.llm import ScriptedLLM
from app.generation.prompts import IDK_FALLBACK_ANSWER
from app.schemas.query import RetrievedChunk
from tests.conftest import make_test_client, make_test_settings


def test_verify_citations_strips_out_of_range_indices_and_detects_idk() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="doc.md",
            page_number=1,
            chunk_index=0,
            content="Tier-1 services maintain 99.95% uptime.",
            final_score=0.91,
        )
    ]
    verified = verify_citations("Uptime is 99.95% [1] and verified [99].", chunks)
    assert verified.grounded is True
    assert verified.used_indices == [1]
    assert "[99]" not in verified.answer
    assert len(verified.citations) == 1

    idk = verify_citations(IDK_FALLBACK_ANSWER, chunks)
    assert idk.grounded is False
    assert idk.citations == []


def test_rag_returns_idk_fallback_when_no_relevant_context_found() -> None:
    client, _repo, _cache = make_test_client(
        llm=ScriptedLLM("This should not be called when relevance is below threshold."),
        settings=make_test_settings(min_relevance_score=0.5),
    )
    client.post(
        "/api/v1/documents",
        files={"file": ("hr.txt", b"Employees receive a $1,200 workstation stipend.", "text/plain")},
    )

    resp = client.post(
        "/api/v1/query",
        json={"question": "What quantum propulsion fuel does the rocket use?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is False
    assert data["citations"] == []
    assert data["answer"].startswith("I don't know")


def test_rag_returns_numbered_citations_with_scripted_llm() -> None:
    client, _repo, _cache = make_test_client(
        llm=ScriptedLLM("SEV-1 incidents must escalate to the SOC within 15 minutes [1].")
    )
    client.post(
        "/api/v1/documents",
        files={
            "file": (
                "sec.md",
                b"Severity 1 (SEV-1) incidents must be escalated to the SOC within 15 minutes.",
                "text/markdown",
            )
        },
    )
    resp = client.post(
        "/api/v1/query",
        json={"question": "How quickly must SEV-1 incidents escalate to the SOC?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert data["answer_source"] == "rag"
    assert data["used_citation_indices"] == [1]
    assert data["citations"][0]["filename"] == "sec.md"
    assert "[1]" in data["answer"]


def test_rag_general_fallback_answers_without_uploaded_docs() -> None:
    client, _repo, _cache = make_test_client(
        llm=ScriptedLLM("Reciprocal Rank Fusion merges ranked lists using 1 / (k + rank).")
    )
    resp = client.post(
        "/api/v1/query",
        json={
            "question": "Explain Reciprocal Rank Fusion without any uploaded files.",
            "general_fallback": True,
            "history": [
                {"role": "user", "content": "Contact me at alice@example.com"},
                {"role": "assistant", "content": "x" * 6000},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is False
    assert data["answer_source"] == "general_llm"
    assert data["citations"] == []
    assert "Reciprocal Rank Fusion" in data["answer"]


def test_followup_in_general_chat_is_not_hijacked_by_incidental_doc_overlap() -> None:
    client, _repo, _cache = make_test_client(
        llm=ScriptedLLM("LangChain and LangGraph power multi-agent support and RAG workflows.")
    )
    client.post(
        "/api/v1/documents",
        files={
            "file": (
                "syllabus.txt",
                b"Unit V Recent advances in Pattern Recognition, SVMs, Neuro-fuzzy techniques, and real-life examples.",
                "text/plain",
            )
        },
    )
    resp = client.post(
        "/api/v1/query",
        json={
            "question": "Real life usage",
            "mode": "hybrid_rerank",
            "general_fallback": True,
            "history": [
                {"role": "user", "content": "Explain LangChain and LangGraph"},
                {
                    "role": "assistant",
                    "content": "LangChain builds LLM chains while LangGraph orchestrates stateful agent graphs.",
                },
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer_source"] == "general_llm"
    assert data["grounded"] is False
    assert data["citations"] == []
    assert "LangChain" in data["answer"]
