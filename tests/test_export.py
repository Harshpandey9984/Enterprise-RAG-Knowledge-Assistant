from __future__ import annotations

import io
import zipfile

from app.generation.prompts import strip_export_command_clauses
from app.schemas.query import Citation
from fastapi.testclient import TestClient


def test_export_endpoints_produce_valid_pdf_docx_md_txt_json(test_client: TestClient) -> None:
    payload = {
        "question": "How fast must SEV-1 incidents escalate?",
        "answer": (
            "# Incident Response\n\n"
            "- Escalate within **15 minutes** [1].\n"
            "- Notify legal within 4 hours.\n\n"
            "```bash\npg_isready -h localhost\n```"
        ),
        "answer_source": "rag",
        "mode": "hybrid_rerank",
        "citations": [
            Citation(
                index=1,
                chunk_id="c1",
                document_id="d1",
                filename="security_policy.md",
                page_number=1,
                score=0.91,
                excerpt="SEV-1 incidents must escalate within 15 minutes.",
            ).model_dump()
        ],
    }

    # PDF
    pdf_res = test_client.post("/api/v1/export", json={**payload, "format": "pdf"})
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    # Word (.docx)
    docx_res = test_client.post("/api/v1/export", json={**payload, "format": "docx"})
    assert docx_res.status_code == 200
    assert "wordprocessingml.document" in docx_res.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(docx_res.content)) as zf:
        assert "word/document.xml" in zf.namelist()
        xml = zf.read("word/document.xml").decode("utf-8")
        assert "15 minutes" in xml

    # Markdown, TXT, JSON
    md_res = test_client.post("/api/v1/export", json={**payload, "format": "md"})
    assert md_res.status_code == 200
    assert "# Enterprise RAG Assistant Response" in md_res.text

    txt_res = test_client.post("/api/v1/export", json={**payload, "format": "txt"})
    assert txt_res.status_code == 200
    assert "ENTERPRISE RAG ASSISTANT RESPONSE" in txt_res.text

    json_res = test_client.post("/api/v1/export", json={**payload, "format": "json"})
    assert json_res.status_code == 200
    assert json_res.json()["answer_source"] == "rag"


def test_strip_export_command_clauses_removes_file_directives_safely() -> None:
    assert (
        strip_export_command_clauses(
            "give me the Generative AI engineer 3 months roadmap according to the 2026 market standard and also .convert it into the pdf file"
        )
        == "give me the Generative AI engineer 3 months roadmap according to the 2026 market standard"
    )
    assert (
        strip_export_command_clauses("Explain hybrid retrieval and export it as a Word document.")
        == "Explain hybrid retrieval"
    )
    assert (
        strip_export_command_clauses("Summarize SLA rules in a pdf file")
        == "Summarize SLA rules"
    )
    assert strip_export_command_clauses("What is a PDF?") == "What is a PDF?"
    assert strip_export_command_clauses("convert it to pdf") == "convert it to pdf"


def test_export_pdf_and_docx_handle_bullets_italics_and_tables_cleanly(
    test_client: TestClient,
) -> None:
    import pypdf

    rich_answer = (
        "Here is a detailed comparison:\n\n"
        "### 1. Cristiano Ronaldo\n"
        "* **Nationality:** Portuguese\n"
        "* **Born:** February 5, 1985\n"
        "  * **Honors:** 5x Ballon d'Or\n\n"
        "### 2. Ronaldo Nazario\n"
        '* **Overview:** Widely nicknamed *"El Fenomeno"*.\n\n'
        "| Player | World Cups | Ballon d'Or |\n"
        "| --- | --- | --- |\n"
        "| Cristiano Ronaldo | 0 | 5 |\n"
        "| Ronaldo Nazario | 2 | 2 |\n"
    )
    payload = {
        "question": "ronaldo",
        "answer": rich_answer,
        "answer_source": "general_llm",
        "mode": "hybrid_rerank",
        "citations": [],
    }

    pdf_res = test_client.post("/api/v1/export", json={**payload, "format": "pdf"})
    assert pdf_res.status_code == 200
    reader = pypdf.PdfReader(io.BytesIO(pdf_res.content))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Nationality: Portuguese" in extracted
    assert "February 5, 1985" in extracted
    assert "El Fenomeno" in extracted
    assert '*"El Fenomeno"*' not in extracted

    docx_res = test_client.post("/api/v1/export", json={**payload, "format": "docx"})
    assert docx_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(docx_res.content)) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
        assert "El Fenomeno" in xml
        assert "*&quot;El Fenomeno&quot;*" not in xml
        assert "Cristiano Ronaldo" in xml
        assert "<w:tbl>" in xml


def test_export_full_conversation_turns_to_pdf_docx_and_json(test_client: TestClient) -> None:
    import pypdf

    payload = {
        "title": "Akshay Kumar Career & Box Office",
        "format": "pdf",
        "turns": [
            {
                "question": "Tell me about Akshay Kumar",
                "answer": "## Part 1: Overview\n* **Debut:** *Saugandh* (1991).\n* Gross: ₹650 - ₹800 Cr.",
                "answer_source": "general_llm",
                "mode": "hybrid_rerank",
                "citations": [],
            },
            {
                "question": "Top movies table",
                "answer": "| Movie | Gross |\n| --- | --- |\n| 2.0 | ₹800 Cr |",
                "answer_source": "general_llm",
                "mode": "hybrid_rerank",
                "citations": [],
            },
        ],
    }

    pdf_res = test_client.post("/api/v1/export", json=payload)
    assert pdf_res.status_code == 200
    assert "akshay-kumar-career-box-office.pdf" in pdf_res.headers["content-disposition"]
    reader = pypdf.PdfReader(io.BytesIO(pdf_res.content))
    txt = "\n".join(p.extract_text() or "" for p in reader.pages)
    assert "PART 1 OF 2" in txt
    assert "PART 2 OF 2" in txt
    assert "Tell me about Akshay Kumar" in txt
    assert "Top movies table" in txt
    assert "Rs. 650" in txt
    assert "----" not in txt

    docx_res = test_client.post("/api/v1/export", json={**payload, "format": "docx"})
    assert docx_res.status_code == 200
    assert "akshay-kumar-career-box-office.docx" in docx_res.headers["content-disposition"]

    part_res = test_client.post(
        "/api/v1/export",
        json={
            "title": "LangChain and LangGraph",
            "part_number": 2,
            "question": "Real life usage",
            "answer": "LangChain and LangGraph power production support agents.",
            "answer_source": "general_llm",
            "mode": "hybrid_rerank",
            "citations": [],
            "format": "pdf",
        },
    )
    assert part_res.status_code == 200
    assert "langchain-and-langgraph-part-2.pdf" in part_res.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(docx_res.content)) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
        assert "PART 1 OF 2" in xml
        assert "PART 2 OF 2" in xml
        assert "Top movies table" in xml

    json_res = test_client.post("/api/v1/export", json={**payload, "format": "json"})
    assert json_res.status_code == 200
    assert json_res.json()["turn_count"] == 2
    assert len(json_res.json()["turns"]) == 2
