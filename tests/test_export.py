from __future__ import annotations

import io
import zipfile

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
