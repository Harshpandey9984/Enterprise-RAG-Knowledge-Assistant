from __future__ import annotations

import io
import json
import re
from datetime import UTC, datetime

from docx import Document as DocxDocument
from docx.shared import Pt, RGBColor
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from app.schemas.export import ExportFormat, ExportRequest

_LATIN1_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "*",
        "\u2026": "...",
        "\u2192": "->",
        "\u2190": "<-",
        "\u00a0": " ",
    }
)


def _pdf_safe(text: str) -> str:
    """Normalize Unicode punctuation and drop unsupported glyphs for built-in PDF fonts."""
    translated = text.translate(_LATIN1_MAP)
    return translated.encode("latin-1", errors="replace").decode("latin-1")


def _strip_inline_md(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def _export_markdown(req: ExportRequest) -> bytes:
    lines = [
        "# Enterprise RAG Assistant Response",
        "",
        f"- **Generated (UTC)**: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Mode**: `{req.mode}`",
        f"- **Source**: `{req.answer_source}`",
        "",
        "## Question",
        req.question.strip(),
        "",
        "## Answer",
        req.answer.strip(),
    ]
    if req.citations:
        lines.extend(["", "## Citations"])
        for c in req.citations:
            lines.append(
                f"- **[{c.index}] {c.filename}** (page {c.page_number}, score {c.score}): {c.excerpt}"
            )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _export_txt(req: ExportRequest) -> bytes:
    lines = [
        "ENTERPRISE RAG ASSISTANT RESPONSE",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Mode: {req.mode} | Source: {req.answer_source}",
        "",
        "QUESTION:",
        req.question.strip(),
        "",
        "ANSWER:",
        _strip_inline_md(req.answer.strip()),
    ]
    if req.citations:
        lines.extend(["", "CITATIONS:"])
        for c in req.citations:
            lines.append(
                f"[{c.index}] {c.filename} (page {c.page_number}, score {c.score}): {c.excerpt}"
            )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _export_json(req: ExportRequest) -> bytes:
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": req.mode,
        "answer_source": req.answer_source,
        "question": req.question,
        "answer": req.answer,
        "citations": [c.model_dump(mode="json") for c in req.citations],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _export_docx(req: ExportRequest) -> bytes:
    doc = DocxDocument()
    title = doc.add_heading("Enterprise RAG Knowledge Assistant", level=0)
    if title.runs:
        title.runs[0].font.color.rgb = RGBColor(0xF5, 0x63, 0x10)

    meta = doc.add_paragraph(
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
        f"Mode: {req.mode}  |  Source: {req.answer_source}"
    )
    if meta.runs:
        meta.runs[0].font.size = Pt(9)
        meta.runs[0].font.color.rgb = RGBColor(0x58, 0x58, 0x58)

    doc.add_heading("Question", level=1)
    doc.add_paragraph(req.question.strip())

    doc.add_heading("Answer", level=1)
    in_code = False
    code_lines: list[str] = []

    for raw_line in req.answer.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if in_code:
                p = doc.add_paragraph("\n".join(code_lines))
                if p.runs:
                    p.runs[0].font.name = "Courier New"
                    p.runs[0].font.size = Pt(9.5)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(raw_line)
            continue
        if not stripped or re.fullmatch(r"-{3,}", stripped):
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading_match:
            level = min(len(heading_match.group(1)) + 1, 4)
            doc.add_heading(_strip_inline_md(heading_match.group(2)), level=level)
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet_match:
            _add_formatted_paragraph(doc, bullet_match.group(1), style="List Bullet")
            continue

        num_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if num_match:
            _add_formatted_paragraph(doc, num_match.group(1), style="List Number")
            continue

        _add_formatted_paragraph(doc, stripped)

    if in_code and code_lines:
        p = doc.add_paragraph("\n".join(code_lines))
        if p.runs:
            p.runs[0].font.name = "Courier New"
            p.runs[0].font.size = Pt(9.5)

    if req.citations:
        doc.add_heading("Citations", level=1)
        for c in req.citations:
            doc.add_paragraph(
                f"[{c.index}] {c.filename} (page {c.page_number}, score {c.score}): {c.excerpt}",
                style="List Bullet",
            )

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _add_formatted_paragraph(doc: DocxDocument, text: str, style: str | None = None) -> None:
    p = doc.add_paragraph(style=style)
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name = "Courier New"
        else:
            p.add_run(part)


def _export_pdf(req: ExportRequest) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    # Header Banner
    pdf.set_fill_color(245, 99, 16)
    pdf.rect(pdf.l_margin, pdf.t_margin, usable_w, 10, style="F")
    pdf.set_xy(pdf.l_margin + 3, pdf.t_margin + 2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(usable_w - 6, 6, "Enterprise RAG Knowledge Assistant")
    pdf.ln(12)

    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(90, 90, 96)
    pdf.cell(
        usable_w,
        5,
        _pdf_safe(
            f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
            f"Mode: {req.mode}  |  Source: {req.answer_source}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    # Question
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(245, 99, 16)
    pdf.cell(usable_w, 6, "Question", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(20, 20, 24)
    pdf.multi_cell(usable_w, 5.5, _pdf_safe(req.question.strip()))
    pdf.ln(4)

    # Answer
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(245, 99, 16)
    pdf.cell(usable_w, 6, "Answer", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    in_code = False
    code_lines: list[str] = []

    def _flush_code() -> None:
        if not code_lines:
            return
        pdf.set_fill_color(244, 244, 246)
        pdf.set_font("Courier", "", 8.8)
        pdf.set_text_color(20, 20, 24)
        pdf.multi_cell(usable_w, 4.8, _pdf_safe("\n".join(code_lines)), fill=True)
        pdf.ln(3)
        code_lines.clear()

    for raw_line in req.answer.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if in_code:
                _flush_code()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(raw_line)
            continue
        if not stripped:
            pdf.ln(2)
            continue
        if re.fullmatch(r"-{3,}", stripped):
            y = pdf.get_y() + 2
            pdf.set_draw_color(220, 220, 225)
            pdf.line(pdf.l_margin, y, pdf.l_margin + usable_w, y)
            pdf.ln(4)
            continue

        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            lvl = len(h_match.group(1))
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12 if lvl <= 2 else 10.5)
            pdf.set_text_color(20, 20, 24)
            pdf.multi_cell(usable_w, 6, _pdf_safe(_strip_inline_md(h_match.group(2))))
            pdf.ln(1)
            continue

        b_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if b_match:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(25, 25, 30)
            pdf.multi_cell(usable_w, 5.4, _pdf_safe(f"* {_strip_inline_md(b_match.group(1))}"))
            continue

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(25, 25, 30)
        pdf.multi_cell(usable_w, 5.4, _pdf_safe(_strip_inline_md(stripped)))

    if in_code:
        _flush_code()

    if req.citations:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(245, 99, 16)
        pdf.cell(usable_w, 6, "Citations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(45, 45, 52)
        for c in req.citations:
            pdf.multi_cell(
                usable_w,
                4.8,
                _pdf_safe(
                    f"[{c.index}] {c.filename} (page {c.page_number}, score {c.score}): {c.excerpt}"
                ),
            )
            pdf.ln(1)

    return bytes(pdf.output())


_FORMAT_META: dict[ExportFormat, tuple[str, str]] = {
    ExportFormat.PDF: ("application/pdf", "rag-response.pdf"),
    ExportFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "rag-response.docx",
    ),
    ExportFormat.MARKDOWN: ("text/markdown; charset=utf-8", "rag-response.md"),
    ExportFormat.TXT: ("text/plain; charset=utf-8", "rag-response.txt"),
    ExportFormat.JSON: ("application/json; charset=utf-8", "rag-response.json"),
}


def export_response(req: ExportRequest) -> tuple[bytes, str, str]:
    """Render an assistant response into PDF, Word (.docx), Markdown, TXT, or JSON bytes."""
    media_type, filename = _FORMAT_META[req.format]
    if req.format == ExportFormat.PDF:
        data = _export_pdf(req)
    elif req.format == ExportFormat.DOCX:
        data = _export_docx(req)
    elif req.format == ExportFormat.MARKDOWN:
        data = _export_markdown(req)
    elif req.format == ExportFormat.TXT:
        data = _export_txt(req)
    else:
        data = _export_json(req)
    return data, media_type, filename
