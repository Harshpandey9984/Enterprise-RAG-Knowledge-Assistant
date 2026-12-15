from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from docx import Document as DocxDocument
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF
from fpdf.enums import TableCellFillMode, XPos, YPos
from fpdf.fonts import FontFace

from app.generation.prompts import strip_export_command_clauses
from app.schemas.export import ExportFormat, ExportRequest, ExportTurn

_LATIN1_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2022": "-",
        "\u2026": "...",
        "\u2192": "->",
        "\u2190": "<-",
        "\u20b9": "Rs. ",
        "\u20ac": "EUR ",
        "\u00a3": "GBP ",
        "\u2248": "~",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u00d7": "x",
        "\u00a0": " ",
    }
)

_INLINE_TOKEN_RE = re.compile(
    r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|(?:^|(?<=\s))_[^_\n]+?_(?=$|[\s.,;:!?])|`[^`\n]+?`|\[[^\]\n]+\]\([^)\n]+\))"
)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{0,}:?\s*$")


@dataclass(slots=True)
class InlineSpan:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    link_url: str | None = None


def _parse_inline_md(text: str) -> list[InlineSpan]:
    """Parse markdown inline spans (***bold+italic***, **bold**, *italic*, _italic_, `code`, [label](url))."""
    spans: list[InlineSpan] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            spans.append(InlineSpan(text=text[pos : match.start()]))
        tok = match.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            spans.append(InlineSpan(text=tok[3:-3], bold=True, italic=True))
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            inner = re.sub(r"\*([^*]+)\*", r"\1", tok[2:-2])
            spans.append(InlineSpan(text=inner, bold=True))
        elif (tok.startswith("*") and tok.endswith("*") or tok.startswith("_") and tok.endswith("_")) and len(tok) > 2:
            spans.append(InlineSpan(text=tok[1:-1], italic=True))
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            spans.append(InlineSpan(text=tok[1:-1], code=True))
        elif tok.startswith("[") and "](" in tok and tok.endswith(")"):
            label, url = tok[1:-1].split("](", 1)
            spans.append(InlineSpan(text=label, link_url=url))
        else:
            spans.append(InlineSpan(text=tok))
        pos = match.end()
    if pos < len(text):
        spans.append(InlineSpan(text=text[pos:]))
    return spans or [InlineSpan(text="")]


def _strip_inline_md(text: str) -> str:
    cleaned = "".join(span.text for span in _parse_inline_md(text))
    # Strip leftover unmatched * or -- formatting noise
    cleaned = re.sub(r"\*{1,3}", "", cleaned)
    return cleaned


def _pdf_safe(text: str) -> str:
    """Normalize Unicode punctuation/currency and drop unsupported glyphs for built-in PDF fonts."""
    translated = text.translate(_LATIN1_MAP)
    return translated.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_markdown_text(text: str) -> str:
    """Convert inline markdown into safe fpdf2 markdown markup (**bold**, __italic__)."""
    out: list[str] = []
    for span in _parse_inline_md(text):
        safe = _pdf_safe(span.text).replace("--", "- -").replace("__", " ").replace("**", "")
        if not (span.bold or span.italic or span.code or span.link_url):
            safe = safe.replace("*", "")
        if not safe:
            continue
        if span.bold and span.italic:
            out.append(f"**__{safe}__**")
        elif span.bold:
            out.append(f"**{safe}**")
        elif span.italic:
            out.append(f"__{safe}__")
        else:
            out.append(safe)
    return "".join(out)


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _export_markdown(req: ExportRequest, turns: list[ExportTurn]) -> bytes:
    is_multi = len(turns) > 1
    heading = req.title.strip() if (is_multi and req.title) else "Enterprise RAG Assistant Response"
    lines = [
        f"# {heading}",
        "",
        f"- **Generated (UTC)**: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Turns**: {len(turns)}",
        f"- **Mode**: `{turns[-1].mode}`",
        f"- **Source**: `{turns[-1].answer_source}`",
    ]
    for idx, turn in enumerate(turns, start=1):
        if is_multi:
            lines.extend(["", "---", "", f"## Turn {idx} of {len(turns)}"])
        lines.extend(
            [
                "",
                "### Question" if is_multi else "## Question",
                turn.question.strip(),
                "",
                "### Answer" if is_multi else "## Answer",
                turn.answer.strip(),
            ]
        )
        if turn.citations:
            lines.extend(["", "### Citations" if is_multi else "## Citations"])
            for c in turn.citations:
                lines.append(
                    f"- **[{c.index}] {c.filename}** (page {c.page_number}, score {c.score}): {c.excerpt}"
                )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _export_txt(req: ExportRequest, turns: list[ExportTurn]) -> bytes:
    is_multi = len(turns) > 1
    header = req.title.strip().upper() if (is_multi and req.title) else "ENTERPRISE RAG ASSISTANT RESPONSE"
    lines = [
        header,
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')} | Turns: {len(turns)}",
        f"Mode: {turns[-1].mode} | Source: {turns[-1].answer_source}",
    ]
    for idx, turn in enumerate(turns, start=1):
        lines.append("")
        if is_multi:
            lines.append(f"================ TURN {idx} OF {len(turns)} ================")
        lines.extend(
            [
                "QUESTION:",
                turn.question.strip(),
                "",
                "ANSWER:",
                _strip_inline_md(turn.answer.strip()),
            ]
        )
        if turn.citations:
            lines.extend(["", "CITATIONS:"])
            for c in turn.citations:
                lines.append(
                    f"[{c.index}] {c.filename} (page {c.page_number}, score {c.score}): {c.excerpt}"
                )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _export_json(req: ExportRequest, turns: list[ExportTurn]) -> bytes:
    is_multi = len(turns) > 1
    payload: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": req.title,
        "turn_count": len(turns),
        "mode": turns[-1].mode,
        "answer_source": turns[-1].answer_source,
        "turns": [
            {
                "turn": idx,
                "question": t.question,
                "answer": t.answer,
                "answer_source": t.answer_source,
                "mode": t.mode,
                "citations": [c.model_dump(mode="json") for c in t.citations],
            }
            for idx, t in enumerate(turns, start=1)
        ],
    }
    if not is_multi:
        payload["question"] = turns[0].question
        payload["answer"] = turns[0].answer
        payload["citations"] = [c.model_dump(mode="json") for c in turns[0].citations]
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_paragraph_shading_and_border(p, fill_hex: str, border_hex: str) -> None:
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    p_pr.append(shd)

    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), border_hex)
    p_bdr.append(left)
    p_pr.append(p_bdr)


def _docx_write_spans(
    paragraph,
    text: str,
    *,
    base_size_pt: float = 10.5,
    color: RGBColor | None = None,
) -> None:
    ink = color or RGBColor(0x1F, 0x23, 0x28)
    for span in _parse_inline_md(text):
        if not span.text:
            continue
        run = paragraph.add_run(span.text)
        run.bold = span.bold
        run.italic = span.italic
        run.font.size = Pt(base_size_pt)
        if span.code:
            run.font.name = "Courier New"
            run.font.size = Pt(max(base_size_pt - 1.0, 8.5))
            run.font.color.rgb = RGBColor(0xA6, 0x3A, 0x05)
        elif span.link_url:
            run.underline = True
            run.font.color.rgb = RGBColor(0xC8, 0x4B, 0x06)
        else:
            run.font.name = "Calibri"
            run.font.color.rgb = ink


def _add_formatted_paragraph(
    doc: DocxDocument,
    text: str,
    *,
    style: str | None = None,
    space_after: float = 5,
    left_indent_in: float = 0.0,
) -> None:
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.22
    if left_indent_in > 0:
        p.paragraph_format.left_indent = Inches(left_indent_in)
    _docx_write_spans(p, text)


def _add_docx_heading(doc: DocxDocument, text: str, *, level: int) -> None:
    h = doc.add_heading(level=level)
    h.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
    h.paragraph_format.space_after = Pt(4)
    clean = _strip_inline_md(text)
    run = h.add_run(clean)
    run.bold = True
    run.italic = False
    run.font.name = "Calibri"
    if level == 1:
        run.font.size = Pt(15)
        run.font.color.rgb = RGBColor(0xF5, 0x63, 0x10)
    elif level == 2:
        run.font.size = Pt(13)
        run.font.color.rgb = RGBColor(0x18, 0x18, 0x1B)
    else:
        run.font.size = Pt(11.5)
        run.font.color.rgb = RGBColor(0x3F, 0x3F, 0x46)


def _append_docx_turn(doc: DocxDocument, turn: ExportTurn, *, turn_idx: int, total_turns: int) -> None:
    if total_turns > 1:
        badge = doc.add_paragraph()
        badge.paragraph_format.space_before = Pt(10 if turn_idx > 1 else 2)
        badge.paragraph_format.space_after = Pt(4)
        _set_paragraph_shading_and_border(badge, "F3F4F6", "F56310")
        b_run = badge.add_run(f"PART {turn_idx} OF {total_turns}  ({turn.answer_source} · {turn.mode})")
        b_run.bold = True
        b_run.font.name = "Calibri"
        b_run.font.size = Pt(9.5)
        b_run.font.color.rgb = RGBColor(0xC8, 0x4B, 0x06)

    _add_docx_heading(doc, "Question", level=1)
    q_para = doc.add_paragraph()
    q_para.paragraph_format.space_before = Pt(4)
    q_para.paragraph_format.space_after = Pt(10)
    _set_paragraph_shading_and_border(q_para, "FFF7F2", "F56310")
    q_run = q_para.add_run(turn.question.strip())
    q_run.font.name = "Calibri"
    q_run.font.size = Pt(10.5)
    q_run.font.color.rgb = RGBColor(0x18, 0x18, 0x1B)

    _add_docx_heading(doc, "Answer", level=1)
    lines = turn.answer.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []

    def _flush_docx_code() -> None:
        if not code_lines:
            return
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(8)
        _set_paragraph_shading_and_border(p, "F4F4F6", "585858")
        r = p.add_run("\n".join(code_lines))
        r.font.name = "Courier New"
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x18, 0x18, 0x1B)
        code_lines.clear()

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if in_code:
                _flush_docx_code()
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(raw_line)
            i += 1
            continue

        if not stripped or re.fullmatch(r"[-_*]{3,}", stripped):
            i += 1
            continue

        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_table_row(stripped)
            i += 2
            rows_data: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows_data.append(_split_table_row(lines[i]))
                i += 1
            col_count = max(len(headers), max((len(r) for r in rows_data), default=0), 1)
            table = doc.add_table(rows=1 + len(rows_data), cols=col_count)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for col_idx in range(col_count):
                cell = table.rows[0].cells[col_idx]
                _set_cell_shading(cell, "F56310")
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                val = headers[col_idx] if col_idx < len(headers) else ""
                run = p.add_run(_strip_inline_md(val))
                run.bold = True
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for row_idx, r_data in enumerate(rows_data, start=1):
                for col_idx in range(col_count):
                    cell = table.rows[row_idx].cells[col_idx]
                    if row_idx % 2 == 0:
                        _set_cell_shading(cell, "F7F8FA")
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(2)
                    val = r_data[col_idx] if col_idx < len(r_data) else ""
                    _docx_write_spans(p, val, base_size_pt=9.5)
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_after = Pt(4)
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading_match:
            level = min(len(heading_match.group(1)) + 1, 4)
            _add_docx_heading(doc, heading_match.group(2), level=level)
            i += 1
            continue

        quote_match = re.match(r"^>\s*(.+)$", stripped)
        if quote_match:
            qp = doc.add_paragraph()
            qp.paragraph_format.space_after = Pt(6)
            _set_paragraph_shading_and_border(qp, "F8F8FA", "F56310")
            _docx_write_spans(qp, quote_match.group(1))
            i += 1
            continue

        bullet_match = re.match(r"^(\s*)([-*+])\s+(.+)$", raw_line)
        if bullet_match:
            indent_spaces = len(bullet_match.group(1).replace("\t", "    "))
            style = "List Bullet 2" if indent_spaces >= 2 else "List Bullet"
            _add_formatted_paragraph(doc, bullet_match.group(3).strip(), style=style, space_after=3)
            i += 1
            continue

        num_match = re.match(r"^(\s*)\d+[.)]\s+(.+)$", raw_line)
        if num_match:
            _add_formatted_paragraph(doc, num_match.group(2).strip(), style="List Number", space_after=3)
            i += 1
            continue

        _add_formatted_paragraph(doc, stripped, space_after=6)
        i += 1

    if in_code:
        _flush_docx_code()

    if turn.citations:
        _add_docx_heading(doc, "Citations", level=2)
        for c in turn.citations:
            _add_formatted_paragraph(
                doc,
                f"**[{c.index}] {c.filename}** (page {c.page_number}, score {c.score}): {c.excerpt}",
                style="List Bullet",
                space_after=4,
            )


def _export_docx(req: ExportRequest, turns: list[ExportTurn]) -> bytes:
    doc = DocxDocument()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)

    is_multi = len(turns) > 1
    title = doc.add_heading(level=0)
    title_text = (
        f"Enterprise RAG Knowledge Assistant - {req.title.strip()}"
        if (is_multi and req.title)
        else "Enterprise RAG Knowledge Assistant"
    )
    title_run = title.add_run(title_text)
    title_run.bold = True
    title_run.font.name = "Calibri"
    title_run.font.size = Pt(19 if is_multi else 20)
    title_run.font.color.rgb = RGBColor(0xF5, 0x63, 0x10)

    meta = doc.add_paragraph(
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
        f"Turns: {len(turns)}  |  Mode: {turns[-1].mode}  |  Source: {turns[-1].answer_source}"
    )
    meta.paragraph_format.space_after = Pt(10)
    if meta.runs:
        meta.runs[0].font.size = Pt(9)
        meta.runs[0].font.color.rgb = RGBColor(0x58, 0x58, 0x62)

    for idx, turn in enumerate(turns, start=1):
        _append_docx_turn(doc, turn, turn_idx=idx, total_turns=len(turns))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class _EnterprisePDF(FPDF):
    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 130)
        self.cell(
            0,
            6,
            f"Enterprise RAG Knowledge Assistant  |  Page {self.page_no()} of {{nb}}",
            align="C",
        )


def _safe_multi_cell(
    pdf: FPDF,
    width: float,
    line_h: float,
    text: str,
    *,
    markdown: bool = False,
    fill: bool = False,
    x_offset: float = 0.0,
) -> None:
    """Render wrapped PDF text safely while resetting X back to LMARGIN."""
    target_x = pdf.l_margin + x_offset
    effective_w = max(width - x_offset, 30.0)
    pdf.set_x(target_x)
    rendered = _pdf_markdown_text(text) if markdown else _pdf_safe(text)
    try:
        pdf.multi_cell(
            effective_w,
            line_h,
            rendered,
            markdown=markdown,
            fill=fill,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    except Exception:
        pdf.set_x(target_x)
        pdf.multi_cell(
            effective_w,
            line_h,
            _pdf_safe(_strip_inline_md(text)),
            markdown=False,
            fill=fill,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.set_x(pdf.l_margin)


def _append_pdf_turn(
    pdf: FPDF,
    usable_w: float,
    turn: ExportTurn,
    *,
    turn_idx: int,
    total_turns: int,
) -> None:
    if total_turns > 1:
        if turn_idx > 1:
            pdf.ln(3)
            if pdf.get_y() > pdf.h - pdf.b_margin - 26:
                pdf.add_page()
        pdf.set_fill_color(243, 244, 246)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(200, 75, 6)
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            usable_w,
            7,
            _pdf_safe(f"  PART {turn_idx} OF {total_turns}   |   Source: {turn.answer_source}   |   Mode: {turn.mode}"),
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(2.5)

    # Question Section
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(245, 99, 16)
    pdf.cell(usable_w, 6, "Question", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_fill_color(255, 247, 242)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(24, 24, 28)
    q_y_start = pdf.get_y()
    _safe_multi_cell(pdf, usable_w - 3, 5.6, turn.question.strip(), markdown=False, fill=True, x_offset=3)
    q_y_end = pdf.get_y()
    pdf.set_fill_color(245, 99, 16)
    pdf.rect(pdf.l_margin, q_y_start, 1.4, max(q_y_end - q_y_start, 5.6), style="F")
    pdf.ln(4)

    # Answer Section
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(245, 99, 16)
    pdf.cell(usable_w, 6, "Answer", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1.5)

    lines = turn.answer.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []

    def _flush_pdf_code() -> None:
        if not code_lines:
            return
        pdf.set_fill_color(244, 244, 246)
        pdf.set_font("Courier", "", 8.6)
        pdf.set_text_color(24, 24, 28)
        _safe_multi_cell(pdf, usable_w, 4.8, "\n".join(code_lines), markdown=False, fill=True, x_offset=2)
        pdf.ln(2.5)
        code_lines.clear()

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if in_code:
                _flush_pdf_code()
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(raw_line)
            i += 1
            continue

        if not stripped:
            pdf.ln(2)
            i += 1
            continue

        if re.fullmatch(r"[-_*]{3,}", stripped):
            pdf.ln(1.5)
            y = pdf.get_y()
            pdf.set_draw_color(224, 224, 230)
            pdf.line(pdf.l_margin, y, pdf.l_margin + usable_w, y)
            pdf.ln(3)
            i += 1
            continue

        # Markdown table block with readable white/light-gray body rows and orange header
        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_table_row(stripped)
            i += 2
            rows_data: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows_data.append(_split_table_row(lines[i]))
                i += 1
            col_count = max(len(headers), max((len(r) for r in rows_data), default=0), 1)
            col_w = usable_w / col_count
            pdf.ln(1.5)
            pdf.set_fill_color(255, 255, 255)
            pdf.set_draw_color(210, 214, 220)
            pdf.set_font("Helvetica", "", 8.6)
            pdf.set_text_color(24, 24, 28)
            heading_style = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=(245, 99, 16))
            with pdf.table(
                col_widths=[col_w] * col_count,
                line_height=4.9,
                padding=2.0,
                text_align="LEFT",
                headings_style=heading_style,
                cell_fill_color=(247, 248, 250),
                cell_fill_mode=TableCellFillMode.EVEN_ROWS,
            ) as table:
                hdr_row = table.row()
                for col_idx in range(col_count):
                    val = headers[col_idx] if col_idx < len(headers) else ""
                    hdr_row.cell(_pdf_safe(_strip_inline_md(val)))
                for r_data in rows_data:
                    row = table.row()
                    for col_idx in range(col_count):
                        val = r_data[col_idx] if col_idx < len(r_data) else ""
                        row.cell(_pdf_safe(_strip_inline_md(val)))
            pdf.set_x(pdf.l_margin)
            pdf.ln(3)
            continue

        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            lvl = len(h_match.group(1))
            pdf.ln(2.5)
            pdf.set_font("Helvetica", "B", 12.5 if lvl <= 2 else 11)
            if lvl <= 2:
                pdf.set_text_color(200, 75, 6)
            else:
                pdf.set_text_color(24, 24, 28)
            _safe_multi_cell(pdf, usable_w, 6.0, _strip_inline_md(h_match.group(2)), markdown=False)
            pdf.ln(1)
            i += 1
            continue

        quote_match = re.match(r"^>\s*(.+)$", stripped)
        if quote_match:
            pdf.set_fill_color(248, 248, 250)
            pdf.set_font("Helvetica", "I", 9.8)
            pdf.set_text_color(55, 55, 65)
            _safe_multi_cell(pdf, usable_w, 5.4, quote_match.group(1), markdown=False, fill=True, x_offset=4)
            pdf.ln(1.5)
            i += 1
            continue

        b_match = re.match(r"^(\s*)([-*+])\s+(.+)$", raw_line)
        if b_match:
            indent_spaces = len(b_match.group(1).replace("\t", "    "))
            indent_mm = 4.0 + min(indent_spaces // 2, 3) * 5.0
            if pdf.get_y() > pdf.h - pdf.b_margin - 7:
                pdf.add_page()
            pdf.set_fill_color(245, 99, 16)
            pdf.circle(pdf.l_margin + indent_mm - 2.2, pdf.get_y() + 2.5, 0.7, style="F")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(28, 28, 34)
            _safe_multi_cell(
                pdf,
                usable_w,
                5.4,
                b_match.group(3).strip(),
                markdown=True,
                x_offset=indent_mm + 1.5,
            )
            pdf.ln(0.6)
            i += 1
            continue

        n_match = re.match(r"^(\s*)(\d+[.)])\s+(.+)$", raw_line)
        if n_match:
            indent_spaces = len(n_match.group(1).replace("\t", "    "))
            indent_mm = min(indent_spaces // 2, 3) * 5.0
            if pdf.get_y() > pdf.h - pdf.b_margin - 7:
                pdf.add_page()
            pdf.set_xy(pdf.l_margin + indent_mm, pdf.get_y())
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(24, 24, 28)
            y_cur = pdf.get_y()
            pdf.cell(7, 5.4, _pdf_safe(n_match.group(2)))
            pdf.set_y(y_cur)
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(28, 28, 34)
            _safe_multi_cell(
                pdf,
                usable_w,
                5.4,
                n_match.group(3).strip(),
                markdown=True,
                x_offset=indent_mm + 7.0,
            )
            pdf.ln(0.8)
            i += 1
            continue

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(28, 28, 34)
        _safe_multi_cell(pdf, usable_w, 5.5, stripped, markdown=True)
        pdf.ln(1.0)
        i += 1

    if in_code:
        _flush_pdf_code()

    if turn.citations:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(245, 99, 16)
        pdf.cell(usable_w, 6, "Citations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(45, 45, 52)
        for c in turn.citations:
            _safe_multi_cell(
                pdf,
                usable_w,
                4.8,
                f"**[{c.index}] {c.filename}** (page {c.page_number}, score {c.score}): {c.excerpt}",
                markdown=True,
            )
            pdf.ln(1)


def _export_pdf(req: ExportRequest, turns: list[ExportTurn]) -> bytes:
    pdf = _EnterprisePDF()
    pdf.alias_nb_pages()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    is_multi = len(turns) > 1
    banner_title = (
        f"Enterprise RAG Knowledge Assistant ({len(turns)} Parts)"
        if is_multi
        else "Enterprise RAG Knowledge Assistant"
    )

    # Header Banner
    pdf.set_fill_color(245, 99, 16)
    pdf.rect(pdf.l_margin, pdf.t_margin, usable_w, 12, style="F")
    pdf.set_xy(pdf.l_margin + 4, pdf.t_margin + 2.5)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(
        usable_w - 8,
        7,
        _pdf_safe(banner_title),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(90, 90, 98)
    subtitle_topic = f"Topic: {req.title.strip()}  |  " if (is_multi and req.title) else ""
    pdf.cell(
        usable_w,
        5,
        _pdf_safe(
            f"{subtitle_topic}Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  |  "
            f"Mode: {turns[-1].mode}  |  Source: {turns[-1].answer_source}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    for idx, turn in enumerate(turns, start=1):
        _append_pdf_turn(pdf, usable_w, turn, turn_idx=idx, total_turns=len(turns))

    return bytes(pdf.output())


_FORMAT_META: dict[ExportFormat, tuple[str, str]] = {
    ExportFormat.PDF: ("application/pdf", "pdf"),
    ExportFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "docx",
    ),
    ExportFormat.MARKDOWN: ("text/markdown; charset=utf-8", "md"),
    ExportFormat.TXT: ("text/plain; charset=utf-8", "txt"),
    ExportFormat.JSON: ("application/json; charset=utf-8", "json"),
}


def build_export_filename(
    *,
    title: str | None,
    question: str,
    ext: str,
    part_number: int | None = None,
    is_multi: bool = False,
) -> str:
    """Create a clean device-friendly filename derived from the conversation topic."""
    raw = (title or "").strip() or strip_export_command_clauses(question).strip()
    raw = strip_export_command_clauses(raw).strip()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", raw).strip("-").lower()
    if len(slug) > 56:
        slug = slug[:56].rstrip("-")
    if not slug:
        slug = "rag-conversation" if is_multi else "rag-response"
    if part_number is not None and part_number >= 1 and not is_multi:
        slug = f"{slug}-part-{part_number}"
    return f"{slug}.{ext}"


def export_response(req: ExportRequest) -> tuple[bytes, str, str]:
    """Render a single turn or full multi-turn conversation into PDF, Word (.docx), MD, TXT, or JSON."""
    turns = req.resolved_turns()
    media_type, ext = _FORMAT_META[req.format]
    is_multi = len(turns) > 1
    filename = build_export_filename(
        title=req.title,
        question=turns[0].question,
        ext=ext,
        part_number=req.part_number,
        is_multi=is_multi,
    )
    if req.format == ExportFormat.PDF:
        data = _export_pdf(req, turns)
    elif req.format == ExportFormat.DOCX:
        data = _export_docx(req, turns)
    elif req.format == ExportFormat.MARKDOWN:
        data = _export_markdown(req, turns)
    elif req.format == ExportFormat.TXT:
        data = _export_txt(req, turns)
    else:
        data = _export_json(req, turns)
    return data, media_type, filename
