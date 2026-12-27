from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import markdown as md_lib
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from . import config
from .data_utils import safe_stem

_IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_ANALYSIS_FENCE_RE = re.compile(r"```(?:analysis|py-analysis)[ \t]*\r?\n.*?(?:```|\Z)", re.S | re.I)
_INLINE_RE = re.compile(r"(\*\*.+?\*\*|__.+?__|`[^`\n]+`|\*[^*\n]+\*|\[[^\]]+\]\([^)]+\))")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.*)$")
_NUMBER_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")

INK = RGBColor(0x1F, 0x29, 0x37)
HEADING_COLOR = RGBColor(0x1E, 0x3A, 0x8A)
MUTED = RGBColor(0x6B, 0x72, 0x80)


def prepare_markdown(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _ANALYSIS_FENCE_RE.sub("", text)
    text = _IMAGE_MD_RE.sub(r"*[\1]*", text)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if line.lstrip().startswith("# "):
            lines.pop(i)
        break
    cleaned = "\n".join(lines).strip()
    return cleaned or text.strip()


def _plain(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("<br>", " ").replace("<br/>", " ").strip()


def _split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip() for cell in s.split("|")]


def _shade(paragraph, fill: str = "F3F4F6") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def _style_doc(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = HEADING_COLOR
        st.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 9)
        st.paragraph_format.space_after = Pt(4)
    for name in ("List Bullet", "List Number"):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)


def _add_runs(paragraph, text: str) -> None:
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        token = m.group(0)
        if token.startswith("**") or token.startswith("__"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif token.startswith("["):
            label = re.match(r"\[([^\]]+)\]", token)
            paragraph.add_run(label.group(1) if label else token)
        else:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def _set_cell(cell, text: str, *, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    _add_runs(p, text)
    if bold:
        for run in p.runs:
            run.bold = True


def _add_table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    ncols = max(len(header), max((len(r) for r in rows), default=0))
    if ncols == 0:
        return
    table = doc.add_table(rows=1, cols=ncols)
    try:
        table.style = "Light Grid Accent 1"
    except Exception:
        table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for i in range(ncols):
        _set_cell(header_cells[i], header[i] if i < len(header) else "", bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i in range(ncols):
            _set_cell(cells[i], row[i] if i < len(row) else "")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_markdown_to_docx(doc: Document, md_text: str) -> None:
    lines = md_text.split("\n")
    i = 0
    paragraph_buf: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_buf:
            p = doc.add_paragraph()
            _add_runs(p, " ".join(paragraph_buf))
            paragraph_buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            lang = stripped[3:].strip() or "teks"
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run("\n".join(code_lines) if code_lines else "")
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            _shade(p)
            if code_lines:
                note = doc.add_paragraph()
                nr = note.add_run(f"[blok kode: {lang}]")
                nr.italic = True
                nr.font.size = Pt(8)
                nr.font.color.rgb = MUTED
            continue

        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            flush_paragraph()
            header = _split_table_row(lines[i])
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            _add_table(doc, header, rows)
            continue

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        m = _HEADING_RE.match(stripped)
        if m:
            flush_paragraph()
            level = len(m.group(1))
            text = _plain(m.group(2))
            if level == 1:
                doc.add_heading(text, level=1)
            else:
                doc.add_heading(text, level=min(level - 1, 3))
            i += 1
            continue

        if re.fullmatch(r"(\-{3,}|\*{3,}|_{3,})", stripped):
            flush_paragraph()
            i += 1
            continue

        m = _BULLET_RE.match(line)
        if m:
            flush_paragraph()
            p = doc.add_paragraph(style="List Bullet")
            _add_runs(p, m.group(1).strip())
            i += 1
            continue

        m = _NUMBER_RE.match(line)
        if m:
            flush_paragraph()
            p = doc.add_paragraph(style="List Number")
            _add_runs(p, m.group(1).strip())
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            run = p.add_run(_plain(stripped.lstrip("> ").strip()))
            run.italic = True
            run.font.color.rgb = MUTED
            i += 1
            continue

        paragraph_buf.append(stripped)
        i += 1

    flush_paragraph()


def _add_figures_docx(doc: Document, figures: list[dict[str, Any]], heading: str = "Lampiran Grafik") -> None:
    existing = [f for f in figures if config.abs_path(f["path"]).exists()]
    if not existing:
        return
    doc.add_page_break()
    doc.add_heading(heading, level=1)
    for idx, fig in enumerate(existing, start=1):
        path = config.abs_path(fig["path"])
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        try:
            from PIL import Image
            with Image.open(path) as im:
                w, h = im.size
            width_in = 6.3
            if h / max(w, 1) * width_in > 7.6:
                p.add_run().add_picture(str(path), height=Inches(7.6))
            else:
                p.add_run().add_picture(str(path), width=Inches(width_in))
        except Exception:
            p.add_run().add_picture(str(path), width=Inches(6.3))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(f"Gambar {idx}. {fig.get('caption') or fig.get('title') or ''}".strip())
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = MUTED


def build_docx(md_text: str, title: str, meta_lines: list[str], figures: list[dict[str, Any]],
               out_path: Path) -> None:
    doc = Document()
    _style_doc(doc)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        footer_p = section.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = footer_p.add_run("Laporan dibuat dengan AI Data Analyst")
        fr.font.size = Pt(8)
        fr.font.color.rgb = MUTED

    doc.add_heading(title, level=0)
    for line in meta_lines:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.size = Pt(9)
        r.font.color.rgb = MUTED
        p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph()
    _add_markdown_to_docx(doc, md_text)
    _add_figures_docx(doc, figures)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


_PDF_CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 20mm 16mm;
  @top-right { content: "AI Data Analyst"; font-size: 8pt; color: #9ca3af; }
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #6b7280; }
}
* { box-sizing: border-box; }
body { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; font-size: 9.8pt; line-height: 1.55; color: #1f2937; margin: 0; }
h1 { font-size: 19pt; color: #1e3a8a; margin: 0 0 3mm 0; line-height: 1.25; }
h2 { font-size: 13pt; color: #1e40af; border-bottom: 1.4pt solid #dbeafe; padding-bottom: 1.2mm; margin: 7mm 0 2.5mm 0; page-break-after: avoid; }
h3 { font-size: 11pt; color: #1d4ed8; margin: 5mm 0 1.8mm 0; page-break-after: avoid; }
h4 { font-size: 10pt; color: #1d4ed8; margin: 4mm 0 1.5mm 0; page-break-after: avoid; }
p { margin: 0 0 2.6mm 0; text-align: justify; }
ul, ol { margin: 0 0 3mm 0; padding-left: 6mm; }
li { margin-bottom: 1mm; }
table { border-collapse: collapse; width: 100%; margin: 2.5mm 0 4mm 0; font-size: 8.5pt; }
tr { page-break-inside: avoid; }
th { background: #eff6ff; color: #1e3a8a; text-align: left; font-weight: bold; }
th, td { border: 0.6pt solid #cbd5e1; padding: 1.5mm 2mm; vertical-align: top; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f3f4f6; padding: 0 1mm; }
pre { background: #f8fafc; border: 0.6pt solid #e2e8f0; padding: 2.5mm; white-space: pre-wrap; word-wrap: break-word; font-size: 8pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 2.5pt solid #93c5fd; margin: 2mm 0; padding: 1mm 3mm; color: #374151; background: #f8fafc; }
.meta { color: #6b7280; font-size: 8.8pt; margin: 0 0 6mm 0; }
.figures { page-break-before: always; }
figure { margin: 0 0 6mm 0; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 200mm; }
figcaption { font-size: 8.4pt; color: #4b5563; margin-top: 1.5mm; font-style: italic; }
hr { border: none; border-top: 0.6pt solid #e5e7eb; margin: 4mm 0; }
"""


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def render_html(md_text: str, title: str, meta_lines: list[str], figures: list[dict[str, Any]]) -> str:
    body = md_lib.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    meta = "<br>".join(_esc(line) for line in meta_lines)
    fig_parts: list[str] = []
    existing = [f for f in figures if config.abs_path(f["path"]).exists()]
    for idx, fig in enumerate(existing, start=1):
        caption = fig.get("caption") or fig.get("title") or ""
        uri = config.abs_path(fig["path"]).resolve().as_uri()
        fig_parts.append(
            f'<figure><img src="{uri}" alt=""><figcaption>Gambar {idx}. {_esc(str(caption))}</figcaption></figure>'
        )
    figures_html = ""
    if fig_parts:
        figures_html = '<section class="figures"><h2>Lampiran Grafik</h2>' + "".join(fig_parts) + "</section>"
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><title>{_esc(title)}</title>
<style>{_PDF_CSS}</style></head>
<body>
<header><h1>{_esc(title)}</h1><p class="meta">{meta}</p></header>
<main>{body}</main>
{figures_html}
</body></html>"""


def build_pdf(md_text: str, title: str, meta_lines: list[str], figures: list[dict[str, Any]],
              out_path: Path) -> None:
    from weasyprint import HTML

    html = render_html(md_text, title, meta_lines, figures)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html, base_url=str(config.ROOT)).write_pdf(str(out_path))


def build_report(*, markdown_text: str, title: str, dataset_name: str,
                 figures: list[dict[str, Any]] | None = None, dataset_id: str = "ds",
                 model: str | None = None, extra_meta: list[str] | None = None) -> dict[str, Any]:
    config.ensure_dirs()
    title = (title or "Laporan Analisis Data").strip()[:150]
    prepared = prepare_markdown(markdown_text)
    if len(prepared) < 40:
        raise ValueError("Isi laporan terlalu pendek/kosong; laporan tidak dibuat.")

    seen: set[str] = set()
    figs: list[dict[str, Any]] = []
    for fig in figures or []:
        path = str(fig.get("path") or "")
        if not path or path in seen:
            continue
        if not config.abs_path(path).exists():
            continue
        seen.add(path)
        figs.append({"path": path, "caption": fig.get("caption") or fig.get("title") or ""})

    now = datetime.now()
    meta_lines = [
        f"Dataset: {dataset_name}",
        f"Tanggal: {now.strftime('%d-%m-%Y %H:%M')}",
    ]
    if model:
        meta_lines.append(f"Disusun dengan model: {model}")
    meta_lines.extend(extra_meta or [])

    out_dir = config.REPORTS_DIR / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{now.strftime('%Y%m%d_%H%M%S')}_{safe_stem(title)}"
    md_path = out_dir / f"{stem}.md"
    docx_path = out_dir / f"{stem}.docx"
    pdf_path = out_dir / f"{stem}.pdf"

    md_file = f"# {title}\n\n" + "\n\n".join(meta_lines) + "\n\n" + prepared + "\n"
    md_path.write_text(md_file, encoding="utf-8")

    docx_error = pdf_error = None
    try:
        build_docx(prepared, title, meta_lines, figs, docx_path)
    except Exception as exc:
        docx_error = f"{type(exc).__name__}: {exc}"
    try:
        build_pdf(prepared, title, meta_lines, figs, pdf_path)
    except Exception as exc:
        pdf_error = f"{type(exc).__name__}: {exc}"
    if docx_error and pdf_error:
        raise RuntimeError(f"Gagal membuat DOCX ({docx_error}) dan PDF ({pdf_error}).")

    return {
        "title": title,
        "markdown": prepared,
        "meta_lines": meta_lines,
        "docx_path": config.rel(docx_path) if docx_path.exists() else "",
        "pdf_path": config.rel(pdf_path) if pdf_path.exists() else "",
        "md_path": config.rel(md_path),
        "figures": figs,
        "warnings": [w for w in (docx_error and f"DOCX: {docx_error}", pdf_error and f"PDF: {pdf_error}") if w],
    }
