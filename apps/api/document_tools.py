from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import get_settings
from file_tools import SandboxError, _check_no_symlink_components, _get_root, resolve_sandbox_path
from schemas import ToolResult


def _truncate_join(parts: List[str], limit: int) -> Tuple[str, bool]:
    out = []
    total = 0
    truncated = False
    for part in parts:
        if not part:
            continue
        if total >= limit:
            truncated = True
            break
        remaining = limit - total
        if len(part) > remaining:
            out.append(part[:remaining])
            total += remaining
            truncated = True
            break
        out.append(part)
        total += len(part)
    return "\n".join(out), truncated


def _iter_docx_blocks(parent):
    from docx.document import Document as _Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    else:
        parent_elm = parent._tc
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def _extract_pdf(target: Path, settings, limit: int) -> Tuple[str, Dict, List[str]]:
    import pypdf
    warnings: List[str] = []
    reader = pypdf.PdfReader(str(target))
    page_count = len(reader.pages)
    max_pages = min(page_count, settings.max_pdf_pages)
    parts: List[str] = []
    truncated = page_count > max_pages
    total_len = 0
    for idx in range(max_pages):
        try:
            page_text = reader.pages[idx].extract_text() or ""
        except Exception as exc:
            warnings.append(f"page_{idx+1}_extract_error: {exc}")
            page_text = ""
        if page_text.strip():
            block = f"--- Halaman {idx + 1} ---\n{page_text.strip()}"
            if total_len + len(block) > limit:
                parts.append(block[: limit - total_len])
                truncated = True
                break
            parts.append(block)
            total_len += len(block)
    text = "\n\n".join(parts).strip()
    meta = {"page_count": page_count, "pages_processed": max_pages, "truncated": truncated}
    if not text:
        return "", meta, warnings + ["no_selectable_text"]
    return text, meta, warnings


def _extract_docx(target: Path, limit: int) -> Tuple[str, Dict, List[str]]:
    import docx
    doc = docx.Document(str(target))
    parts: List[str] = []
    total_len = 0
    truncated = False
    warnings: List[str] = []
    for block in _iter_docx_blocks(doc):
        if hasattr(block, "text") and hasattr(block, "style"):
            txt = block.text.strip()
            if not txt:
                continue
            style_name = getattr(getattr(block, "style", None), "name", "") or ""
            if style_name.lower().startswith("heading"):
                txt = f"## {txt}"
            part = txt
        else:
            rows = []
            for row in block.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
            part = "\n".join(rows) if rows else ""
        if not part:
            continue
        if total_len + len(part) > limit:
            parts.append(part[: max(0, limit - total_len)])
            truncated = True
            break
        parts.append(part)
        total_len += len(part)
    return "\n\n".join(parts).strip(), {"truncated": truncated}, warnings


def _extract_spreadsheet(target: Path, settings, limit: int) -> Tuple[str, Dict, List[str]]:
    import pandas as pd
    ext = target.suffix.lower()
    warnings: List[str] = []
    parts: List[str] = []
    sheets_info: List[Dict] = []
    truncated = False
    total_len = 0
    if ext == ".csv":
        try:
            df = pd.read_csv(target, nrows=settings.max_excel_rows)
        except Exception as exc:
            return "", {}, [f"csv_read_error: {exc}"]
        sheets_info.append({"name": "csv", "rows": len(df), "columns": list(df.columns)})
        block = f"--- Sheet: csv ({len(df)} baris, {len(df.columns)} kolom) ---\n{df.to_string(index=False)}"
        return block[:limit], {"sheet_names": ["csv"], "sheets": sheets_info, "truncated": len(block) > limit}, warnings

    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        sheets = pd.read_excel(target, sheet_name=None, engine=engine)
    except ImportError as exc:
        return "", {}, [f"missing_engine: {exc}"]
    except Exception as exc:
        return "", {}, [f"excel_read_error: {exc}"]

    names = list(sheets.keys())
    process_names = names[: settings.max_excel_sheets]
    if len(names) > len(process_names):
        truncated = True
        warnings.append(f"sheets_truncated: {len(names)} sheets, processed {len(process_names)}")
    rows_remaining = settings.max_excel_rows
    for name in process_names:
        df = sheets[name]
        sheets_info.append({"name": name, "rows": int(len(df)), "columns": [str(c) for c in df.columns]})
        if rows_remaining <= 0:
            truncated = True
            continue
        head = df.head(rows_remaining)
        rows_remaining -= len(head)
        block = f"--- Sheet: {name} ({len(df)} baris, {len(df.columns)} kolom) ---\n{head.to_string(index=False)}"
        if total_len + len(block) > limit:
            parts.append(block[: max(0, limit - total_len)])
            truncated = True
            break
        parts.append(block)
        total_len += len(block)
    return "\n\n".join(parts).strip(), {"sheet_names": names, "sheets": sheets_info, "truncated": truncated}, warnings


def _extract_pptx(target: Path, settings, limit: int) -> Tuple[str, Dict, List[str]]:
    from pptx import Presentation
    prs = Presentation(str(target))
    slide_count = len(prs.slides)
    process = min(slide_count, settings.max_pptx_slides)
    parts: List[str] = []
    total_len = 0
    truncated = slide_count > process
    warnings: List[str] = []
    for idx in range(process):
        slide = prs.slides[idx]
        lines = [f"--- Slide {idx + 1} ---"]
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text.strip():
                lines.append(shape.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    lines.append("| " + " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells) + " |")
        block = "\n".join(lines)
        if total_len + len(block) > limit:
            parts.append(block[: max(0, limit - total_len)])
            truncated = True
            break
        parts.append(block)
        total_len += len(block)
    return "\n\n".join(parts).strip(), {"slide_count": slide_count, "slides_processed": process, "truncated": truncated}, warnings


def read_document(
    path: str,
    max_chars: Optional[int] = None,
    root: Optional[Path] = None,
) -> ToolResult:
    settings = get_settings()
    base = _get_root(root)
    try:
        if max_chars is not None and (not isinstance(max_chars, int) or max_chars <= 0):
            return ToolResult.failure("invalid_arguments", "max_chars harus integer > 0.")
        limit = min(max_chars or settings.max_document_chars, settings.max_document_chars)
        target = resolve_sandbox_path(path, base)
        _check_no_symlink_components(base, target)
        if not target.is_file():
            return ToolResult.failure("not_found", f"File '{path}' tidak ditemukan.")
        ext = target.suffix.lower()
        if ext not in {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".pptx"}:
            return ToolResult.failure("unsupported_format", f"Format '{ext}' tidak didukung.")

        warnings: List[str] = []
        meta: Dict = {}
        if ext == ".pdf":
            text, meta, warnings = _extract_pdf(target, settings, limit)
            if not text and "no_selectable_text" in warnings:
                meta = {**meta, "size_bytes": target.stat().st_size, "extension": ext, "warnings": warnings}
                return ToolResult.failure(
                    "no_selectable_text",
                    "PDF tidak memiliki teks yang dapat diekstrak (kemungkinan hasil scan); diperlukan OCR.",
                    metadata=meta,
                )
        elif ext == ".docx":
            text, meta, warnings = _extract_docx(target, limit)
        elif ext in {".xlsx", ".xls", ".csv"}:
            text, meta, warnings = _extract_spreadsheet(target, settings, limit)
            if warnings and any(w.startswith("missing_engine:") for w in warnings):
                return ToolResult.failure("unsupported_format", "; ".join(warnings), metadata={"extension": ext})
        else:
            text, meta, warnings = _extract_pptx(target, settings, limit)

        if len(text) > limit:
            text = text[:limit]
            meta["truncated"] = True
        meta.update({
            "file_name": target.name,
            "extension": ext,
            "size_bytes": target.stat().st_size,
            "extracted_chars": len(text),
            "warnings": warnings,
        })
        if not text.strip() and not warnings:
            return ToolResult.failure("no_selectable_text", "Dokumen tidak menghasilkan teks.", metadata=meta)
        return ToolResult.success({"text": text, "metadata": meta}, metadata=meta)
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except PermissionError:
        return ToolResult.failure("permission_denied", f"Akses ditolak membaca '{path}'.")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal membaca dokumen: {exc}")