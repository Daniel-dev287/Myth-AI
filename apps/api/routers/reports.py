"""Endpoint laporan: buat, daftar, detail, hapus, unduh."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

import myth_store
from datalab import config as dl_config
from datalab import report as dl_report
from journal_rag import JournalStore
from verification import build_verification

from . import common
from .models import ReportRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/datasets/{dataset_id}/reports")
def create_report(dataset_id: str, req: ReportRequest) -> Dict[str, Any]:
    row, df = common.load_dataset(dataset_id)
    figures = common.auto_figures(row["id"], req.figures)
    try:
        result = dl_report.build_report(
            markdown_text=req.markdown, title=req.title or "Laporan Analisis Data",
            dataset_name=row.get("name", "dataset"), figures=figures, dataset_id=row["id"],
        )
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
    except Exception as exc:
        logger.exception("Laporan gagal dibuat")
        raise HTTPException(status_code=500, detail=f"Gagal membuat laporan: {exc}") from exc
    try:
        journal_store = JournalStore()
    except Exception:
        journal_store = None
    try:
        evidence_snippets = myth_store.list_evidence_snippets(limit=200)
    except Exception:
        evidence_snippets = []
    verification = build_verification(
        result["markdown"], common.report_evidence(row, df),
        store=journal_store, snippets=evidence_snippets,
    )
    rid = myth_store.save_report(
        dataset_id=row["id"], title=result["title"], markdown=result["markdown"],
        docx_path=result.get("docx_path", ""), pdf_path=result.get("pdf_path", ""), md_path=result.get("md_path", ""),
        verification=verification,
    )
    if not rid:
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk menyimpan laporan.")
    try:
        myth_store.replace_claims("report", str(rid), verification.get("claims") or [])
    except Exception:
        logger.warning("Gagal menyimpan klaim laporan", exc_info=True)
    common.log_lineage(
        row["id"], "report",
        f"Laporan dibuat: {result['title']}.",
        params={"report_id": rid, "title": result["title"], "verification_level": verification.get("level")},
        source_run_type="report", source_run_id=str(rid),
    )
    return {
        "id": rid, "dataset_id": row["id"], "title": result["title"], "markdown": result["markdown"],
        "docx_path": result.get("docx_path", ""), "pdf_path": result.get("pdf_path", ""), "md_path": result.get("md_path", ""),
        "figures": result.get("figures", []), "warnings": result.get("warnings", []), "verification": verification,
    }


@router.get("/reports")
def reports(dataset_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    items = myth_store.list_reports(dataset_id=dataset_id)
    for item in items:
        row = myth_store.get_dataset(item["dataset_id"])
        item["dataset_name"] = row.get("name") if row else ""
    return {"reports": items}


@router.get("/datasets/{dataset_id}/reports")
def dataset_reports(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    items = myth_store.list_reports(dataset_id=row["id"])
    for item in items:
        item["dataset_name"] = row.get("name")
    return {"reports": items}


@router.get("/reports/{report_id}")
def report_detail(report_id: int) -> Dict[str, Any]:
    row = myth_store.get_report(report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Laporan tidak ditemukan.")
    ds = myth_store.get_dataset(row["dataset_id"])
    row["dataset_name"] = ds.get("name") if ds else ""
    return row


@router.delete("/reports/{report_id}")
def delete_report(report_id: int) -> Dict[str, Any]:
    row = myth_store.get_report(report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Laporan tidak ditemukan.")
    for key in ("docx_path", "pdf_path", "md_path"):
        rel_path = row.get(key) or ""
        if rel_path:
            try:
                dl_config.abs_path(rel_path).unlink(missing_ok=True)
            except Exception:
                pass
    myth_store.delete_report(report_id)
    try:
        myth_store.replace_claims("report", str(report_id), [])
    except Exception:
        pass
    return {"deleted": True, "id": report_id}


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, fmt: str = Query(default="pdf", pattern="^(pdf|docx|md)$")) -> FileResponse:
    row = myth_store.get_report(report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Laporan tidak ditemukan.")
    key = {"pdf": "pdf_path", "docx": "docx_path", "md": "md_path"}[fmt]
    path = Path(row.get(key) or "")
    if not path.is_absolute():
        path = dl_config.abs_path(row.get(key) or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="File laporan tidak tersedia.")
    return FileResponse(path, filename=path.name)
