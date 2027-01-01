"""Endpoint RAG: jurnal, bukti (evidence), pencarian."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

import myth_store
from journal_rag import JournalStore

from . import common

router = APIRouter()


@router.post("/rag/journals")
async def upload_journal(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    authors: Optional[str] = Form(default=None),
    year: Optional[str] = Form(default=None),
    doi: Optional[str] = Form(default=None),
    journal: Optional[str] = Form(default=None),
    volume: Optional[str] = Form(default=None),
    issue: Optional[str] = Form(default=None),
    page_range: Optional[str] = Form(default=None),
    url: Optional[str] = Form(default=None),
    abstract: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    filename = file.filename or "journal.pdf"
    ext = Path(filename).suffix.lower()
    if ext not in common.ALLOWED_JOURNAL_EXT:
        raise HTTPException(status_code=400, detail=f"Format jurnal tidak didukung: {ext}")
    settings = common.settings()
    uploads = Path(settings.journals_dir) / "uploads"
    temp_path, sha256, _size = await common.save_upload_stream(file, uploads)
    digest = sha256[:10]
    saved = uploads / f"{digest}_{common.safe_name(filename)}{ext}"
    try:
        temp_path.replace(saved)
        common.validate_upload_magic(saved, ext)
        store = JournalStore()
        record = store.index_file(
            saved, title=title, authors=authors, year=year, doi=doi, journal=journal,
            volume=volume, issue=issue, page_range=page_range, url=url, abstract=abstract,
        )
        if record.get("duplicate"):
            existing_path = Path(str(record.get("path") or "")).resolve()
            if existing_path != saved.resolve():
                saved.unlink(missing_ok=True)
    except Exception as exc:
        saved.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=f"Gagal mengindex jurnal: {exc}") from exc
    myth_store.save_rag_document(record)
    return record


@router.get("/rag/journals")
def journals(include_versions: bool = Query(default=False)) -> Dict[str, Any]:
    try:
        docs = JournalStore().list_documents(include_versions=include_versions)
    except Exception:
        docs = []
    return {"documents": docs}


@router.get("/rag/journals/{doc_id}")
def journal_detail(doc_id: str) -> Dict[str, Any]:
    store = JournalStore()
    detail = store.get_document(doc_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Jurnal tidak ditemukan.")
    return detail


@router.patch("/rag/journals/{doc_id}")
def update_journal(doc_id: str, req: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {"title", "authors", "year", "doi", "journal", "volume", "issue", "page_range", "url", "abstract"}
    fields = {k: v for k, v in (req or {}).items() if k in allowed}
    if not fields:
        raise HTTPException(status_code=400, detail="Tidak ada metadata yang dapat diperbarui.")
    store = JournalStore()
    updated = store.update_metadata(doc_id, fields)
    if not updated:
        raise HTTPException(status_code=404, detail="Jurnal tidak ditemukan.")
    myth_store.save_rag_document(updated)
    return updated


@router.delete("/rag/journals/{doc_id}")
def delete_journal(doc_id: str, all_versions: bool = Query(default=False)) -> Dict[str, Any]:
    store = JournalStore()
    all_docs = store.list_documents(include_versions=True)
    target = next((d for d in all_docs if d.get("doc_id") == doc_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Jurnal tidak ditemukan.")
    if all_versions:
        doi = str(target.get("doi") or "").strip().lower()
        if doi:
            targets = [d for d in all_docs if str(d.get("doi") or "").strip().lower() == doi]
        else:
            targets = [target]
    else:
        targets = [target]
    paths = [d.get("path") for d in targets if d.get("path")]
    doc_ids = [d["doc_id"] for d in targets]
    store.delete_document(doc_id, all_versions=all_versions)
    for did in doc_ids:
        myth_store.delete_rag_document(did)
    remaining_paths = {str(d.get("path")) for d in store.list_documents(include_versions=True)}
    for path in paths:
        if str(path) not in remaining_paths:
            try:
                Path(str(path)).unlink(missing_ok=True)
            except Exception:
                pass
    return {"deleted": True, "doc_id": doc_id, "deleted_doc_ids": doc_ids}


@router.get("/rag/evidence")
def list_evidence(doc_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"snippets": myth_store.list_evidence_snippets(doc_id=doc_id)}


@router.post("/rag/evidence")
def create_evidence(req: Dict[str, Any]) -> Dict[str, Any]:
    quote = str(req.get("quote") or "").strip()
    if not quote:
        raise HTTPException(status_code=400, detail="Kutipan bukti tidak boleh kosong.")
    doc_id = req.get("doc_id")
    doc = None
    if doc_id:
        store = JournalStore()
        detail = store.get_document(str(doc_id))
        if not detail:
            raise HTTPException(status_code=404, detail="Dokumen sumber bukti tidak ditemukan.")
        doc = detail["document"]
    snippet_id = myth_store.save_evidence_snippet(
        doc_id=str(doc_id) if doc_id else None,
        chunk_id=req.get("chunk_id"),
        page=int(req["page"]) if req.get("page") not in (None, "") else None,
        section=req.get("section"),
        quote=quote,
        note=str(req.get("note") or "").strip(),
        tags=[str(t).strip() for t in (req.get("tags") or []) if str(t).strip()],
    )
    if not snippet_id:
        raise HTTPException(status_code=503, detail="Gagal menyimpan bukti.")
    item = myth_store.get_evidence_snippet(int(snippet_id))
    if item and doc:
        item["doc_title"] = doc.get("title", "")
        item["doi"] = doc.get("doi", "")
        item["version"] = int(doc.get("version") or 1)
    return item or {"id": snippet_id}


@router.delete("/rag/evidence/{snippet_id}")
def remove_evidence(snippet_id: int) -> Dict[str, Any]:
    if not myth_store.get_evidence_snippet(snippet_id):
        raise HTTPException(status_code=404, detail="Bukti tidak ditemukan.")
    myth_store.delete_evidence_snippet(snippet_id)
    return {"deleted": True, "id": snippet_id}


@router.get("/rag/search")
def rag_search(q: str = Query(..., min_length=1), top_k: int = Query(default=5, ge=1, le=20)) -> Dict[str, Any]:
    try:
        store = JournalStore()
        results = store.search(q, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal mencari jurnal: {exc}") from exc
    return {"query": q, "results": results}
