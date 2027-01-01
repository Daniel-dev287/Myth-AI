"""Endpoint research intelligence: verifikasi klaim, klaim-bukti, manifest reproducibility."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

import myth_store
from journal_rag import JournalStore
from research import reproducibility as research_repro
from verification import build_verification

from . import common

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/research/verify")
def research_verify(req: Dict[str, Any]) -> Dict[str, Any]:
    text = str(req.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks yang diverifikasi tidak boleh kosong.")
    evidence: Dict[str, Any] = {}
    dataset_id = str(req.get("dataset_id") or "").strip()
    if dataset_id:
        row, df = common.load_dataset(dataset_id)
        evidence = common.report_evidence(row, df)
    try:
        store = JournalStore()
    except Exception:
        store = None
    try:
        snippets = myth_store.list_evidence_snippets(limit=300)
    except Exception:
        snippets = []
    return build_verification(text, evidence, [], store=store, snippets=snippets)


@router.get("/research/claims")
def research_claims(source_type: Optional[str] = Query(default=None),
                    source_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"claims": myth_store.list_claims(source_type=source_type, source_id=source_id)}


@router.post("/research/claims")
def research_create_claim(req: Dict[str, Any]) -> Dict[str, Any]:
    claim_text = str(req.get("claim_text") or "").strip()
    if len(claim_text) < 5:
        raise HTTPException(status_code=400, detail="Teks klaim minimal 5 karakter.")
    evidence_items = []
    for ev in req.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        quote = str(ev.get("quote") or "").strip()
        if not quote:
            continue
        evidence_items.append({
            "doc_id": ev.get("doc_id"),
            "chunk_id": ev.get("chunk_id"),
            "page": ev.get("page"),
            "quote": quote,
            "match_score": ev.get("match_score"),
            "relation": ev.get("relation") or "mendukung",
        })
    status = str(req.get("status") or ("sebagian" if evidence_items else "belum_cukup_bukti"))
    claim_id = myth_store.save_claim(
        claim_text=claim_text, status=status, source_type="manual",
        source_id=req.get("source_id") or None, section=req.get("section") or None,
        confidence=req.get("confidence"), evidence_kind="manual" if evidence_items else "tidak_ada",
        detail={"note": str(req.get("note") or "").strip()}, evidence=evidence_items,
    )
    if not claim_id:
        raise HTTPException(status_code=503, detail="Gagal menyimpan klaim.")
    return {"claim": myth_store.get_claim(int(claim_id))}


@router.post("/research/claims/{claim_id}/evidence")
def research_add_claim_evidence(claim_id: int, req: Dict[str, Any]) -> Dict[str, Any]:
    claim = myth_store.get_claim(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Klaim tidak ditemukan.")
    quote = str(req.get("quote") or "").strip()
    if not quote:
        raise HTTPException(status_code=400, detail="Kutipan bukti tidak boleh kosong.")
    doc_id = req.get("doc_id")
    if doc_id:
        store = JournalStore()
        if not store.get_document(str(doc_id)):
            raise HTTPException(status_code=404, detail="Dokumen sumber bukti tidak ditemukan.")
    ev = {
        "doc_id": doc_id,
        "chunk_id": req.get("chunk_id"),
        "page": int(req["page"]) if req.get("page") not in (None, "") else None,
        "quote": quote,
        "match_score": req.get("match_score"),
        "relation": req.get("relation") or "mendukung",
    }
    ev_id = myth_store.add_claim_evidence(claim_id, ev)
    if not ev_id:
        raise HTTPException(status_code=503, detail="Gagal menambahkan bukti ke klaim.")
    if claim.get("status") in ("belum_cukup_bukti", "tidak_didukung"):
        myth_store.update_claim_status(claim_id, "perlu_ditinjau")
    return {"claim": myth_store.get_claim(claim_id)}


@router.delete("/research/claims/{claim_id}")
def research_delete_claim(claim_id: int) -> Dict[str, Any]:
    if not myth_store.get_claim(claim_id):
        raise HTTPException(status_code=404, detail="Klaim tidak ditemukan.")
    myth_store.delete_claim(claim_id)
    return {"deleted": True, "id": claim_id}


@router.get("/research/manifests")
def research_manifests(dataset_id: Optional[str] = Query(default=None),
                       run_type: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    items = myth_store.list_repro_manifests(dataset_id=dataset_id, run_type=run_type)
    out = []
    for item in items:
        manifest = item.get("manifest") or {}
        out.append({
            "id": item.get("id"),
            "run_type": item.get("run_type"),
            "run_id": item.get("run_id"),
            "dataset_id": item.get("dataset_id"),
            "dataset_version_id": item.get("dataset_version_id"),
            "manifest_sha256": item.get("manifest_sha256"),
            "created_at": str(item.get("created_at") or ""),
            "manifest": manifest,
        })
    return {"manifests": out}


@router.get("/research/manifests/{manifest_id}")
def research_manifest_detail(manifest_id: int) -> Dict[str, Any]:
    record = myth_store.get_repro_manifest(manifest_id)
    if not record:
        raise HTTPException(status_code=404, detail="Manifest tidak ditemukan.")
    return {
        "id": record.get("id"),
        "run_type": record.get("run_type"),
        "run_id": record.get("run_id"),
        "dataset_id": record.get("dataset_id"),
        "dataset_version_id": record.get("dataset_version_id"),
        "manifest_sha256": record.get("manifest_sha256"),
        "created_at": str(record.get("created_at") or ""),
        "manifest": record.get("manifest") or {},
        "markdown": research_repro.manifest_to_markdown(record.get("manifest") or {}),
    }


@router.post("/research/manifests/{manifest_id}/verify")
def research_manifest_verify(manifest_id: int) -> Dict[str, Any]:
    record = myth_store.get_repro_manifest(manifest_id)
    if not record:
        raise HTTPException(status_code=404, detail="Manifest tidak ditemukan.")
    return research_repro.verify_manifest(record)


@router.post("/research/manifests/{manifest_id}/replay")
def research_manifest_replay(manifest_id: int) -> Dict[str, Any]:
    record = myth_store.get_repro_manifest(manifest_id)
    if not record:
        raise HTTPException(status_code=404, detail="Manifest tidak ditemukan.")
    try:
        return research_repro.replay_manifest(record)
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
    except Exception as exc:
        logger.exception("Replay manifest gagal")
        raise HTTPException(status_code=500, detail=f"Replay gagal: {exc}") from exc
