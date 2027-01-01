"""Endpoint lineage & versi dataset."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

import myth_store
from research import lineage as research_lineage

from . import common

router = APIRouter()


@router.get("/datasets/{dataset_id}/versions")
def dataset_versions(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    research_lineage.ensure_initial_version(row)
    current = myth_store.get_current_dataset_version(dataset_id)
    versions = myth_store.list_dataset_versions(dataset_id)
    return {
        "dataset_id": dataset_id,
        "current_version": research_lineage.public_version(current),
        "versions": [research_lineage.public_version(v) for v in versions],
    }


@router.post("/datasets/{dataset_id}/versions/{version_id}/restore")
def restore_dataset_version(dataset_id: str, version_id: int) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    try:
        restored = research_lineage.restore_version(dataset_id, version_id)
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
    if not restored:
        raise HTTPException(status_code=404, detail="Versi dataset tidak ditemukan.")
    lineage = research_lineage.lineage_payload(dataset_id)
    return {
        "restored": True,
        "dataset_id": dataset_id,
        "current_version": lineage.get("current_version") if lineage else research_lineage.public_version(restored),
        "lineage": lineage,
    }


@router.get("/datasets/{dataset_id}/lineage")
def dataset_lineage(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    payload = research_lineage.lineage_payload(dataset_id)
    if not payload:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    return payload
