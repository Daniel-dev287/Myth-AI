"""Endpoint sistem: health, models, settings, artefak."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

import db_tools
import myth_store
from datalab import config as dl_config
from journal_rag import JournalStore
from providers import PROVIDERS

from . import common
from .models import SettingRequest

router = APIRouter()


@router.get("/health")
def health() -> Dict[str, Any]:
    settings = common.settings()
    conn = db_tools.get_connection()
    db_ok = False
    if conn:
        db_ok = True
        db_tools._close(conn)
    docs = []
    try:
        docs = JournalStore().list_documents()
    except Exception:
        pass
    return {
        "status": "ok",
        "db": db_ok,
        "providers": list(PROVIDERS),
        "journals": len(docs),
        "model_defaults": {"provider": settings.default_provider, "model": settings.default_model},
    }


@router.get("/models")
def models() -> Dict[str, Any]:
    return {"models": common.runtime_main().list_all_models()}


@router.get("/settings")
def get_settings() -> Dict[str, Any]:
    return {"settings": {
        "default_provider": myth_store.get_setting("default_provider", common.settings().default_provider),
        "default_model": myth_store.get_setting("default_model", common.settings().default_model),
        "chart_theme": myth_store.get_setting("chart_theme", "dark"),
    }}


@router.put("/settings")
def put_setting(req: SettingRequest) -> Dict[str, Any]:
    if req.key not in {"default_provider", "default_model", "chart_theme"}:
        raise HTTPException(status_code=400, detail="Key pengaturan tidak dikenal.")
    if not myth_store.set_setting(req.key, req.value):
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia.")
    return {"ok": True}


@router.get("/artifacts/{path:path}")
def get_artifact(path: str) -> FileResponse:
    base = dl_config.ARTIFACTS_DIR.resolve()
    target = (base / path).resolve()
    if base != target and base not in target.parents:
        raise HTTPException(status_code=404, detail="Artefak tidak ditemukan.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Artefak tidak ditemukan.")
    return FileResponse(target)
