"""App factory Myth AI Engine.

Semua endpoint tinggal di ``routers/`` per domain; file ini hanya menyusun
aplikasi, middleware keamanan, dan lifespan. Atribut ``list_all_models``,
``get_provider``, dan ``run_turn`` tetap diimpor di sini agar wiring provider
tunggal dan monkeypatch di tes tetap bekerja.
"""
from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import config
import db_tools
import myth_store
from datalab import config as dl_config
from providers import PROVIDERS, get_provider, list_all_models
from run_turn import run_turn

from routers import (
    analysis as analysis_routes,
    automl as automl_routes,
    datasets as datasets_routes,
    lineage as lineage_routes,
    rag as rag_routes,
    refinery as refinery_routes,
    reports as reports_routes,
    research as research_routes,
    sandbox as sandbox_routes,
    second_brain as second_brain_routes,
    settings as settings_routes,
)


@asynccontextmanager
async def _lifespan(application: FastAPI):
    settings = _settings()
    config.ensure_directories(settings)
    Path(settings.journals_dir).mkdir(parents=True, exist_ok=True)
    myth_store.DATA_DIR.mkdir(parents=True, exist_ok=True)
    dl_config.ensure_dirs()
    db_tools.ensure_schema()
    myth_store.ensure_myth_schema()
    yield


app = FastAPI(title="Myth AI Engine", version="0.1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _settings():
    return config.get_settings()


@app.middleware("http")
async def internal_token_middleware(request: Request, call_next):
    """Lindungi API internal dan batasi ukuran body request."""
    if request.method == "OPTIONS":
        return await call_next(request)
    if request.method in ("POST", "PUT", "PATCH"):
        settings = _settings()
        raw_length = request.headers.get("content-length")
        if raw_length:
            try:
                length = int(raw_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Content-Length tidak valid."})
            is_upload = (
                request.url.path in ("/datasets", "/rag/journals")
                or request.url.path.endswith("/automl/evaluate")
            )
            limit = settings.max_upload_mb * 1024 * 1024 if is_upload else settings.max_json_body_bytes
            if is_upload:
                limit += 2 * 1024 * 1024
            if length > limit:
                limit_mb = max(1, limit // (1024 * 1024))
                return JSONResponse(status_code=413, content={"detail": f"Ukuran request melebihi batas {limit_mb} MB."})
    if request.url.path == "/health":
        return await call_next(request)
    token = _settings().internal_api_token
    if token:
        supplied = request.headers.get("x-internal-token", "")
        if not supplied or not secrets.compare_digest(supplied, token):
            return JSONResponse(status_code=401, content={"detail": "Akses internal API tidak sah."})
    return await call_next(request)


app.include_router(settings_routes.router)
app.include_router(second_brain_routes.router)
app.include_router(datasets_routes.router)
app.include_router(analysis_routes.router)
app.include_router(automl_routes.router)
app.include_router(refinery_routes.router)
app.include_router(reports_routes.router)
app.include_router(lineage_routes.router)
app.include_router(research_routes.router)
app.include_router(rag_routes.router)
app.include_router(sandbox_routes.router)

# Re-export untuk kompatibilitas (dan target monkeypatch di tes).
__all__ = ["app", "PROVIDERS", "get_provider", "list_all_models", "run_turn"]
