from __future__ import annotations

import hashlib
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import config
import db_tools
import myth_store
from datalab import data_utils
from journal_rag import JournalStore
from providers import PROVIDERS, get_provider, list_all_models
from run_turn import run_turn
from tool_executor import ToolRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(application: FastAPI):
    settings = _settings()
    config.ensure_directories(settings)
    Path(settings.journals_dir).mkdir(parents=True, exist_ok=True)
    myth_store.DATA_DIR.mkdir(parents=True, exist_ok=True)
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

ALLOWED_DATA_EXT = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm"}
ALLOWED_JOURNAL_EXT = {".pdf", ".docx", ".txt", ".md"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024


def _safe_name(name: str) -> str:
    stem = Path(name or "file").stem
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_") or "file"
    return stem[:80]


def _settings():
    return config.get_settings()


class ChatRequest(BaseModel):
    message: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    provider: str = "ollama"
    model: str = ""
    conversation_id: Optional[int] = None


class SettingRequest(BaseModel):
    key: str
    value: Any


@app.get("/health")
def health() -> Dict[str, Any]:
    settings = _settings()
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
        "ollama_host": settings.ollama_host,
        "providers": list(PROVIDERS),
        "journals": len(docs),
        "model_defaults": {"provider": settings.default_provider, "model": settings.default_model},
    }


@app.get("/models")
def models() -> Dict[str, Any]:
    return {"models": list_all_models()}


@app.post("/datasets")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    filename = file.filename or "dataset.csv"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_DATA_EXT:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung: {ext}")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran file melebihi batas 150 MB.")
    ds_id = hashlib.sha256(raw).hexdigest()[:16]
    myth_store.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = myth_store.DATA_DIR / f"{ds_id}_{_safe_name(filename)}{ext}"
    out_path.write_bytes(raw)
    try:
        df = data_utils.read_dataframe(out_path)
        profile = data_utils.profile_dataframe(df)
        summary = data_utils.summarize_dataframe(df)
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Gagal membaca data: {exc}") from exc
    ok = myth_store.save_dataset(
        id=ds_id, name=filename, path=str(out_path), sha256=hashlib.sha256(raw).hexdigest(),
        rows=int(len(df)), cols=int(len(df.columns)), profile=profile,
    )
    if not ok:
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk menyimpan metadata dataset.")
    return {
        "id": ds_id, "name": filename, "rows": int(len(df)), "cols": int(len(df.columns)),
        "profile": profile, "summary": summary,
    }


@app.get("/datasets")
def datasets() -> Dict[str, Any]:
    items = []
    for row in myth_store.list_datasets():
        items.append({
            "id": row["id"], "name": row["name"], "rows": row["rows"], "cols": row["cols"],
            "created_at": str(row.get("created_at") or ""),
        })
    return {"datasets": items}


@app.get("/datasets/{dataset_id}")
def dataset_detail(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    try:
        df = data_utils.read_dataframe(row["path"])
        summary = data_utils.summarize_dataframe(df)
        preview = df.head(20).fillna("").astype(str).to_dict(orient="records")
        columns = list(df.columns)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memuat dataset: {exc}") from exc
    return {
        "id": row["id"], "name": row["name"], "rows": row["rows"], "cols": row["cols"],
        "profile": row.get("profile") or {}, "summary": summary,
        "columns": columns, "preview": preview,
    }


@app.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    try:
        Path(row["path"]).unlink(missing_ok=True)
    except Exception:
        pass
    myth_store.delete_dataset(dataset_id)
    return {"deleted": True, "id": dataset_id}


@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    provider_name = (req.provider or _settings().default_provider or "ollama").strip().lower()
    if provider_name not in PROVIDERS:
        raise HTTPException(status_code=400, detail=f"Provider tidak dikenal: {provider_name}")
    model = (req.model or _settings().default_model or "").strip()
    if not model:
        if provider_name == "ollama":
            model = "qwen3.5:4b"
        else:
            raise HTTPException(status_code=400, detail="Model wajib diisi untuk provider ini.")
    user_text = (req.message or "").strip()
    if not user_text and req.messages:
        for item in reversed(req.messages):
            if item.get("role") == "user":
                user_text = str(item.get("content") or "").strip()
                break
    if not user_text:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")
    settings = _settings()
    cid = req.conversation_id or 1
    messages: List[Dict[str, Any]] = [{"role": "system", "content": config.load_system_prompt(settings)}]
    if req.messages:
        for item in req.messages[-settings.history_max_messages:]:
            if item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != user_text:
        messages.append({"role": "user", "content": user_text})
    request_settings = replace(settings, model_name=model)
    try:
        provider = get_provider(provider_name, request_settings)
        registry = ToolRegistry(request_settings)
        result = run_turn(
            messages, user_text, conversation_id=cid, settings=request_settings,
            registry=registry, client=provider,
        )
    except Exception as exc:
        logger.exception("Chat gagal")
        raise HTTPException(status_code=502, detail=f"Gagal memproses chat: {exc}") from exc
    return {
        "content": result.final_content,
        "status": result.task.status,
        "provider": provider_name,
        "model": model,
        "conversation_id": cid,
        "events": result.events,
        "tool_calls": result.task.tool_calls,
        "artifacts": result.task.artifacts,
        "sources": result.task.sources,
        "errors": result.task.errors,
        "warnings": result.task.warnings,
    }


@app.post("/rag/journals")
async def upload_journal(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    authors: Optional[str] = Form(default=None),
    year: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    filename = file.filename or "journal.pdf"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_JOURNAL_EXT:
        raise HTTPException(status_code=400, detail=f"Format jurnal tidak didukung: {ext}")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran file melebihi batas 150 MB.")
    settings = _settings()
    uploads = Path(settings.journals_dir) / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(raw).hexdigest()[:10]
    saved = uploads / f"{digest}_{_safe_name(filename)}{ext}"
    saved.write_bytes(raw)
    try:
        store = JournalStore()
        record = store.index_file(saved, title=title, authors=authors, year=year)
    except Exception as exc:
        saved.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Gagal mengindex jurnal: {exc}") from exc
    myth_store.save_rag_document(record)
    return record


@app.get("/rag/journals")
def journals() -> Dict[str, Any]:
    try:
        docs = JournalStore().list_documents()
    except Exception:
        docs = []
    return {"documents": docs}


@app.delete("/rag/journals/{doc_id}")
def delete_journal(doc_id: str) -> Dict[str, Any]:
    store = JournalStore()
    docs = [d for d in store.list_documents() if d.get("doc_id") == doc_id]
    if not docs:
        raise HTTPException(status_code=404, detail="Jurnal tidak ditemukan.")
    path = docs[0].get("path")
    store.delete_document(doc_id)
    myth_store.delete_rag_document(doc_id)
    if path:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass
    return {"deleted": True, "doc_id": doc_id}


@app.get("/rag/search")
def rag_search(q: str = Query(..., min_length=1), top_k: int = Query(default=5, ge=1, le=20)) -> Dict[str, Any]:
    try:
        store = JournalStore()
        results = store.search(q, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal mencari jurnal: {exc}") from exc
    return {"query": q, "results": results}


@app.get("/settings")
def get_settings() -> Dict[str, Any]:
    return {"settings": {
        "default_provider": myth_store.get_setting("default_provider", _settings().default_provider),
        "default_model": myth_store.get_setting("default_model", _settings().default_model),
        "chart_theme": myth_store.get_setting("chart_theme", "dark"),
    }}


@app.put("/settings")
def put_setting(req: SettingRequest) -> Dict[str, Any]:
    if req.key not in {"default_provider", "default_model", "chart_theme"}:
        raise HTTPException(status_code=400, detail="Key pengaturan tidak dikenal.")
    if not myth_store.set_setting(req.key, req.value):
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia.")
    return {"ok": True}


@app.get("/reports/{report_id}/download")
def download_report(report_id: int, fmt: str = Query(default="pdf", pattern="^(pdf|docx|md)$")) -> FileResponse:
    row = myth_store.get_report(report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Laporan tidak ditemukan.")
    key = {"pdf": "pdf_path", "docx": "docx_path", "md": "md_path"}[fmt]
    path = Path(row.get(key) or "")
    if not path.is_absolute():
        from datalab import config as dl_config

        path = dl_config.abs_path(row.get(key) or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="File laporan tidak tersedia.")
    return FileResponse(path, filename=path.name)
