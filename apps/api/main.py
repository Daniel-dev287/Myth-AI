from __future__ import annotations

import hashlib
import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import config
import db_tools
import myth_store
from datalab import automl as dl_automl
from datalab import charts as dl_charts
from datalab import config as dl_config
from datalab import data_health as dl_data_health
from datalab import dataset_analysis as dl_dataset_analysis
from datalab import data_utils
from datalab import problem_types as dl_problem_types
from datalab import refinery as dl_refinery
from datalab import report as dl_report
from datalab import sandbox as dl_sandbox
from journal_rag import JournalStore
from model_card import build_model_card
from providers import PROVIDERS, get_provider, list_all_models
from research import lineage as research_lineage
from research import reproducibility as research_repro
from run_turn import run_turn
from tool_executor import ToolRegistry
from verification import build_verification

logger = logging.getLogger(__name__)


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

ALLOWED_DATA_EXT = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm"}
ALLOWED_JOURNAL_EXT = {".pdf", ".docx", ".txt", ".md"}
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _safe_name(name: str) -> str:
    stem = Path(name or "file").stem
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_") or "file"
    return stem[:80]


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


def _max_upload_bytes() -> int:
    return _settings().max_upload_mb * 1024 * 1024


def _validate_upload_magic(path: Path, ext: str) -> None:
    """Validasi awal format berdasarkan byte pembuka, bukan hanya ekstensi."""
    try:
        head = path.read_bytes()[:8192]
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"File tidak bisa dibaca: {exc}") from exc
    if ext in (".csv", ".tsv", ".txt", ".md"):
        if b"\x00" in head:
            raise HTTPException(status_code=400, detail=f"File {ext} berisi byte biner yang tidak valid.")
    elif ext == ".pdf":
        if not head.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="File PDF tidak valid (magic number tidak cocok).")
    elif ext in (".xlsx", ".xlsm", ".docx"):
        if not head.startswith(b"PK\x03\x04"):
            raise HTTPException(status_code=400, detail=f"File {ext} bukan container ZIP/Office yang valid.")


async def _save_upload_stream(file: UploadFile, directory: Path, max_bytes: Optional[int] = None) -> tuple[Path, str, int]:
    """Simpan upload secara streaming dan kembalikan (path sementara, sha256, ukuran)."""
    limit = max_bytes if max_bytes is not None else _max_upload_bytes()
    directory.mkdir(parents=True, exist_ok=True)
    temp_path = directory / f".upload-{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        with temp_path.open("wb") as out:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Ukuran file melebihi batas {_settings().max_upload_mb} MB.",
                    )
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="File kosong.")
        return temp_path, digest.hexdigest(), size
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


class ChatRequest(BaseModel):
    message: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    provider: str = "9router"
    model: str = ""
    conversation_id: Optional[int] = None
    dataset_id: Optional[str] = None


class SettingRequest(BaseModel):
    key: str
    value: Any


class ChartRequest(BaseModel):
    theme: Optional[str] = None


class AutoMLRequest(BaseModel):
    target: str
    task: str = "auto"
    test_size: float = 0.2
    random_state: int = 42
    algorithms: Optional[List[str]] = None
    use_ai: bool = False
    model: Optional[str] = None
    clean: bool = True
    validation_strategy: str = "cv"
    cv_folds: int = 5
    cv_repeats: int = 1
    val_size: float = 0.2
    time_column: Optional[str] = None
    forecast_horizon: int = 1
    class_order: Optional[List[str]] = None
    confidence_level: float = 0.95
    bootstrap_iterations: int = 300
    purge_gap: int = 0


class HealthFixItem(BaseModel):
    issue_id: str
    fix_id: str


class HealthFixRequest(BaseModel):
    fixes: List[HealthFixItem] = []


class RefineryRequest(BaseModel):
    target: Optional[str] = None
    use_ai: bool = False
    model: Optional[str] = None
    fixes: List[HealthFixItem] = []


class SandboxRequest(BaseModel):
    code: str


class ReportRequest(BaseModel):
    title: str = "Laporan Analisis Data"
    markdown: str
    figures: Optional[List[Dict[str, Any]]] = None


class ConversationRequest(BaseModel):
    title: Optional[str] = None


class ConversationUpdateRequest(BaseModel):
    title: str = ""


def _load_dataset(dataset_id: str):
    row = myth_store.get_dataset(str(dataset_id or "").strip())
    if not row:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' tidak ditemukan.")
    try:
        df = data_utils.read_dataframe(row["path"])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memuat dataset: {exc}") from exc
    return row, df


def _value_error_http(exc: ValueError) -> HTTPException:
    """Ubah ValueError menjadi HTTP 400; pesan umum dipetakan ke struktur ramah UI."""
    msg = str(exc)
    friendly = dl_data_health.friendly_error(msg)
    detail: Any = friendly if friendly else msg
    return HTTPException(status_code=400, detail=detail)


def _dataset_evidence(row: Dict[str, Any], df, summary: str = "") -> Dict[str, Any]:
    return {
        "dataset": row.get("name"),
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "profile": row.get("profile") or data_utils.profile_dataframe(df),
        "summary": summary or data_utils.summarize_dataframe(df, max_chars=8000),
    }


def _report_evidence(row: Dict[str, Any], df) -> Dict[str, Any]:
    evidence = _dataset_evidence(row, df)
    ml = myth_store.latest_ml_run(row["id"])
    if ml and ml.get("results"):
        evidence["ml"] = ml["results"]
    ref = myth_store.latest_refinery_run(row["id"])
    if ref and ref.get("results"):
        evidence["refinery"] = ref["results"]
    return evidence


def _lineage_version_for(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        version = research_lineage.ensure_initial_version(row)
        return version
    except Exception:
        logger.warning("Gagal menyiapkan versi dataset untuk lineage", exc_info=True)
        return None


def _lineage_version_public(version: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return research_lineage.public_version(version)


def _log_lineage(dataset_id: str, event_type: str, description: str, *,
                 params: Optional[Dict[str, Any]] = None, source_run_type: Optional[str] = None,
                 source_run_id: Optional[str] = None, rows_after: Optional[int] = None,
                 cols_after: Optional[int] = None) -> None:
    try:
        research_lineage.log_operation(
            dataset_id=dataset_id, event_type=event_type, description=description,
            params=params or {}, source_run_type=source_run_type, source_run_id=source_run_id,
            rows_after=rows_after, cols_after=cols_after,
        )
    except Exception:
        logger.warning("Gagal mencatat lineage (%s)", event_type, exc_info=True)


def _save_run_manifest(*, run_type: str, run_id: str, dataset_id: str,
                       dataset_version: Optional[Dict[str, Any]], config: Dict[str, Any],
                       metrics: Dict[str, Any], artifacts: List[Any],
                       started_at: Optional[str] = None, finished_at: Optional[str] = None,
                       duration_ms: Optional[float] = None,
                       extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    try:
        manifest, manifest_sha = research_repro.build_manifest(
            run_type=run_type, run_id=run_id, dataset_id=dataset_id,
            dataset_version=dataset_version, config=config, metrics=metrics,
            artifacts=artifacts, started_at=started_at, finished_at=finished_at,
            duration_ms=duration_ms, extra=extra,
        )
        saved = research_repro.save_manifest(
            run_type=run_type, run_id=run_id, dataset_id=dataset_id,
            dataset_version=dataset_version, manifest=manifest, manifest_sha256=manifest_sha,
        )
        if saved:
            saved["manifest_summary"] = {
                "schema_version": manifest.get("schema_version"),
                "created_at": manifest.get("created_at"),
                "run_type": run_type,
                "run_id": run_id,
                "dataset": manifest.get("dataset") or {},
                "config": manifest.get("config") or {},
                "metrics": manifest.get("metrics") or {},
                "artifacts": [
                    {"path": a.get("path"), "sha256": a.get("sha256"), "size": a.get("size")}
                    for a in (manifest.get("artifacts") or [])
                ],
            }
        return saved
    except Exception:
        logger.warning("Gagal membuat manifest reproduksibilitas", exc_info=True)
        return None


def _auto_figures(dataset_id: str, extra: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    figures: List[Dict[str, Any]] = []
    for fig in extra or []:
        if isinstance(fig, dict) and fig.get("path"):
            figures.append({"path": fig["path"], "title": fig.get("title") or "", "caption": fig.get("caption") or fig.get("title") or ""})
    ref = myth_store.latest_refinery_run(dataset_id)
    if ref and isinstance(ref.get("results"), dict):
        res = ref["results"]
        imp = res.get("importance") or {}
        if imp.get("chart"):
            figures.append({"path": imp["chart"], "title": "Feature Importance", "caption": f"Kontribusi fitur terhadap target '{res.get('target', '')}'."})
        for tok in res.get("tokenization") or []:
            if tok.get("chart"):
                figures.append({"path": tok["chart"], "title": f"Token Teratas: {tok.get('column')}", "caption": f"15 token paling sering pada kolom '{tok.get('column')}'."})
        for fig in (res.get("insight") or {}).get("figures") or []:
            if isinstance(fig, dict) and fig.get("path"):
                figures.append({"path": fig["path"], "title": fig.get("title") or "", "caption": fig.get("caption") or fig.get("title") or ""})
    ml = myth_store.latest_ml_run(dataset_id)
    if ml and isinstance(ml.get("results"), dict):
        for fig in ml["results"].get("charts") or []:
            if isinstance(fig, dict) and fig.get("path"):
                figures.append({"path": fig["path"], "title": fig.get("title") or "", "caption": fig.get("caption") or fig.get("title") or ""})
    return figures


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
    temp_path, sha256, _size = await _save_upload_stream(file, myth_store.DATA_DIR)
    ds_id = sha256[:16]
    out_path = myth_store.DATA_DIR / f"{ds_id}_{_safe_name(filename)}{ext}"
    try:
        temp_path.replace(out_path)
        _validate_upload_magic(out_path, ext)
        df = data_utils.read_dataframe(out_path)
        profile = data_utils.profile_dataframe(df)
        summary = data_utils.summarize_dataframe(df)
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=f"Gagal membaca data: {exc}") from exc
    ok = myth_store.save_dataset(
        id=ds_id, name=filename, path=str(out_path), sha256=sha256,
        rows=int(len(df)), cols=int(len(df.columns)), profile=profile,
    )
    if not ok:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk menyimpan metadata dataset.")
    dataset_version = None
    try:
        dataset_row = myth_store.get_dataset(ds_id)
        dataset_version = research_lineage.public_version(research_lineage.ensure_initial_version(dataset_row))
    except Exception:
        logger.warning("Gagal mencatat lineage upload dataset", exc_info=True)
    return {
        "id": ds_id, "name": filename, "rows": int(len(df)), "cols": int(len(df.columns)),
        "profile": profile, "summary": summary, "dataset_version": dataset_version,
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
    current_version = None
    try:
        current_version = research_lineage.public_version(research_lineage.get_current_version(dataset_id))
    except Exception:
        pass
    return {
        "id": row["id"], "name": row["name"], "rows": row["rows"], "cols": row["cols"],
        "profile": row.get("profile") or {}, "summary": summary,
        "columns": columns, "preview": preview, "dataset_version": current_version,
    }


@app.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    paths = {str(row.get("path") or "")}
    try:
        for version in myth_store.list_dataset_versions(dataset_id):
            version_path = dl_config.abs_path(str(version.get("file_path") or ""))
            paths.add(str(version_path))
        del_dir = dl_config.DATA_DIR / "versions" / dataset_id
        if del_dir.exists() and del_dir.is_dir():
            for p in del_dir.iterdir():
                paths.add(str(p))
    except Exception:
        pass
    for path in paths:
        if not path:
            continue
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass
    myth_store.delete_dataset_lineage(dataset_id)
    try:
        myth_store.delete_repro_manifests(dataset_id)
    except Exception:
        pass
    myth_store.delete_dataset(dataset_id)
    return {"deleted": True, "id": dataset_id}


@app.get("/datasets/{dataset_id}/health")
def dataset_health(dataset_id: str) -> Dict[str, Any]:
    """Pemeriksaan kesehatan dataset untuk Data Lab ramah pemula."""
    row, df = _load_dataset(dataset_id)
    report = dl_data_health.inspect_dataset(df, dataset_id=row["id"])
    report["name"] = row.get("name") or ""
    return report


@app.get("/datasets/{dataset_id}/analysis")
def dataset_analysis(dataset_id: str) -> Dict[str, Any]:
    """Analisis otomatis untuk Olah Data ramah pemula.

    Langkah 1 'Temukan Pola': keunikan per kolom, korelasi/pola antar kolom,
    masalah + saran perbaikan, serta rekomendasi target dan kolom waktu.
    """
    row, df = _load_dataset(dataset_id)
    report = dl_dataset_analysis.analyze_dataset(df, dataset_id=row["id"])
    report["name"] = row.get("name") or ""
    return report


@app.post("/datasets/{dataset_id}/analysis/preview")
def dataset_analysis_preview(dataset_id: str, req: HealthFixRequest) -> Dict[str, Any]:
    """Pratinjau before/after perbaikan terpilih tanpa menyimpan apa pun."""
    row, df = _load_dataset(dataset_id)
    fixes = [{"issue_id": f.issue_id, "fix_id": f.fix_id} for f in req.fixes]
    try:
        return dl_dataset_analysis.preview_transforms(df, fixes)
    except ValueError as exc:
        raise _value_error_http(exc) from exc


@app.post("/datasets/{dataset_id}/health/fix")
def dataset_health_fix(dataset_id: str, req: HealthFixRequest) -> Dict[str, Any]:
    """Terapkan perbaikan kesehatan dataset yang dipilih pengguna.

    Hasil tersimpan sebagai file baru, row dataset diperbarui (upsert), dan
    didaftarkan sebagai versi lineage baru (change_type=data_health_fix).
    """
    row, df = _load_dataset(dataset_id)
    applied: List[Dict[str, Any]] = []
    for item in req.fixes:
        issue_id = str(item.issue_id or "").strip()
        fix_id = str(item.fix_id or "").strip()
        if not issue_id or not fix_id:
            raise HTTPException(status_code=400, detail="issue_id dan fix_id wajib diisi.")
        try:
            df, description = dl_data_health.apply_fix(df, issue_id, fix_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        applied.append({"issue_id": issue_id, "fix_id": fix_id, "description": description})
    if not applied:
        raise HTTPException(status_code=400, detail="Pilih minimal satu perbaikan untuk diterapkan.")
    df = df.reset_index(drop=True)
    rows, cols = int(len(df)), int(len(df.columns))
    profile = data_utils.profile_dataframe(df)
    dl_config.ensure_dirs()
    out_path = dl_config.DATA_DIR / f"{row['id']}_health_{int(time.time())}.csv"
    df.to_csv(out_path, index=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    ok = myth_store.save_dataset(
        id=row["id"], name=row.get("name") or "dataset.csv", path=str(out_path), sha256=sha,
        rows=rows, cols=cols, profile=profile,
    )
    if not ok:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk menyimpan hasil perbaikan.")
    summary = "; ".join(a["description"] for a in applied)
    version = None
    try:
        version = research_lineage.public_version(research_lineage.register_derived_version(
            dataset_id=row["id"], source_file=out_path, change_type="data_health_fix",
            change_summary=f"Perbaikan otomatis data: {summary}",
            params={"fixes": applied}, source_run_type="data_health",
            rows=rows, cols=cols, profile=profile,
        ))
    except Exception:
        logger.warning("Gagal mendaftarkan versi hasil perbaikan data", exc_info=True)
    _log_lineage(
        row["id"], "data_health_fix", f"Perbaikan data otomatis: {summary}.",
        params={"fixes": applied}, source_run_type="data_health",
        rows_after=rows, cols_after=cols,
    )
    return {
        "applied": applied,
        "summary": summary,
        "rows": rows,
        "cols": cols,
        "profile": profile,
        "dataset_version": version,
        "remaining_report": dl_data_health.inspect_dataset(df, dataset_id=row["id"]),
    }


@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    settings = _settings()
    provider_name = (req.provider or myth_store.get_setting("default_provider", "") or settings.default_provider or "9router").strip().lower()
    if provider_name not in PROVIDERS:
        raise HTTPException(status_code=400, detail=f"Provider tidak dikenal: {provider_name}")
    model = (req.model or myth_store.get_setting("default_model", "") or settings.default_model or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="Model wajib diisi untuk provider ini.")
    user_text = (req.message or "").strip()
    if not user_text and req.messages:
        for item in reversed(req.messages):
            if item.get("role") == "user":
                user_text = str(item.get("content") or "").strip()
                break
    if not user_text:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    persist = req.conversation_id is not None
    cid = req.conversation_id or 1
    if persist and not myth_store.get_conversation(cid):
        created = db_tools.create_conversation(title=user_text[:80])
        if created:
            cid = created

    messages: List[Dict[str, Any]] = [{"role": "system", "content": config.load_system_prompt(settings)}]
    dataset_evidence: Optional[Dict[str, Any]] = None
    if req.dataset_id:
        row, df = _load_dataset(req.dataset_id)
        summary = data_utils.summarize_dataframe(df)
        dataset_evidence = {"dataset": row.get("name"), "rows": int(len(df)), "cols": int(len(df.columns)), "profile": row.get("profile"), "summary": summary}
        columns = ", ".join(map(str, df.columns[:60]))
        note = (
            "=== DATASET AKTIF ===\n"
            f"Dataset ID: {row['id']}\nNama: {row.get('name')}\nBaris: {len(df)}, Kolom: {len(df.columns)}\n"
            f"Kolom: {columns}\nPath file: {row.get('path')}\n"
            "Gunakan tool dataset yang relevan (dataset_profile, automl_train, refinery_run, run_python_sandbox, generate_report, "
            "analyze_data/query_data/plot_data/analyze_stats/analyze_pipeline) dan sebutkan dataset_id di argumen. "
            "Jangan mengarang angka; ambil dari hasil tool.\n\n"
            + summary[: settings.max_context_chars]
        )
        messages.append({"role": "system", "content": note})

    if req.messages:
        for item in req.messages[-settings.history_max_messages:]:
            if item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
    elif persist:
        history = db_tools.get_recent_messages_for_context(cid, limit=settings.history_max_messages)
        for item in history:
            if item.get("role") in ("user", "assistant") and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})

    before_turn = len(messages)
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

    evidence: Dict[str, Any] = {
        "tool_calls": [tc.get("result") for tc in result.task.tool_calls],
        "sources": result.task.sources,
    }
    if dataset_evidence:
        evidence["dataset"] = dataset_evidence
    try:
        journal_store = JournalStore()
    except Exception:
        journal_store = None
    try:
        evidence_snippets = myth_store.list_evidence_snippets(limit=200)
    except Exception:
        evidence_snippets = []
    verification = build_verification(
        result.final_content, evidence, result.task.sources,
        store=journal_store, snippets=evidence_snippets,
    )

    if persist:
        new_items = messages[before_turn:]
        final_idx = None
        for i, item in enumerate(new_items):
            if item.get("role") == "assistant" and (item.get("content") or "").strip() and not item.get("tool_calls"):
                final_idx = i
        saved_final = False
        for i, item in enumerate(new_items):
            role = item.get("role")
            if role == "user":
                db_tools.save_message(cid, "user", item.get("content") or "")
            elif role == "assistant":
                meta: Optional[Dict[str, Any]] = {"tool_calls": item.get("tool_calls")} if item.get("tool_calls") else None
                if i == final_idx:
                    meta = {**(meta or {}), "provider": provider_name, "model": model, "sources": result.task.sources,
                            "artifacts": result.task.artifacts, "verification": verification}
                    saved_final = True
                db_tools.save_message(cid, "assistant", item.get("content") or "", metadata=meta)
            elif role == "tool":
                tname = item.get("tool_name") or item.get("name") or "tool"
                db_tools.save_message(
                    cid, "tool", item.get("content") or "", tool_name=tname, tool_call_id=item.get("tool_call_id"),
                    metadata={"name": tname, "tool_name": tname, "tool_call_id": item.get("tool_call_id")},
                )
        if not saved_final and result.final_content:
            db_tools.save_message(
                cid, "assistant", result.final_content,
                metadata={"provider": provider_name, "model": model, "sources": result.task.sources,
                          "artifacts": result.task.artifacts, "verification": verification},
            )
        conv = myth_store.get_conversation(cid)
        if conv and not (conv.get("title") or "").strip():
            myth_store.update_conversation(cid, title=user_text[:80])
        else:
            myth_store.update_conversation(cid)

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
        "verification": verification,
    }


@app.post("/rag/journals")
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
    if ext not in ALLOWED_JOURNAL_EXT:
        raise HTTPException(status_code=400, detail=f"Format jurnal tidak didukung: {ext}")
    settings = _settings()
    uploads = Path(settings.journals_dir) / "uploads"
    temp_path, sha256, _size = await _save_upload_stream(file, uploads)
    digest = sha256[:10]
    saved = uploads / f"{digest}_{_safe_name(filename)}{ext}"
    try:
        temp_path.replace(saved)
        _validate_upload_magic(saved, ext)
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


@app.get("/rag/journals")
def journals(include_versions: bool = Query(default=False)) -> Dict[str, Any]:
    try:
        docs = JournalStore().list_documents(include_versions=include_versions)
    except Exception:
        docs = []
    return {"documents": docs}


@app.get("/rag/journals/{doc_id}")
def journal_detail(doc_id: str) -> Dict[str, Any]:
    store = JournalStore()
    detail = store.get_document(doc_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Jurnal tidak ditemukan.")
    return detail


@app.patch("/rag/journals/{doc_id}")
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


@app.delete("/rag/journals/{doc_id}")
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


@app.get("/rag/evidence")
def list_evidence(doc_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"snippets": myth_store.list_evidence_snippets(doc_id=doc_id)}


@app.post("/rag/evidence")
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


@app.delete("/rag/evidence/{snippet_id}")
def remove_evidence(snippet_id: int) -> Dict[str, Any]:
    if not myth_store.get_evidence_snippet(snippet_id):
        raise HTTPException(status_code=404, detail="Bukti tidak ditemukan.")
    myth_store.delete_evidence_snippet(snippet_id)
    return {"deleted": True, "id": snippet_id}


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


@app.post("/conversations")
def create_conversation(req: ConversationRequest | None = None) -> Dict[str, Any]:
    title = (req.title if req and req.title else "Percakapan baru").strip()[:120] or "Percakapan baru"
    new_id = db_tools.create_conversation(title=title)
    if not new_id:
        raise HTTPException(status_code=503, detail="MySQL tidak tersedia untuk membuat percakapan.")
    return myth_store.get_conversation(new_id) or {"id": new_id, "title": title}


@app.get("/conversations")
def conversations() -> Dict[str, Any]:
    return {"conversations": myth_store.list_conversations()}


@app.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: int, req: ConversationUpdateRequest) -> Dict[str, Any]:
    if not myth_store.get_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    title = (req.title or "").strip()[:120]
    if not title:
        raise HTTPException(status_code=400, detail="Judul percakapan tidak boleh kosong.")
    myth_store.update_conversation(conversation_id, title=title)
    return myth_store.get_conversation(conversation_id) or {"id": conversation_id, "title": title}

@app.get("/conversations/{conversation_id}/messages")
def conversation_detail(conversation_id: int) -> Dict[str, Any]:
    conv = myth_store.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    return {"conversation": conv, "messages": myth_store.conversation_messages(conversation_id)}


@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: int) -> Dict[str, Any]:
    if not myth_store.get_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Percakapan tidak ditemukan.")
    myth_store.delete_conversation(conversation_id)
    return {"deleted": True, "id": conversation_id}


@app.post("/datasets/{dataset_id}/charts")
def dataset_charts(dataset_id: str, req: Optional[ChartRequest] = None) -> Dict[str, Any]:
    row, df = _load_dataset(dataset_id)
    theme = (req.theme if req and req.theme else myth_store.get_setting("chart_theme", "dark")) or "dark"
    if theme not in ("dark", "light"):
        raise HTTPException(status_code=400, detail="Tema grafik harus 'dark' atau 'light'.")
    try:
        items = dl_charts.generate_auto_charts(df, row["id"], theme=theme)
    except Exception as exc:
        logger.exception("Gagal membuat grafik")
        raise HTTPException(status_code=500, detail=f"Gagal membuat grafik: {exc}") from exc
    return {"charts": items, "theme": theme}


@app.get("/datasets/{dataset_id}/automl/recommendation")
def dataset_automl_recommendation(
    dataset_id: str,
    target: str = Query(...),
    time_column: Optional[str] = Query(None),
) -> Dict[str, Any]:
    _row, df = _load_dataset(dataset_id)
    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="Target wajib diisi.")
    if target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Kolom target '{target}' tidak ditemukan.")
    try:
        rec = dl_problem_types.recommend_problem_type(df, target, (time_column or "").strip() or None)
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    rec["available_algorithms"] = {
        task: dl_automl.available_algorithms(task) for task in dl_problem_types.PROBLEM_TYPES
    }
    return rec

@app.post("/datasets/{dataset_id}/automl")
def dataset_automl(dataset_id: str, req: AutoMLRequest) -> Dict[str, Any]:
    row, df = _load_dataset(dataset_id)
    if not req.target.strip():
        raise HTTPException(status_code=400, detail="Target wajib diisi.")
    if not (0.05 <= req.test_size <= 0.5):
        raise HTTPException(status_code=400, detail="test_size harus antara 0.05 dan 0.5.")
    if not (0.05 <= req.val_size <= 0.5):
        raise HTTPException(status_code=400, detail="val_size harus antara 0.05 dan 0.5.")
    if req.validation_strategy not in ("cv", "holdout", "temporal", "temporal_holdout"):
        raise HTTPException(
            status_code=400,
            detail="validation_strategy harus 'cv', 'holdout', 'temporal', atau 'temporal_holdout'.",
        )
    if not (2 <= req.cv_folds <= 20):
        raise HTTPException(status_code=400, detail="cv_folds harus antara 2 dan 20.")
    if not (1 <= req.cv_repeats <= 10):
        raise HTTPException(status_code=400, detail="cv_repeats harus antara 1 dan 10.")
    if not (1 <= req.forecast_horizon <= 100):
        raise HTTPException(status_code=400, detail="forecast_horizon harus antara 1 dan 100.")
    if not (0.5 <= req.confidence_level < 1.0):
        raise HTTPException(status_code=400, detail="confidence_level harus antara 0.5 dan <1.")
    if not (0 <= req.bootstrap_iterations <= 2000):
        raise HTTPException(status_code=400, detail="bootstrap_iterations harus antara 0 dan 2000.")
    if req.purge_gap < 0:
        raise HTTPException(status_code=400, detail="purge_gap tidak boleh negatif.")
    started_at = datetime.now(timezone.utc).isoformat()
    started_perf = time.perf_counter()
    dataset_version = _lineage_version_for(row)
    requested_model = (req.model or dl_config.AI_MODEL) if req.use_ai else req.model
    try:
        result = dl_automl.run_automl(
            df, req.target.strip(), task=req.task, test_size=req.test_size, random_state=req.random_state,
            dataset_id=row["id"], algorithms=req.algorithms, use_ai=req.use_ai,
            model=requested_model,
            summary=data_utils.summarize_dataframe(df), clean=req.clean,
            validation_strategy=req.validation_strategy, cv_folds=req.cv_folds,
            cv_repeats=req.cv_repeats, val_size=req.val_size, time_column=req.time_column,
            forecast_horizon=req.forecast_horizon, class_order=req.class_order,
            confidence_level=req.confidence_level, bootstrap_iterations=req.bootstrap_iterations,
            purge_gap=req.purge_gap,
        )
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    except Exception as exc:
        logger.exception("Auto-ML gagal")
        raise HTTPException(status_code=500, detail=f"Auto-ML gagal: {exc}") from exc
    card = build_model_card(result)
    result["model_card"] = card
    run_id = myth_store.save_ml_run(dataset_id=row["id"], target=req.target.strip(), task=result.get("task", req.task), results=result)
    result["run_id_db"] = run_id
    finished_at = datetime.now(timezone.utc).isoformat()
    duration_ms = (time.perf_counter() - started_perf) * 1000.0
    effective_algorithms = list((result.get("models") or {}).keys()) or list(req.algorithms or [])
    manifest_config = {
        "target": req.target.strip(), "task": result.get("task", req.task),
        "test_size": req.test_size, "random_state": req.random_state,
        "algorithms": effective_algorithms, "clean": req.clean,
        "validation_strategy": req.validation_strategy, "cv_folds": req.cv_folds,
        "cv_repeats": req.cv_repeats, "val_size": req.val_size,
        "time_column": req.time_column, "forecast_horizon": req.forecast_horizon,
        "class_order": req.class_order, "confidence_level": req.confidence_level,
        "bootstrap_iterations": req.bootstrap_iterations, "purge_gap": req.purge_gap,
        "use_ai": req.use_ai, "model": requested_model or None,
    }
    manifest_artifacts = [result.get("model_artifact")] + [
        c.get("path") for c in (result.get("charts") or []) if isinstance(c, dict) and c.get("path")
    ]
    repro = _save_run_manifest(
        run_type="automl", run_id=str(run_id or uuid.uuid4().hex[:8]),
        dataset_id=row["id"], dataset_version=dataset_version,
        config=manifest_config, metrics=dict(result.get("best_metrics") or {}),
        artifacts=manifest_artifacts, started_at=started_at, finished_at=finished_at,
        duration_ms=duration_ms,
        extra={"best_model": result.get("best_model"), "task": result.get("task"),
               "n_rows": result.get("n_rows"), "n_features": result.get("n_features")},
    )
    if repro:
        result["reproducibility"] = repro
        if run_id:
            try:
                myth_store.update_ml_run_results(int(run_id), result)
            except Exception:
                logger.warning("Gagal menyimpan info reproduksibilitas Auto-ML", exc_info=True)
    if dataset_version:
        result["dataset_version"] = _lineage_version_public(dataset_version)
    _log_lineage(
        row["id"], "automl",
        f"Auto-ML {result.get('task_label') or result.get('task', '')}: model terbaik {result.get('best_model', '')}.",
        params={
            "target": req.target.strip(), "best_model": result.get("best_model"),
            "task": result.get("task"), "random_state": req.random_state,
            "test_size": req.test_size, "algorithms": effective_algorithms,
        },
        source_run_type="automl", source_run_id=str(run_id or ""),
        rows_after=int(result.get("n_rows") or len(df)), cols_after=int(len(df.columns)),
    )
    return result


@app.get("/datasets/{dataset_id}/automl/latest")
def dataset_automl_latest(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    run = myth_store.latest_ml_run(row["id"])
    if not run:
        return {"result": None}
    result = run.get("results") or {}
    if "model_card" not in result:
        result["model_card"] = build_model_card(result)
    manifest = None
    try:
        manifest = myth_store.latest_repro_manifest("automl", str(run.get("id")))
    except Exception:
        manifest = None
    payload: Dict[str, Any] = {
        "run_id": run.get("id"), "target": run.get("target"), "task": run.get("task"),
        "created_at": str(run.get("created_at") or ""), "result": result,
    }
    if result.get("reproducibility"):
        payload["reproducibility"] = result.get("reproducibility")
    elif manifest:
        payload["reproducibility"] = {
            "manifest_id": manifest.get("id"),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "replay_supported": True,
        }
    else:
        payload["reproducibility"] = {
            "manifest_id": None, "legacy": True, "replay_supported": False,
            "note": "Run lama belum memiliki manifest reproduksibilitas. Latih ulang untuk membuat manifest.",
        }
    return payload


@app.post("/datasets/{dataset_id}/automl/evaluate")
async def dataset_automl_evaluate(dataset_id: str, file: UploadFile = File(...)) -> Dict[str, Any]:
    row = myth_store.get_dataset(str(dataset_id or "").strip())
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    run = myth_store.latest_ml_run(row["id"])
    if not run or not isinstance(run.get("results"), dict):
        raise HTTPException(status_code=400, detail="Belum ada hasil Auto-ML. Latih model terlebih dahulu.")
    result = run["results"]
    filename = file.filename or "data_tambahan.csv"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_DATA_EXT:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung: {ext}")
    temp_path, _sha, _size = await _save_upload_stream(file, dl_config.DATA_DIR / "extra")
    read_path = temp_path.with_name(temp_path.name + ext)
    try:
        temp_path.replace(read_path)
        _validate_upload_magic(read_path, ext)
        try:
            extra_df = data_utils.read_dataframe(read_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal membaca data tambahan: {exc}") from exc
        try:
            evaluation = dl_automl.evaluate_additional_data(extra_df, result)
        except ValueError as exc:
            raise _value_error_http(exc) from exc
        except Exception as exc:
            logger.exception("Evaluasi data tambahan gagal")
            raise HTTPException(status_code=500, detail=f"Evaluasi data tambahan gagal: {exc}") from exc
    finally:
        read_path.unlink(missing_ok=True)
        temp_path.unlink(missing_ok=True)
    evaluation["dataset_id"] = row["id"]
    evaluation["run_id_db"] = run.get("id")
    _log_lineage(
        row["id"], "evaluate",
        f"Evaluasi data tambahan ({evaluation.get('n_rows_evaluated', 0)} baris) pada model tersimpan.",
        params={
            "filename": filename, "n_rows_uploaded": evaluation.get("n_rows_uploaded"),
            "n_rows_evaluated": evaluation.get("n_rows_evaluated"),
            "metrics": evaluation.get("metrics") or {},
        },
        source_run_type="evaluate", source_run_id=str(run.get("id") or ""),
    )
    return evaluation


@app.post("/datasets/{dataset_id}/refinery")
def dataset_refinery(dataset_id: str, req: RefineryRequest) -> Dict[str, Any]:
    row, df = _load_dataset(dataset_id)
    target = (req.target or "").strip() or None
    started_at = datetime.now(timezone.utc).isoformat()
    started_perf = time.perf_counter()
    dataset_version = _lineage_version_for(row)
    requested_model = (req.model or dl_config.AI_MODEL) if req.use_ai else req.model
    applied_fixes: List[Dict[str, Any]] = []
    try:
        for item in req.fixes:
            df, description = dl_data_health.apply_fix(df, item.issue_id, item.fix_id)
            applied_fixes.append({
                "issue_id": item.issue_id, "fix_id": item.fix_id, "description": description,
            })
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    try:
        result = dl_refinery.run_refinery(
            dataset=row, df=df, summary=data_utils.summarize_dataframe(df), target=target,
            model=requested_model, use_ai=req.use_ai, dataset_id=row["id"],
        )
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    except Exception as exc:
        logger.exception("Olah Data gagal")
        raise HTTPException(status_code=500, detail=f"Olah Data gagal: {exc}") from exc
    if applied_fixes:
        result["applied_fixes"] = applied_fixes
    run_id = myth_store.save_refinery_run(dataset_id=row["id"], target=result.get("target", ""), results=result)
    result["run_id_db"] = run_id
    finished_at = datetime.now(timezone.utc).isoformat()
    duration_ms = (time.perf_counter() - started_perf) * 1000.0
    manifest_config = {
        "target": result.get("target"), "requested_target": target,
        "use_ai": req.use_ai, "model": requested_model or None,
        "dataset_name": row.get("name") or "",
        "fixes": applied_fixes,
    }
    charts = []
    imp = result.get("importance") or {}
    if isinstance(imp, dict) and imp.get("chart"):
        charts.append(imp["chart"])
    for tok in result.get("tokenization") or []:
        if isinstance(tok, dict) and tok.get("chart"):
            charts.append(tok["chart"])
    repro = _save_run_manifest(
        run_type="refinery", run_id=str(run_id or uuid.uuid4().hex[:8]),
        dataset_id=row["id"], dataset_version=dataset_version,
        config=manifest_config, metrics=research_repro.refinery_metrics(result),
        artifacts=[result.get("cleaned_csv")] + charts,
        started_at=started_at, finished_at=finished_at, duration_ms=duration_ms,
        extra={"target_source": result.get("target_source"), "task": result.get("task")},
    )
    derived_version = None
    cleaned_csv = result.get("cleaned_csv")
    if cleaned_csv:
        try:
            derived_version = research_lineage.register_derived_version(
                dataset_id=row["id"], source_file=str(cleaned_csv),
                change_type="refinery",
                change_summary=(
                    f"Olah Data: pembersihan/enrichment, target '{result.get('target', '')}'."
                ),
                params={
                    "target": result.get("target"), "target_source": result.get("target_source"),
                    "cleaning": result.get("cleaning") or {}, "use_ai": req.use_ai,
                    "run_id": run_id, "fixes": applied_fixes,
                },
                source_run_type="refinery", source_run_id=str(run_id or ""),
            )
        except Exception:
            logger.warning("Gagal mendaftarkan versi hasil refinery", exc_info=True)
    if repro:
        result["reproducibility"] = repro
    if derived_version:
        result["dataset_version"] = _lineage_version_public(derived_version)
    if run_id and (repro or derived_version):
        try:
            myth_store.update_refinery_run_results(int(run_id), result)
        except Exception:
            logger.warning("Gagal menyimpan info reproduksibilitas Olah Data", exc_info=True)
    _log_lineage(
        row["id"], "refinery",
        f"Olah Data selesai; target analisis '{result.get('target', '')}'.",
        params={
            "target": result.get("target"), "target_source": result.get("target_source"),
            "cleaning": result.get("cleaning") or {}, "use_ai": req.use_ai,
        },
        source_run_type="refinery", source_run_id=str(run_id or ""),
        rows_after=int((result.get("cleaning") or {}).get("rows_after") or len(df)),
        cols_after=int((result.get("cleaning") or {}).get("cols_after") or len(df.columns)),
    )
    return result


@app.get("/datasets/{dataset_id}/refinery/latest")
def dataset_refinery_latest(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    run = myth_store.latest_refinery_run(row["id"])
    if not run:
        return {"result": None}
    result = run.get("results") or {}
    payload: Dict[str, Any] = {
        "run_id": run.get("id"), "target": run.get("target"),
        "created_at": str(run.get("created_at") or ""), "result": result,
    }
    manifest = None
    try:
        manifest = myth_store.latest_repro_manifest("refinery", str(run.get("id")))
    except Exception:
        manifest = None
    if result.get("reproducibility"):
        payload["reproducibility"] = result.get("reproducibility")
    elif manifest:
        payload["reproducibility"] = {
            "manifest_id": manifest.get("id"),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "replay_supported": True,
        }
    else:
        payload["reproducibility"] = {
            "manifest_id": None, "legacy": True, "replay_supported": False,
            "note": "Run lama belum memiliki manifest reproduksibilitas. Jalankan ulang Olah Data untuk membuat manifest.",
        }
    return payload


@app.post("/datasets/{dataset_id}/sandbox")
def dataset_sandbox(dataset_id: str, req: SandboxRequest) -> Dict[str, Any]:
    row, df = _load_dataset(dataset_id)
    if not req.code.strip():
        raise HTTPException(status_code=400, detail="Kode tidak boleh kosong.")
    try:
        res = dl_sandbox.run_python(req.code, row, df)
    except dl_sandbox.SandboxUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sandbox gagal: {exc}") from exc
    code_sha = hashlib.sha256(req.code.encode("utf-8")).hexdigest()
    _log_lineage(
        row["id"], "sandbox",
        f"Eksekusi sandbox Python {'berhasil' if res.ok else 'gagal'}.",
        params={
            "code_sha256": code_sha, "ok": res.ok,
            "elapsed": res.elapsed, "n_figures": len(res.figures or []),
        },
        source_run_type="sandbox",
    )
    return {"ok": res.ok, "stdout": res.stdout, "error": res.error, "figures": res.figures, "elapsed": res.elapsed}


@app.post("/datasets/{dataset_id}/reports")
def create_report(dataset_id: str, req: ReportRequest) -> Dict[str, Any]:
    row, df = _load_dataset(dataset_id)
    figures = _auto_figures(row["id"], req.figures)
    try:
        result = dl_report.build_report(
            markdown_text=req.markdown, title=req.title or "Laporan Analisis Data",
            dataset_name=row.get("name", "dataset"), figures=figures, dataset_id=row["id"],
        )
    except ValueError as exc:
        raise _value_error_http(exc) from exc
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
        result["markdown"], _report_evidence(row, df),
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
    _log_lineage(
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


@app.get("/reports")
def reports(dataset_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    items = myth_store.list_reports(dataset_id=dataset_id)
    for item in items:
        row = myth_store.get_dataset(item["dataset_id"])
        item["dataset_name"] = row.get("name") if row else ""
    return {"reports": items}


@app.get("/datasets/{dataset_id}/reports")
def dataset_reports(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    items = myth_store.list_reports(dataset_id=row["id"])
    for item in items:
        item["dataset_name"] = row.get("name")
    return {"reports": items}


@app.get("/reports/{report_id}")
def report_detail(report_id: int) -> Dict[str, Any]:
    row = myth_store.get_report(report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Laporan tidak ditemukan.")
    ds = myth_store.get_dataset(row["dataset_id"])
    row["dataset_name"] = ds.get("name") if ds else ""
    return row


@app.delete("/reports/{report_id}")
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


@app.post("/research/verify")
def research_verify(req: Dict[str, Any]) -> Dict[str, Any]:
    text = str(req.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks yang diverifikasi tidak boleh kosong.")
    evidence: Dict[str, Any] = {}
    dataset_id = str(req.get("dataset_id") or "").strip()
    if dataset_id:
        row, df = _load_dataset(dataset_id)
        evidence = _report_evidence(row, df)
    try:
        store = JournalStore()
    except Exception:
        store = None
    try:
        snippets = myth_store.list_evidence_snippets(limit=300)
    except Exception:
        snippets = []
    return build_verification(text, evidence, [], store=store, snippets=snippets)


@app.get("/research/claims")
def research_claims(source_type: Optional[str] = Query(default=None),
                    source_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"claims": myth_store.list_claims(source_type=source_type, source_id=source_id)}


@app.post("/research/claims")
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


@app.post("/research/claims/{claim_id}/evidence")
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


@app.delete("/research/claims/{claim_id}")
def research_delete_claim(claim_id: int) -> Dict[str, Any]:
    if not myth_store.get_claim(claim_id):
        raise HTTPException(status_code=404, detail="Klaim tidak ditemukan.")
    myth_store.delete_claim(claim_id)
    return {"deleted": True, "id": claim_id}


@app.get("/datasets/{dataset_id}/versions")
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


@app.post("/datasets/{dataset_id}/versions/{version_id}/restore")
def restore_dataset_version(dataset_id: str, version_id: int) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    try:
        restored = research_lineage.restore_version(dataset_id, version_id)
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    if not restored:
        raise HTTPException(status_code=404, detail="Versi dataset tidak ditemukan.")
    lineage = research_lineage.lineage_payload(dataset_id)
    return {
        "restored": True,
        "dataset_id": dataset_id,
        "current_version": lineage.get("current_version") if lineage else research_lineage.public_version(restored),
        "lineage": lineage,
    }


@app.get("/datasets/{dataset_id}/lineage")
def dataset_lineage(dataset_id: str) -> Dict[str, Any]:
    row = myth_store.get_dataset(dataset_id)
    if not row:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    payload = research_lineage.lineage_payload(dataset_id)
    if not payload:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    return payload


@app.get("/research/manifests")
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


@app.get("/research/manifests/{manifest_id}")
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


@app.post("/research/manifests/{manifest_id}/verify")
def research_manifest_verify(manifest_id: int) -> Dict[str, Any]:
    record = myth_store.get_repro_manifest(manifest_id)
    if not record:
        raise HTTPException(status_code=404, detail="Manifest tidak ditemukan.")
    return research_repro.verify_manifest(record)


@app.post("/research/manifests/{manifest_id}/replay")
def research_manifest_replay(manifest_id: int) -> Dict[str, Any]:
    record = myth_store.get_repro_manifest(manifest_id)
    if not record:
        raise HTTPException(status_code=404, detail="Manifest tidak ditemukan.")
    try:
        return research_repro.replay_manifest(record)
    except ValueError as exc:
        raise _value_error_http(exc) from exc
    except Exception as exc:
        logger.exception("Replay manifest gagal")
        raise HTTPException(status_code=500, detail=f"Replay gagal: {exc}") from exc


@app.get("/artifacts/{path:path}")
def get_artifact(path: str) -> FileResponse:
    base = dl_config.ARTIFACTS_DIR.resolve()
    target = (base / path).resolve()
    if base != target and base not in target.parents:
        raise HTTPException(status_code=404, detail="Artefak tidak ditemukan.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Artefak tidak ditemukan.")
    return FileResponse(target)
