"""Helper bersama untuk router: upload aman, akses dataset, lineage, manifest."""
from __future__ import annotations

import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, UploadFile

import config
import myth_store
from datalab import config as dl_config
from datalab import data_health as dl_data_health
from datalab import data_utils
from research import lineage as research_lineage
from research import reproducibility as research_repro

logger = logging.getLogger(__name__)

ALLOWED_DATA_EXT = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm"}
ALLOWED_JOURNAL_EXT = {".pdf", ".docx", ".txt", ".md"}
UPLOAD_CHUNK_SIZE = 1024 * 1024


def settings():
    return config.get_settings()


def runtime_main():
    """Ambil modul ``main`` saat runtime.

    Endpoint yang di-monkeypatch di tes (provider, run_turn, daftar model) harus
    selalu membaca atribut terbaru dari ``main``, bukan salinan lokal.
    """
    import main as main_module

    return main_module


def safe_name(name: str) -> str:
    stem = Path(name or "file").stem
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_") or "file"
    return stem[:80]


def max_upload_bytes() -> int:
    return settings().max_upload_mb * 1024 * 1024


def validate_upload_magic(path: Path, ext: str) -> None:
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


async def save_upload_stream(file: UploadFile, directory: Path, max_bytes: Optional[int] = None) -> tuple[Path, str, int]:
    """Simpan upload secara streaming dan kembalikan (path sementara, sha256, ukuran)."""
    limit = max_bytes if max_bytes is not None else max_upload_bytes()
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
                        detail=f"Ukuran file melebihi batas {settings().max_upload_mb} MB.",
                    )
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="File kosong.")
        return temp_path, digest.hexdigest(), size
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def load_dataset(dataset_id: str):
    row = myth_store.get_dataset(str(dataset_id or "").strip())
    if not row:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' tidak ditemukan.")
    try:
        df = data_utils.read_dataframe(row["path"])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memuat dataset: {exc}") from exc
    return row, df


def value_error_http(exc: ValueError) -> HTTPException:
    """Ubah ValueError menjadi HTTP 400; pesan umum dipetakan ke struktur ramah UI."""
    msg = str(exc)
    friendly = dl_data_health.friendly_error(msg)
    detail: Any = friendly if friendly else msg
    return HTTPException(status_code=400, detail=detail)


def dataset_evidence(row: Dict[str, Any], df, summary: str = "") -> Dict[str, Any]:
    return {
        "dataset": row.get("name"),
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "profile": row.get("profile") or data_utils.profile_dataframe(df),
        "summary": summary or data_utils.summarize_dataframe(df, max_chars=8000),
    }


def report_evidence(row: Dict[str, Any], df) -> Dict[str, Any]:
    evidence = dataset_evidence(row, df)
    ml = myth_store.latest_ml_run(row["id"])
    if ml and ml.get("results"):
        evidence["ml"] = ml["results"]
    ref = myth_store.latest_refinery_run(row["id"])
    if ref and ref.get("results"):
        evidence["refinery"] = ref["results"]
    return evidence


def lineage_version_for(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        version = research_lineage.ensure_initial_version(row)
        return version
    except Exception:
        logger.warning("Gagal menyiapkan versi dataset untuk lineage", exc_info=True)
        return None


def lineage_version_public(version: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return research_lineage.public_version(version)


def log_lineage(dataset_id: str, event_type: str, description: str, *,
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


def save_run_manifest(*, run_type: str, run_id: str, dataset_id: str,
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


def auto_figures(dataset_id: str, extra: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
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


# Dipakai untuk memastikan import tetap tersedia bila modul butuh dl_config/lineage.
__all__ = [
    "ALLOWED_DATA_EXT", "ALLOWED_JOURNAL_EXT", "UPLOAD_CHUNK_SIZE",
    "settings", "runtime_main", "safe_name", "max_upload_bytes",
    "validate_upload_magic", "save_upload_stream", "load_dataset",
    "value_error_http", "dataset_evidence", "report_evidence",
    "lineage_version_for", "lineage_version_public", "log_lineage",
    "save_run_manifest", "auto_figures", "dl_config", "research_lineage",
    "research_repro", "myth_store", "data_utils", "dl_data_health",
]
