"""Endpoint dataset: upload, daftar, detail, hapus, grafik otomatis."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile

import myth_store
from datalab import charts as dl_charts
from datalab import config as dl_config
from datalab import data_utils
from research import lineage as research_lineage

from . import common
from .models import ChartRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/datasets")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    filename = file.filename or "dataset.csv"
    ext = Path(filename).suffix.lower()
    if ext not in common.ALLOWED_DATA_EXT:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung: {ext}")
    temp_path, sha256, _size = await common.save_upload_stream(file, myth_store.DATA_DIR)
    ds_id = sha256[:16]
    out_path = myth_store.DATA_DIR / f"{ds_id}_{common.safe_name(filename)}{ext}"
    try:
        temp_path.replace(out_path)
        common.validate_upload_magic(out_path, ext)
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


@router.get("/datasets")
def datasets() -> Dict[str, Any]:
    items = []
    for row in myth_store.list_datasets():
        items.append({
            "id": row["id"], "name": row["name"], "rows": row["rows"], "cols": row["cols"],
            "created_at": str(row.get("created_at") or ""),
        })
    return {"datasets": items}


@router.get("/datasets/{dataset_id}")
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


@router.delete("/datasets/{dataset_id}")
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
    myth_store.delete_dataset_runs(dataset_id)
    myth_store.delete_dataset_lineage(dataset_id)
    try:
        myth_store.delete_repro_manifests(dataset_id)
    except Exception:
        pass
    myth_store.delete_dataset(dataset_id)
    return {"deleted": True, "id": dataset_id}


@router.post("/datasets/{dataset_id}/charts")
def dataset_charts(dataset_id: str, req: Optional[ChartRequest] = None) -> Dict[str, Any]:
    row, df = common.load_dataset(dataset_id)
    theme = (req.theme if req and req.theme else myth_store.get_setting("chart_theme", "dark")) or "dark"
    if theme not in ("dark", "light"):
        raise HTTPException(status_code=400, detail="Tema grafik harus 'dark' atau 'light'.")
    try:
        items = dl_charts.generate_auto_charts(df, row["id"], theme=theme)
    except Exception as exc:
        logger.exception("Gagal membuat grafik")
        raise HTTPException(status_code=500, detail=f"Gagal membuat grafik: {exc}") from exc
    return {"charts": items, "theme": theme}
