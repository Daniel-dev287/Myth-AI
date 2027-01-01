"""Endpoint analisis dataset ramah pemula: kesehatan, analisis pola, pratinjau, perbaikan."""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

import myth_store
from datalab import config as dl_config
from datalab import data_health as dl_data_health
from datalab import data_utils
from datalab import dataset_analysis as dl_dataset_analysis
from research import lineage as research_lineage

from . import common
from .models import HealthFixRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/datasets/{dataset_id}/health")
def dataset_health(dataset_id: str) -> Dict[str, Any]:
    """Pemeriksaan kesehatan dataset untuk Data Lab ramah pemula."""
    row, df = common.load_dataset(dataset_id)
    report = dl_data_health.inspect_dataset(df, dataset_id=row["id"])
    report["name"] = row.get("name") or ""
    return report


@router.get("/datasets/{dataset_id}/analysis")
def dataset_analysis(dataset_id: str) -> Dict[str, Any]:
    """Analisis otomatis untuk Olah Data ramah pemula.

    Langkah 1 'Temukan Pola': keunikan per kolom, korelasi/pola antar kolom,
    masalah + saran perbaikan, serta rekomendasi target dan kolom waktu.
    """
    row, df = common.load_dataset(dataset_id)
    report = dl_dataset_analysis.analyze_dataset(df, dataset_id=row["id"])
    report["name"] = row.get("name") or ""
    return report


@router.post("/datasets/{dataset_id}/analysis/preview")
def dataset_analysis_preview(dataset_id: str, req: HealthFixRequest) -> Dict[str, Any]:
    """Pratinjau before/after perbaikan terpilih tanpa menyimpan apa pun."""
    row, df = common.load_dataset(dataset_id)
    fixes = [{"issue_id": f.issue_id, "fix_id": f.fix_id} for f in req.fixes]
    try:
        return dl_dataset_analysis.preview_transforms(df, fixes)
    except ValueError as exc:
        raise common.value_error_http(exc) from exc


@router.post("/datasets/{dataset_id}/health/fix")
def dataset_health_fix(dataset_id: str, req: HealthFixRequest) -> Dict[str, Any]:
    """Terapkan perbaikan kesehatan dataset yang dipilih pengguna.

    Hasil tersimpan sebagai file baru, row dataset diperbarui (upsert), dan
    didaftarkan sebagai versi lineage baru (change_type=data_health_fix).
    """
    row, df = common.load_dataset(dataset_id)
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
    common.log_lineage(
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
