"""Endpoint Olah Data (refinery): jalankan pengolahan + hasil terakhir."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

import myth_store
from datalab import config as dl_config
from datalab import data_health as dl_data_health
from datalab import data_utils
from datalab import refinery as dl_refinery
from research import lineage as research_lineage
from research import reproducibility as research_repro

from . import common
from .models import RefineryRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/datasets/{dataset_id}/refinery")
def dataset_refinery(dataset_id: str, req: RefineryRequest) -> Dict[str, Any]:
    row, df = common.load_dataset(dataset_id)
    target = (req.target or "").strip() or None
    started_at = datetime.now(timezone.utc).isoformat()
    started_perf = time.perf_counter()
    dataset_version = common.lineage_version_for(row)
    requested_model = (req.model or dl_config.AI_MODEL) if req.use_ai else req.model
    applied_fixes: List[Dict[str, Any]] = []
    try:
        for item in req.fixes:
            df, description = dl_data_health.apply_fix(df, item.issue_id, item.fix_id)
            applied_fixes.append({
                "issue_id": item.issue_id, "fix_id": item.fix_id, "description": description,
            })
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
    try:
        result = dl_refinery.run_refinery(
            dataset=row, df=df, summary=data_utils.summarize_dataframe(df), target=target,
            model=requested_model, use_ai=req.use_ai, dataset_id=row["id"],
        )
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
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
    repro = common.save_run_manifest(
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
        result["dataset_version"] = common.lineage_version_public(derived_version)
    if run_id and (repro or derived_version):
        try:
            myth_store.update_refinery_run_results(int(run_id), result)
        except Exception:
            logger.warning("Gagal menyimpan info reproduksibilitas Olah Data", exc_info=True)
    common.log_lineage(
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


@router.get("/datasets/{dataset_id}/refinery/latest")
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
