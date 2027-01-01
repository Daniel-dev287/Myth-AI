"""Endpoint Auto-ML: rekomendasi, pelatihan, hasil terakhir, evaluasi data tambahan."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

import myth_store
from datalab import automl as dl_automl
from datalab import config as dl_config
from datalab import data_utils
from datalab import problem_types as dl_problem_types
from model_card import build_model_card

from . import common
from .models import AutoMLRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/datasets/{dataset_id}/automl/recommendation")
def dataset_automl_recommendation(
    dataset_id: str,
    target: str = Query(...),
    time_column: str | None = Query(None),
) -> Dict[str, Any]:
    _row, df = common.load_dataset(dataset_id)
    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="Target wajib diisi.")
    if target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Kolom target '{target}' tidak ditemukan.")
    try:
        rec = dl_problem_types.recommend_problem_type(df, target, (time_column or "").strip() or None)
    except ValueError as exc:
        raise common.value_error_http(exc) from exc
    rec["available_algorithms"] = {
        task: dl_automl.available_algorithms(task) for task in dl_problem_types.PROBLEM_TYPES
    }
    return rec


@router.post("/datasets/{dataset_id}/automl")
def dataset_automl(dataset_id: str, req: AutoMLRequest) -> Dict[str, Any]:
    row, df = common.load_dataset(dataset_id)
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
    dataset_version = common.lineage_version_for(row)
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
        raise common.value_error_http(exc) from exc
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
    repro = common.save_run_manifest(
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
        result["dataset_version"] = common.lineage_version_public(dataset_version)
    common.log_lineage(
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


@router.get("/datasets/{dataset_id}/automl/latest")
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


@router.post("/datasets/{dataset_id}/automl/evaluate")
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
    if ext not in common.ALLOWED_DATA_EXT:
        raise HTTPException(status_code=400, detail=f"Format file tidak didukung: {ext}")
    temp_path, _sha, _size = await common.save_upload_stream(file, dl_config.DATA_DIR / "extra")
    read_path = temp_path.with_name(temp_path.name + ext)
    try:
        temp_path.replace(read_path)
        common.validate_upload_magic(read_path, ext)
        try:
            extra_df = data_utils.read_dataframe(read_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal membaca data tambahan: {exc}") from exc
        try:
            evaluation = dl_automl.evaluate_additional_data(extra_df, result)
        except ValueError as exc:
            raise common.value_error_http(exc) from exc
        except Exception as exc:
            logger.exception("Evaluasi data tambahan gagal")
            raise HTTPException(status_code=500, detail=f"Evaluasi data tambahan gagal: {exc}") from exc
    finally:
        read_path.unlink(missing_ok=True)
        temp_path.unlink(missing_ok=True)
    evaluation["dataset_id"] = row["id"]
    evaluation["run_id_db"] = run.get("id")
    common.log_lineage(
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
