"""Evaluasi model tersimpan pada data tambahan."""
from __future__ import annotations

import math
import uuid
import warnings
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from .. import agent
from .. import charts as charts_mod
from .. import config
from .. import diagnostics
from .. import forecasting
from .. import metrics as metrics_mod
from .. import problem_types
from .. import validation
from ..data_utils import detect_column_types, is_id_like
from ..ordinal import OrdinalCumulativeClassifier

from .data import _prepare_extra_features, _to_py
from .models import _predict_with_proba

def evaluate_additional_data(df_extra: pd.DataFrame, result: dict[str, Any]) -> dict[str, Any]:
    """Evaluasi model terbaik tersimpan pada data tambahan berlabel."""
    if df_extra is None or len(df_extra) == 0:
        raise ValueError("Data tambahan kosong.")
    metadata = result.get("model_metadata") or {}
    artifact = result.get("model_artifact")
    if not artifact:
        raise ValueError(
            "Model untuk hasil latih ini belum tersimpan. Latih ulang model Auto-ML sekali lagi, "
            "lalu jalankan evaluasi data tambahan."
        )
    model_path = config.abs_path(str(artifact))
    if not model_path.exists():
        raise ValueError("File model tersimpan tidak ditemukan. Latih ulang model Auto-ML.")
    try:
        pipe = joblib.load(model_path)
    except Exception as exc:
        raise ValueError(f"Gagal memuat model tersimpan: {type(exc).__name__}: {str(exc)[:160]}") from exc

    task = metrics_mod.normalize_task(str(metadata.get("task") or result.get("task") or "classification"))
    target = str(metadata.get("target") or result.get("target") or "")
    if not target:
        raise ValueError("Metadata target model tidak ditemukan; latih ulang model.")
    if target not in df_extra.columns:
        raise ValueError(
            f"Data tambahan wajib memiliki kolom target '{target}' agar akurasi dan metrik dapat dihitung."
        )

    n_uploaded = int(len(df_extra))
    notes: list[str] = []
    if task == "time_series_forecast":
        forecast_meta = metadata.get("forecast") or result.get("forecasting") or {}
        time_col = metadata.get("time_column") or forecast_meta.get("time_column")
        if not time_col:
            raise ValueError("Metadata kolom waktu model tidak ditemukan; latih ulang model.")
        horizon = int(forecast_meta.get("forecast_horizon") or 1)
        lags = forecast_meta.get("lags")
        X_extra, y_series, _times, extra_meta = forecasting.build_supervised(
            df_extra, target, str(time_col), horizon=horizon,
            lags=int(lags) if lags else None,
        )
        X_extra = _prepare_extra_features(pd.DataFrame(X_extra), metadata)
        y_eval: np.ndarray = y_series.to_numpy(dtype=float)
        notes.append(
            f"Peramalan dievaluasi pada {len(y_eval)} baris supervised dengan horizon {horizon} "
            f"dan {extra_meta.get('lags')} lag (baris awal dipakai sebagai histori)."
        )
    else:
        work = df_extra.copy()
        work = work.dropna(subset=[target])
        if task in ("classification", "ordinal_classification"):
            y_eval = work[target].astype(str).to_numpy()
        else:
            y_num = pd.to_numeric(work[target], errors="coerce")
            valid = y_num.notna().to_numpy()
            work = work.loc[valid].copy()
            y_eval = y_num.loc[valid].to_numpy(dtype=float)
        if len(work) == 0:
            raise ValueError("Tidak ada baris data tambahan dengan target valid untuk dievaluasi.")
        X_extra = _prepare_extra_features(work.reset_index(drop=True), metadata)

    y_eval = np.asarray(y_eval)
    pred, proba = _predict_with_proba(pipe, X_extra, task)
    pred_arr = np.asarray(pred)
    if task in ("classification", "ordinal_classification"):
        pred_arr = pred_arr.astype(str)
        y_eval = y_eval.astype(str)

    classes = [str(c) for c in (metadata.get("classes") or result.get("classes") or [])]
    metrics = metrics_mod.compute_metrics(
        task, y_eval, pred_arr, proba=proba, classes=classes or None,
        class_order=classes or None,
    )

    model_diag: dict[str, Any] | None = None
    if task in ("classification", "ordinal_classification"):
        observed = sorted(set(y_eval.tolist()) | set(pred_arr.tolist()))
        diag_classes = list(classes)
        for label in observed:
            if label not in diag_classes:
                diag_classes.append(label)
        unknown = [label for label in observed if label not in classes] if classes else []
        if unknown:
            notes.append("Kelas pada data tambahan belum pernah dilihat saat latih: " + ", ".join(unknown[:10]) + ".")
        model_diag = diagnostics.build_model_diagnostics(
            task=task, y_true=y_eval, y_pred=pred_arr, y_proba=proba,
            classes=diag_classes or None,
            class_order=diag_classes if task == "ordinal_classification" else None,
        )

    return _to_py({
        "target": target,
        "task": task,
        "task_label": problem_types.task_label(task),
        "model": str(metadata.get("best_model") or result.get("best_model") or ""),
        "n_rows_uploaded": n_uploaded,
        "n_rows_evaluated": int(len(y_eval)),
        "n_rows_dropped": int(max(0, n_uploaded - len(y_eval))),
        "metrics": metrics,
        "classes": classes,
        "per_class": model_diag.get("per_class") if model_diag else None,
        "confusion_matrix": model_diag.get("confusion_matrix") if model_diag else None,
        "adjacent_accuracy": model_diag.get("adjacent_accuracy") if model_diag else None,
        "probabilities": model_diag.get("probabilities") if model_diag else None,
        "warnings": model_diag.get("warnings", []) if model_diag else [],
        "notes": notes,
    })
