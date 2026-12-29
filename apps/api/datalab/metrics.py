"""Metrik evaluasi per jenis masalah dan aturan arah optimasi."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_poisson_deviance,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    roc_auc_score,
)

PRIMARY_METRICS: dict[str, tuple[str, bool]] = {
    "classification": ("f1_macro", True),
    "regression": ("r2", True),
    "ordinal_classification": ("qwk", True),
    "count_prediction": ("rmse", False),
    "time_series_forecast": ("rmse", False),
}

TASK_ALIASES = {
    "ordinal": "ordinal_classification",
    "count": "count_prediction",
    "forecast": "time_series_forecast",
    "time_series": "time_series_forecast",
}


def normalize_task(task: str) -> str:
    key = str(task or "").strip().lower()
    return TASK_ALIASES.get(key, key)


def primary_metric(task: str) -> tuple[str, bool]:
    return PRIMARY_METRICS.get(normalize_task(task), ("r2", True))


def metric_direction_label(higher_is_better: bool) -> str:
    return "lebih tinggi lebih baik" if higher_is_better else "lebih rendah lebih baik"


def _r(value: Any, digits: int = 4) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return round(val, digits)


def quadratic_weighted_kappa(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, n_classes: int) -> float:
    n = max(int(n_classes), 1)
    if n <= 1:
        return 1.0
    labels = list(range(n))
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=labels)
    total = float(cm.sum())
    if total <= 0:
        return 0.0
    weights = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            weights[i, j] = ((i - j) ** 2) / ((n - 1) ** 2)
    hist_true = cm.sum(axis=1).astype(float)
    hist_pred = cm.sum(axis=0).astype(float)
    expected = np.outer(hist_true, hist_pred) / total
    denom = float(np.sum(expected * weights))
    if denom <= 1e-12:
        return 1.0 if float(np.sum(cm * weights)) <= 1e-12 else 0.0
    return float(1.0 - float(np.sum(cm * weights)) / denom)


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    classes: list[str] | None,
) -> dict[str, float | None]:
    yt = np.asarray(y_true).astype(str)
    yp = np.asarray(y_pred).astype(str)
    metrics: dict[str, float | None] = {
        "accuracy": _r(accuracy_score(yt, yp)),
        "f1_macro": _r(f1_score(yt, yp, average="macro", zero_division=0)),
        "f1_weighted": _r(f1_score(yt, yp, average="weighted", zero_division=0)),
        "precision_macro": _r(precision_score(yt, yp, average="macro", zero_division=0)),
        "recall_macro": _r(recall_score(yt, yp, average="macro", zero_division=0)),
    }
    if proba is not None and classes and len(classes) == 2:
        try:
            p = np.asarray(proba, dtype=float)
            y_bin = (yt == str(classes[1])).astype(int)
            if len(np.unique(y_bin)) == 2:
                metrics["roc_auc"] = _r(roc_auc_score(y_bin, p))
        except Exception:
            pass
    return metrics


def _regression_metrics(y_true: Any, y_pred: Any, *, include_mape: bool = False) -> dict[str, float | None]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    metrics: dict[str, float | None] = {
        "r2": _r(r2_score(yt, yp)) if len(yt) >= 2 else None,
        "rmse": _r(root_mean_squared_error(yt, yp)),
        "mae": _r(mean_absolute_error(yt, yp)),
    }
    nonzero = yt != 0
    if include_mape or nonzero.all():
        if nonzero.sum() > 0:
            metrics["mape_pct"] = _r(
                float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0), 2
            )
        else:
            metrics["mape_pct"] = None
    return metrics


def _count_metrics(y_true: Any, y_pred: Any) -> dict[str, float | None]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    metrics = _regression_metrics(yt, yp)
    try:
        metrics["poisson_deviance"] = _r(mean_poisson_deviance(yt, np.clip(yp, 1e-9, None)))
    except Exception:
        metrics["poisson_deviance"] = None
    return metrics


def _ordinal_metrics(
    y_true: Any,
    y_pred: Any,
    class_order: list[str] | None,
) -> dict[str, float | None]:
    order = [str(c) for c in (class_order or sorted({str(v) for v in list(y_true) + list(y_pred)}))]
    index = {c: i for i, c in enumerate(order)}
    yt = np.asarray(y_true).astype(str)
    yp = np.asarray(y_pred).astype(str)
    ti = np.array([index.get(v, 0) for v in yt], dtype=float)
    pi = np.array([index.get(v, 0) for v in yp], dtype=float)
    valid = np.array([v in index for v in yt]) & np.array([v in index for v in yp])
    metrics: dict[str, float | None] = {
        "accuracy": _r(accuracy_score(yt, yp)),
        "mae": _r(mean_absolute_error(ti[valid], pi[valid])) if valid.any() else None,
        "qwk": _r(quadratic_weighted_kappa(ti[valid].astype(int), pi[valid].astype(int), len(order))) if valid.any() else None,
    }
    return metrics


def compute_metrics(
    task: str,
    y_true: Any,
    y_pred: Any,
    *,
    proba: np.ndarray | None = None,
    classes: list[str] | None = None,
    class_order: list[str] | None = None,
) -> dict[str, float | None]:
    task = normalize_task(task)
    if task == "classification":
        return _classification_metrics(np.asarray(y_true), np.asarray(y_pred), proba, classes)
    if task == "ordinal_classification":
        return _ordinal_metrics(y_true, y_pred, class_order or classes)
    if task == "count_prediction":
        return _count_metrics(y_true, y_pred)
    if task == "time_series_forecast":
        return _regression_metrics(y_true, y_pred, include_mape=True)
    return _regression_metrics(y_true, y_pred, include_mape=False)
