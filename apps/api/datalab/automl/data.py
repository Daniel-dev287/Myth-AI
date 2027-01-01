"""Pembersihan data, deteksi tugas, preprocessor, dan konteks AI Auto-ML."""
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

MAX_ROWS = 20_000


def _to_py(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def detect_task(y: pd.Series) -> str:
    """Heuristik lama dipertahankan untuk kompatibilitas; gunakan problem_types."""
    if pd.api.types.is_numeric_dtype(y):
        nunique = int(y.nunique())
        if nunique > 15:
            return "regression"
        if pd.api.types.is_float_dtype(y) and nunique > 10:
            return "regression"
    return "classification"


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Tidak diketahui")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=40, sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def clean_data(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    notes: list[str] = []
    info: dict[str, Any] = {
        "rows_original": int(len(df)),
        "duplicates_removed": 0,
        "rows_target_missing_removed": 0,
        "rows_missing_removed": 0,
        "rows_invalid_target_removed": 0,
        "rows_remaining": 0,
        "missing_strategy": "hapus baris dengan nilai kosong (dropna) + hapus duplikat",
        "fallback_impute": False,
    }
    if len(df) == 0:
        raise ValueError("Dataset kosong.")

    work = df.drop_duplicates()
    info["duplicates_removed"] = int(len(df) - len(work))
    if info["duplicates_removed"]:
        notes.append(f"Data dibersihkan: {info['duplicates_removed']} baris duplikat dihapus otomatis.")

    before = len(work)
    work = work.dropna(subset=[target])
    info["rows_target_missing_removed"] = int(before - len(work))
    if info["rows_target_missing_removed"]:
        notes.append(f"{info['rows_target_missing_removed']} baris dengan target kosong dihapus.")

    before = len(work)
    complete = work.dropna()
    dropped = int(before - len(complete))
    if len(complete) >= 20:
        work = complete
        info["rows_missing_removed"] = dropped
        if dropped:
            notes.append(
                f"Data dibersihkan: {dropped} baris yang mengandung nilai kosong/NaN dihapus otomatis "
                "sebelum training."
            )
    else:
        info["missing_strategy"] = "imputasi otomatis (median untuk numerik, 'Tidak diketahui' untuk kategori)"
        info["fallback_impute"] = True
        notes.append(
            f"Terlalu banyak nilai kosong (hanya {len(complete)} baris lengkap). Baris tidak dihapus; "
            "nilai kosong diimputasi otomatis saat training."
        )

    work = work.reset_index(drop=True)
    info["rows_remaining"] = int(len(work))
    if info["rows_remaining"] < 20:
        raise ValueError(
            f"Butuh minimal 20 baris bersih untuk Auto-ML (tersisa {info['rows_remaining']} setelah "
            f"{info['duplicates_removed']} duplikat dan {info['rows_target_missing_removed']} target kosong dihapus)."
        )
    return work, info, notes


def _context_for_ai(df: pd.DataFrame, target: str, task: str, cleaning: dict[str, Any]) -> str:
    lines = [
        f"{cleaning.get('rows_remaining', len(df))} baris bersih x {df.shape[1]} kolom.",
        f"Duplikat dihapus: {cleaning.get('duplicates_removed', 0)} | baris NaN dihapus: {cleaning.get('rows_missing_removed', 0)}.",
        f"Jenis masalah: {problem_types.task_label(task)} ({task}).",
    ]
    for col in list(df.columns)[:30]:
        s = df[col]
        lines.append(f"- {col}: {s.dtype}, unik={int(s.nunique(dropna=True))}, kosong={int(s.isna().sum())}")
    y = df[target]
    if task in ("classification", "ordinal_classification"):
        vc = y.astype(str).value_counts().head(12)
        lines.append("Distribusi kelas target: " + ", ".join(f"{k}={int(v)}" for k, v in vc.items()))
    else:
        yn = pd.to_numeric(y, errors="coerce")
        lines.append(f"Target numerik: min={yn.min():.3f}, median={yn.median():.3f}, max={yn.max():.3f}.")
    return "\n".join(lines)


def _quick_summary(df: pd.DataFrame) -> str:
    head = df.head(3).to_string(index=False, max_colwidth=30)
    return (
        f"Bentuk data: {df.shape[0]:,} baris x {df.shape[1]} kolom.\n"
        f"Kolom: {', '.join(map(str, df.columns[:40]))}\n"
        f"Contoh 3 baris:\n{head}"
    )


def _natural_key(value: str) -> tuple[Any, ...]:
    parts: list[Any] = []
    digits = ""
    for ch in str(value):
        if ch.isdigit():
            digits += ch
        else:
            if digits:
                parts.append(int(digits))
                digits = ""
            parts.append(ch.lower())
    if digits:
        parts.append(int(digits))
    return tuple(parts)


def _ordered_classes(classes: list[str], class_order: list[str] | None, raw_target: pd.Series) -> list[str]:
    present = set(classes)
    if class_order:
        order = [str(c) for c in class_order]
        if len(order) != len(set(order)):
            raise ValueError("class_order tidak boleh berisi kelas duplikat.")
        missing = sorted(present - set(order))
        if missing:
            raise ValueError(
                "class_order harus memuat semua kelas target. Kelas yang belum ada: " + ", ".join(missing[:10])
            )
        return [c for c in order if c in present]
    numeric_raw = pd.to_numeric(raw_target, errors="coerce")
    if numeric_raw.notna().all():
        mapping = {str(v): float(v) for v in numeric_raw.dropna().unique()}
        if all(c in mapping for c in present):
            return sorted(classes, key=lambda c: mapping.get(c, 0.0))
    return sorted(classes, key=_natural_key)


def _prepare_extra_features(df: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    feature_columns = [str(c) for c in (metadata.get("feature_columns") or [])]
    if not feature_columns:
        raise ValueError("Metadata fitur model tidak lengkap; latih ulang model terlebih dahulu.")
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(
            "Data tambahan tidak memiliki kolom fitur yang dibutuhkan model: " + ", ".join(missing[:12])
        )
    X = df[feature_columns].copy()
    datetime_cols = set(metadata.get("datetime_columns") or [])
    categorical_cols = set(metadata.get("categorical_columns") or [])
    numeric_cols = set(metadata.get("numeric_columns") or [])
    for col in feature_columns:
        if col in datetime_cols:
            parsed = pd.to_datetime(X[col], errors="coerce", format="mixed")
            X[col] = (parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        elif col in categorical_cols:
            X[col] = X[col].astype(object).where(X[col].notna(), "Tidak diketahui").astype(str)
        elif col in numeric_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X.reset_index(drop=True)
