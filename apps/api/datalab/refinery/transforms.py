"""Transformasi data Olah Data: pembersihan, enrichment, deteksi teks."""
from __future__ import annotations

import json
import re
import uuid
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import agent
from .. import automl
from .. import charts
from .. import config
from .. import data_utils
from .. import problem_types

def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()
    return s[:36] or "kolom"


def _out_dir(dataset_id: str) -> Path:
    d = config.ARTIFACTS_DIR / "refinery" / str(dataset_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def clean_and_enrich(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if df is None or len(df) == 0:
        raise ValueError("Dataset kosong.")
    work = df.copy()
    orig_types = data_utils.detect_column_types(work)
    info: dict[str, Any] = {
        "rows_original": int(len(df)),
        "cols_original": int(df.shape[1]),
        "duplicates_removed": 0,
        "empty_rows_removed": 0,
        "empty_columns_removed": [],
        "missing_cells": 0,
        "missing_columns": {},
        "derived_features": [],
        "column_types": {k: [str(c) for c in v] for k, v in orig_types.items()},
    }

    for col in work.columns:
        if pd.api.types.is_object_dtype(work[col]) or pd.api.types.is_string_dtype(work[col]):
            work[col] = work[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            work[col] = work[col].replace("", np.nan)

    before = len(work)
    work = work.drop_duplicates()
    info["duplicates_removed"] = int(before - len(work))

    empty_cols = [str(c) for c in work.columns if work[c].isna().all()]
    if empty_cols:
        work = work.drop(columns=empty_cols)
        info["empty_columns_removed"] = empty_cols

    before = len(work)
    work = work.dropna(how="all")
    info["empty_rows_removed"] = int(before - len(work))
    work = work.reset_index(drop=True)

    info["missing_cells"] = int(work.isna().sum().sum())
    info["missing_columns"] = {
        str(c): {"count": int(work[c].isna().sum()), "pct": round(float(work[c].isna().mean()) * 100, 1)}
        for c in work.columns if work[c].isna().any()
    }

    for dt_col in orig_types.get("datetime", [])[:3]:
        if dt_col not in work.columns:
            continue
        parsed = pd.to_datetime(work[dt_col], errors="coerce", format="mixed")
        if parsed.notna().sum() < max(3, int(0.5 * len(work))):
            continue
        for suffix, series in (
            ("tahun", parsed.dt.year),
            ("bulan", parsed.dt.month),
            ("hari", parsed.dt.day),
            ("hari_minggu", parsed.dt.day_of_week),
        ):
            name = f"{dt_col}_{suffix}"
            if name not in work.columns:
                work[name] = series
                info["derived_features"].append(name)

    for text_col in detect_text_columns(work)[:3]:
        if text_col not in work.columns:
            continue
        s = work[text_col].fillna("").astype(str)
        for name, series in (
            (f"panjang_{text_col}", s.str.len()),
            (f"jumlah_kata_{text_col}", s.str.split().str.len()),
        ):
            if name not in work.columns:
                work[name] = series
                info["derived_features"].append(name)

    info["rows_after"] = int(len(work))
    info["cols_after"] = int(work.shape[1])
    info["missing_cells_after"] = int(work.isna().sum().sum())
    return work, info


def _save_cleaned_csv(enriched: pd.DataFrame, dataset_id: str, run_id: str) -> str:
    path = _out_dir(dataset_id) / f"{run_id}_data_bersih.csv"
    enriched.to_csv(path, index=False)
    return config.rel(path)


def detect_text_columns(df: pd.DataFrame) -> list[str]:
    if df is None or df.empty:
        return []
    cols: list[str] = []
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        if data_utils.is_id_like(str(c), s):
            continue
        non_null = s.dropna().astype(str)
        non_null = non_null[non_null.str.strip() != ""]
        if len(non_null) < 3:
            continue
        avg_words = float(non_null.str.split().str.len().mean())
        avg_len = float(non_null.str.len().mean())
        if avg_words >= 3.0 and avg_len >= 15.0:
            cols.append(str(c))
    if not cols:
        try:
            types = data_utils.detect_column_types(df)
            for c in types.get("text", []):
                s = df[c]
                non_null = s.dropna().astype(str)
                if len(non_null) < 3 or data_utils.is_id_like(str(c), s):
                    continue
                if float(non_null.str.split().str.len().mean()) >= 2.0:
                    cols.append(str(c))
        except Exception:
            pass
    return cols[:3]
