"""Persiapan data time-series forecasting (fitur lag/rolling/kalender).

Semua fitur dibentuk dari informasi pada waktu origin atau sebelumnya. Target
adalah nilai pada origin + horizon sehingga evaluasi dapat memakai validasi
temporal tanpa kebocoran masa depan.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_supervised(
    df: pd.DataFrame,
    target: str,
    time_column: str,
    *,
    horizon: int = 1,
    lags: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")
    if time_column not in df.columns:
        raise ValueError(f"Kolom waktu '{time_column}' tidak ditemukan.")
    if time_column == target:
        raise ValueError("Kolom waktu dan target tidak boleh sama.")
    if horizon < 1:
        raise ValueError("forecast_horizon minimal 1.")

    work = df.copy()
    times = pd.to_datetime(work[time_column], errors="coerce", format="mixed")
    y_all = pd.to_numeric(work[target], errors="coerce")
    valid = times.notna() & y_all.notna()
    dropped_invalid = int((~valid).sum())
    work = work.loc[valid].copy()
    work["__myth_time"] = times.loc[valid].to_numpy()
    work["__myth_target"] = y_all.loc[valid].astype(float).to_numpy()
    if len(work) < 20:
        raise ValueError("Butuh minimal 20 baris dengan waktu dan target valid untuk forecasting.")

    work = work.sort_values("__myth_time", kind="stable").reset_index(drop=True)
    if work["__myth_time"].duplicated().any():
        raise ValueError(
            "Kolom waktu memiliki timestamp duplikat; agregasi/ratakan data per waktu sebelum forecasting."
        )
    n = len(work)
    chosen_lags = int(lags) if lags else min(7, max(1, n // 5))
    chosen_lags = max(1, min(chosen_lags, max(1, n - horizon - 20)))
    if n - chosen_lags - horizon < 10:
        raise ValueError(
            "Data terlalu pendek untuk membentuk fitur lag. Kurangi forecast_horizon atau tambah data."
        )

    target_values = work["__myth_target"].to_numpy(dtype=float)
    exog_cols = [c for c in work.columns if c not in (target, time_column, "__myth_time", "__myth_target")]
    origin_times = work["__myth_time"]
    origin_epoch = float(origin_times.iloc[0].value)

    rows: list[dict[str, Any]] = []
    targets: list[float] = []
    out_times: list[pd.Timestamp] = []
    for i in range(chosen_lags, n - horizon):
        feats: dict[str, Any] = {}
        for lag in range(1, chosen_lags + 1):
            feats[f"lag_{lag}"] = float(target_values[i - lag])
        history = target_values[i - chosen_lags:i]
        recent = history[-min(3, len(history)):]
        feats["rolling_mean_3"] = float(np.mean(recent))
        feats["rolling_std_3"] = float(np.std(recent)) if len(recent) > 1 else 0.0
        recent7 = history[-min(7, len(history)):]
        feats["rolling_mean_7"] = float(np.mean(recent7))
        ts = origin_times.iloc[i]
        feats["cal_dayofweek"] = int(ts.day_of_week)
        feats["cal_month"] = int(ts.month)
        feats["cal_day"] = int(ts.day)
        feats["cal_dayofyear"] = int(ts.day_of_year)
        feats["elapsed_days"] = float((ts.value - origin_epoch) / (24 * 3600 * 1e9))
        for col in exog_cols:
            val = work.iloc[i][col]
            if pd.isna(val):
                feats[str(col)] = None
            elif isinstance(val, (np.integer, int)):
                feats[str(col)] = int(val)
            elif isinstance(val, (np.floating, float)):
                feats[str(col)] = float(val)
            else:
                feats[str(col)] = str(val)
        rows.append(feats)
        targets.append(float(target_values[i + horizon]))
        out_times.append(ts)

    if len(rows) < 20:
        raise ValueError(
            f"Setelah pembentukan lag hanya tersisa {len(rows)} baris supervised; butuh minimal 20."
        )
    X = pd.DataFrame(rows)
    y = pd.Series(targets, name=target)
    times_out = pd.Series(pd.to_datetime(out_times), name=time_column)
    meta = {
        "time_column": time_column,
        "forecast_horizon": int(horizon),
        "lags": chosen_lags,
        "dropped_invalid_time_or_target": dropped_invalid,
        "rows_source": n,
        "rows_supervised": len(rows),
        "exog_columns": [str(c) for c in exog_cols],
    }
    return X, y, times_out, meta
