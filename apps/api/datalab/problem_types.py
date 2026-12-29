"""Rekomendasi jenis masalah machine learning.

Heuristik di sini hanya memberi saran. Pengguna tetap dapat memilih jenis
masalah secara eksplisit dan rekomendasi selalu menyertakan alasan serta
alternatif agar keputusan metodologis tidak tersembunyi.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .data_utils import detect_column_types

PROBLEM_TYPES = (
    "classification",
    "regression",
    "ordinal_classification",
    "count_prediction",
    "time_series_forecast",
)

TASK_LABELS = {
    "classification": "Klasifikasi",
    "regression": "Regresi",
    "ordinal_classification": "Klasifikasi Ordinal",
    "count_prediction": "Prediksi Jumlah (Count)",
    "time_series_forecast": "Peramalan Time Series",
}

TASK_DESCRIPTIONS = {
    "classification": "Target berupa kelas/kategori tanpa urutan (biner atau multikelas).",
    "regression": "Target numerik kontinu.",
    "ordinal_classification": "Target berupa kelas terurut (mis. rating 1-5, tingkat keparahan).",
    "count_prediction": "Target bilangan bulat non-negatif berupa jumlah/kejadian.",
    "time_series_forecast": "Memprediksi nilai target di masa depan berdasarkan urutan waktu.",
}

_ORDINAL_HINTS = (
    "rating", "level", "tingkat", "kelas", "grade", "skor", "score",
    "kepuasan", "puas", "ordinal", "rank", "peringkat", "keparahan",
)
_COUNT_HINTS = (
    "jumlah", "count", "frekuensi", "frequency", "kejadian", "kasus",
    "terjual", "penjualan", "pengunjung", "kunjungan", "transaksi",
)


def _has_hint(name: str, hints: tuple[str, ...]) -> bool:
    low = str(name).lower()
    return any(h in low for h in hints)


def _alt(value: str, reason: str) -> dict[str, str]:
    return {"value": value, "label": TASK_LABELS[value], "reason": reason}


def recommend_problem_type(
    df: pd.DataFrame,
    target: str,
    time_column: str | None = None,
) -> dict[str, Any]:
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")
    raw = df[target].dropna()
    if raw.empty:
        raise ValueError(f"Kolom target '{target}' tidak memiliki nilai valid.")

    types = detect_column_types(df)
    time_cols = [c for c in types.get("datetime", []) if str(c) != str(target)]
    if time_column and time_column in df.columns and time_column not in time_cols:
        time_cols.append(time_column)

    n_unique = int(raw.nunique())
    alternatives: list[dict[str, str]] = []

    if pd.api.types.is_bool_dtype(raw) or not pd.api.types.is_numeric_dtype(raw):
        recommended = "classification"
        reason = (
            f"Target '{target}' bertipe non-numerik/boolean dengan {n_unique} nilai unik; "
            "cocok diperlakukan sebagai kelas."
        )
        if n_unique > 50:
            reason += " Jumlah kelas sangat banyak; petimbangkan apakah target sudah tepat."
        if 2 < n_unique <= 10:
            alternatives.append(_alt(
                "ordinal_classification",
                "Jika kelas memiliki urutan alami (mis. rendah/sedang/tinggi), pilih ordinal.",
            ))
        ambiguous = False
    else:
        values = pd.to_numeric(raw, errors="coerce").dropna()
        nonneg = bool((values >= 0).all()) if len(values) else False
        integer_like = bool(((values % 1).abs() < 1e-9).all()) if len(values) else False
        is_ordinal_hint = _has_hint(target, _ORDINAL_HINTS)
        is_count_hint = _has_hint(target, _COUNT_HINTS)

        if n_unique <= 2:
            recommended = "classification"
            reason = f"Target numerik '{target}' hanya memiliki {n_unique} nilai unik (biner)."
            if n_unique == 2 and integer_like and nonneg:
                alternatives.append(_alt("count_prediction", "Jika 0/1 menyatakan ada/tidaknya kejadian dan yang dimodelkan adalah laju kejadian."))
            ambiguous = False
        elif is_ordinal_hint and n_unique <= 12:
            recommended = "ordinal_classification"
            reason = (
                f"Nama target '{target}' mengarah ke skala terurut dan memiliki {n_unique} tingkat unik."
            )
            alternatives.append(_alt("classification", "Jika jarak/urutan antar kelas tidak bermakna."))
            alternatives.append(_alt("regression", "Jika target diperlakukan sebagai skor kontinu."))
            ambiguous = False
        elif is_count_hint and nonneg and integer_like:
            recommended = "count_prediction"
            reason = (
                f"Target '{target}' berupa bilangan bulat non-negatif dengan nama yang mengarah ke jumlah/kejadian."
            )
            alternatives.append(_alt("regression", "Jika hanya ingin prediksi nilai rata-rata tanpa asumsi distribusi count."))
            ambiguous = False
        elif n_unique <= 10 and integer_like:
            recommended = "classification"
            reason = (
                f"Target bilangan bulat '{target}' hanya memiliki {n_unique} nilai unik; "
                "bisa jadi kelas berkode angka."
            )
            alternatives.append(_alt("ordinal_classification", "Jika kelas berkode angka tersebut berurutan."))
            if nonneg:
                alternatives.append(_alt("count_prediction", "Jika nilai menyatakan jumlah kejadian."))
            alternatives.append(_alt("regression", "Jika target sebenarnya kontinu/skala."))
            ambiguous = n_unique > 2
        else:
            recommended = "regression"
            reason = (
                f"Target '{target}' numerik dengan {n_unique} nilai unik; diperlakukan sebagai nilai kontinu."
            )
            if nonneg and integer_like:
                alternatives.append(_alt("count_prediction", "Jika target adalah jumlah kejadian (Poisson/count)."))
            if n_unique <= 15:
                alternatives.append(_alt("ordinal_classification", "Jika nilai sebenarnya adalah skala terurut."))
            ambiguous = bool(n_unique <= 15)

        if nonneg and integer_like and not is_count_hint and recommended != "count_prediction":
            if not any(a["value"] == "count_prediction" for a in alternatives):
                alternatives.append(_alt("count_prediction", "Target bilangan bulat non-negatif dapat dimodelkan sebagai count."))

    if time_cols and pd.api.types.is_numeric_dtype(raw):
        alternatives.append(_alt(
            "time_series_forecast",
            f"Kolom waktu terdeteksi ({', '.join(map(str, time_cols[:3]))}); gunakan jika data diurutkan waktu dan ingin meramalkan masa depan.",
        ))

    alternatives = [a for a in alternatives if a["value"] != recommended]
    return {
        "recommended": recommended,
        "recommended_label": TASK_LABELS[recommended],
        "reason": reason,
        "alternatives": alternatives,
        "time_columns": [str(c) for c in time_cols],
        "unique": n_unique,
        "ambiguous": ambiguous,
        "description": TASK_DESCRIPTIONS[recommended],
    }


def task_label(task: str) -> str:
    return TASK_LABELS.get(task, task)
