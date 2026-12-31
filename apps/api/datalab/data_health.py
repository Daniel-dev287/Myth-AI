"""Pemeriksaan kesehatan dataset untuk Data Lab ramah pemula.

Mendeteksi masalah umum (data kosong, baris duplikat, timestamp berulang,
kolom waktu terpisah, angka tersimpan sebagai teks, kolom konstan) dan
menyediakan perbaikan otomatis yang aman dengan penjelasan bahasa manusia.
Setiap masalah punya daftar saran perbaikan; setiap perbaikan menghasilkan
DataFrame baru + deskripsi perubahan yang bisa ditampilkan ke pengguna.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from datalab import data_utils

Issue = Dict[str, Any]
FixFn = Callable[[pd.DataFrame], Tuple[pd.DataFrame, str]]


def _issue(issue_id: str, title: str, problem: str, severity: str,
           columns: List[str], details: Dict[str, Any],
           fixes: List[Dict[str, str]]) -> Issue:
    return {
        "id": issue_id,
        "title": title,
        "problem": problem,
        "severity": severity,  # info | warning | error
        "columns": columns,
        "details": details,
        "fixes": fixes,
    }


# ---------------------------------------------------------------- detector

def _time_column_candidates(df: pd.DataFrame) -> List[str]:
    """Kolom yang kandidat sebagai waktu: terdeteksi datetime atau nama berhint waktu."""
    types = data_utils.detect_column_types(df)
    candidates = [str(c) for c in types.get("datetime", [])]
    hints = data_utils.DATE_HINTS
    for col in df.columns:
        name = str(col).lower()
        if str(col) in candidates:
            continue
        if any(k in name for k in hints):
            candidates.append(str(col))
    return candidates


def _looks_int(series: pd.Series, lo: int, hi: int) -> bool:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return False
    ok = float((s == s.round()).mean()) >= 0.9
    in_range = bool(((s >= lo) & (s <= hi)).mean() >= 0.9)
    return ok and in_range


def _split_time_pattern(df: pd.DataFrame) -> Optional[Dict[str, str]]:
    """Deteksi pola kolom waktu terpisah: tahun + bulan (+ hari) bertipe angka."""
    year_cols: List[str] = []
    month_cols: List[str] = []
    day_cols: List[str] = []
    for col in df.columns:
        name = str(col).lower()
        s = df[col]
        if any(k in name for k in ("year", "tahun")) and _looks_int(s, 1900, 2100):
            year_cols.append(str(col))
        elif any(k in name for k in ("month", "bulan", "bln")) and _looks_int(s, 1, 12):
            month_cols.append(str(col))
        elif any(k in name for k in ("day", "hari", "tanggal", "tgl")) and _looks_int(s, 1, 31):
            day_cols.append(str(col))
    if year_cols and month_cols:
        return {
            "year": year_cols[0],
            "month": month_cols[0],
            "day": day_cols[0] if day_cols else "",
        }
    return None


def _detect_missing(df: pd.DataFrame) -> Optional[Issue]:
    missing = {str(c): int(n) for c, n in df.isna().sum().items() if int(n) > 0}
    if not missing:
        return None
    total = max(len(df), 1)
    parts = ", ".join(
        f"{col} ({n} baris, {n / total * 100:.0f}%)" for col, n in list(missing.items())[:8]
    )
    return _issue(
        "missing_values",
        "Ada data kosong",
        f"Sebagian sel kosong: {parts}. Data kosong membuat model kurang akurat; "
        "biasanya bisa diisi otomatis atau barisnya dibuang.",
        "warning",
        list(missing.keys()),
        {"missing": missing},
        [
            {"id": "fill", "label": "Isi nilai kosong otomatis",
             "description": "Angka diisi nilai tengahnya (median), teks diisi nilai paling sering muncul."},
            {"id": "drop_rows", "label": "Hapus baris yang kosong",
             "description": "Baris yang punya nilai kosong dibuang dari dataset."},
        ],
    )


def _detect_duplicate_rows(df: pd.DataFrame) -> Optional[Issue]:
    dup = int(df.duplicated().sum())
    if dup <= 0:
        return None
    return _issue(
        "duplicate_rows",
        "Ada baris yang sama persis",
        f"Ditemukan {dup} baris duplikat (isi seluruh kolom identik). Baris kembar bisa "
        "membuat hasil analisis sedikit bias ke arah yang sama berulang.",
        "warning",
        [],
        {"duplicate_rows": dup},
        [
            {"id": "drop_duplicates", "label": "Hapus baris duplikat",
             "description": "Setiap baris yang sama persis hanya disimpan sekali."},
        ],
    )


def _detect_duplicate_timestamps(df: pd.DataFrame) -> Optional[Issue]:
    flagged: Dict[str, int] = {}
    for col in _time_column_candidates(df):
        if col not in df.columns:
            continue
        series = df[col]
        # Kolom angka seperti YEAR/MONTH/DATE_tahun bukan timestamp utuh;
        # to_datetime pada angka membacanya sebagai nanodetik epoch (1970).
        if pd.api.types.is_numeric_dtype(series):
            continue
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        if parsed.notna().mean() < 0.8:
            continue
        # Sanitasi: buang kolom yang hasilnya tanggal absurd (mis. tahun 0001
        # dari kode pendek seperti "ST-01") supaya duplikat palsu tidak terdeteksi.
        years = parsed.dt.year.dropna()
        if years.empty or float(((years >= 1900) & (years <= 2100)).mean()) < 0.8:
            continue
        dup = int(parsed.duplicated().sum())
        if dup > 0:
            flagged[col] = dup
    if not flagged:
        return None
    parts = ", ".join(f"'{c}' ({n} nilai berulang)" for c, n in list(flagged.items())[:5])
    return _issue(
        "duplicate_timestamps",
        "Waktu berulang di beberapa baris",
        f"Kolom waktu punya nilai yang sama di banyak baris: {parts}. Forecasting butuh "
        "satu waktu unik per baris. Solusi: gabungkan kolom tahun+bulan menjadi tanggal, "
        "atau rata-ratakan data per waktu.",
        "warning",
        list(flagged.keys()),
        {"duplicate_timestamps": flagged},
        [
            {"id": "merge_to_date", "label": "Gabungkan tahun+bulan jadi kolom tanggal",
             "description": "Membuat kolom DATE baru (YYYY-MM-DD) dari kolom tahun dan bulan."},
            {"id": "aggregate_mean", "label": "Ratakan data per waktu",
             "description": "Baris dengan waktu sama diratakan (mean) menjadi satu baris per waktu."},
        ],
    )


def _has_datetime_column(df: pd.DataFrame) -> bool:
    """True bila dataset sudah punya kolom tanggal/waktu utuh (bukan kolom angka)."""
    types = data_utils.detect_column_types(df)
    for col in types.get("datetime", []):
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            continue
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        if parsed.notna().mean() < 0.8:
            continue
        years = parsed.dt.year.dropna()
        if years.empty or float(((years >= 1900) & (years <= 2100)).mean()) < 0.8:
            continue
        return True
    return False


def _detect_split_time_columns(df: pd.DataFrame) -> Optional[Issue]:
    # Sudah ada kolom tanggal utuh (mis. DATE hasil merge_to_date) -> waktu
    # tidak lagi terpisah; kolom tahun/bulan sisa hanyalah fitur pendukung.
    if _has_datetime_column(df):
        return None
    pattern = _split_time_pattern(df)
    if not pattern:
        return None
    day = pattern.get("day") or ""
    day_note = f" dan hari '{day}'" if day else ""
    return _issue(
        "multiple_time_columns",
        "Waktu terpisah di beberapa kolom",
        f"Waktu kamu pecah menjadi kolom '{pattern['year']}' dan '{pattern['month']}'{day_note}. "
        "Model butuh satu kolom waktu utuh. Solusi: gabungkan menjadi kolom tanggal DATE (YYYY-MM-DD).",
        "info",
        [pattern["year"], pattern["month"]] + ([day] if day else []),
        {"pattern": pattern},
        [
            {"id": "merge_to_date", "label": "Gabungkan jadi kolom DATE",
             "description": f"Menambah kolom DATE hasil gabungan {pattern['year']} + {pattern['month']}"
                            + (f" + {day}" if day else "") + " menjadi format YYYY-MM-DD."},
        ],
    )


def _detect_numeric_as_text(df: pd.DataFrame) -> Optional[Issue]:
    flagged: Dict[str, float] = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        converted = pd.to_numeric(s, errors="coerce")
        rate = float(converted.notna().mean()) if len(s) else 0.0
        if rate >= 0.8:
            flagged[str(col)] = round(rate, 2)
    if not flagged:
        return None
    parts = ", ".join(f"'{c}' ({int(r * 100)}% terbaca angka)" for c, r in list(flagged.items())[:6])
    return _issue(
        "numeric_as_text",
        "Angka tersimpan sebagai teks",
        f"Kolom {parts} sebenarnya berisi angka tetapi terbaca sebagai teks. Jika dibiarkan, "
        "model tidak bisa menghitungnya dengan benar.",
        "warning",
        list(flagged.keys()),
        {"numeric_as_text": flagged},
        [
            {"id": "convert_numeric", "label": "Konversi ke angka",
             "description": "Kolom teks yang terbaca angka diubah menjadi tipe numerik."},
        ],
    )


def _detect_constant_columns(df: pd.DataFrame) -> Optional[Issue]:
    constant = [str(c) for c in df.columns if int(df[c].nunique(dropna=False)) <= 1 and len(df) > 1]
    if not constant:
        return None
    return _issue(
        "constant_columns",
        "Ada kolom yang nilainya sama terus",
        f"Kolom {', '.join(repr(c) for c in constant[:6])} hanya punya satu nilai unik di semua "
        "baris — kolom ini tidak memberi informasi apa-apa untuk model.",
        "info",
        constant,
        {"constant_columns": constant},
        [
            {"id": "drop_constant_columns", "label": "Hapus kolom konstan",
             "description": "Kolom dengan satu nilai unik dihapus dari dataset."},
        ],
    )


def _detect_few_rows(df: pd.DataFrame) -> Optional[Issue]:
    if len(df) >= 20:
        return None
    return _issue(
        "few_rows",
        "Baris data masih sedikit",
        f"Dataset baru punya {len(df)} baris. Untuk peramalan (forecasting) minimal butuh 20 baris; "
        "tambahkan data atau pilih jenis masalah lain seperti regresi/klasifikasi.",
        "info",
        [],
        {"rows": int(len(df))},
        [],
    )


_DETECTORS: List[Callable[[pd.DataFrame], Optional[Issue]]] = [
    _detect_missing,
    _detect_duplicate_rows,
    _detect_duplicate_timestamps,
    _detect_split_time_columns,
    _detect_numeric_as_text,
    _detect_constant_columns,
    _detect_few_rows,
]


# ---------------------------------------------------------------- fixes

def _fix_fill_missing(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    filled = 0
    for col in out.columns:
        n_missing = int(out[col].isna().sum())
        if n_missing == 0:
            continue
        filled += n_missing
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].fillna(out[col].median())
        else:
            modes = out[col].mode()
            fill_value = modes.iloc[0] if not modes.empty else ""
            out[col] = out[col].fillna(fill_value)
    return out, f"{filled} nilai kosong diisi (angka: median, teks: nilai paling sering)."


def _fix_drop_missing_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    before = len(df)
    out = df.dropna()
    return out, f"{before} baris → {len(out)} baris (baris dengan nilai kosong dibuang)."


def _fix_drop_duplicate_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    before = len(df)
    out = df.drop_duplicates()
    return out, f"{before} baris → {len(out)} baris (baris duplikat dihapus)."


def _fix_aggregate(df: pd.DataFrame, how: str) -> Tuple[pd.DataFrame, str]:
    candidates = _time_column_candidates(df)
    time_col = candidates[0] if candidates else df.columns[0]
    agg_spec: Dict[Any, str] = {}
    for col in df.columns:
        if col == time_col:
            continue
        agg_spec[col] = "mean" if pd.api.types.is_numeric_dtype(df[col]) else "first"
    if how == "sum":
        for col, spec in list(agg_spec.items()):
            if spec == "mean":
                agg_spec[col] = "sum"
    before = len(df)
    out = df.groupby(time_col, as_index=False, sort=True).agg(agg_spec)
    out = out.sort_values(time_col, kind="stable").reset_index(drop=True)
    word = "diratakan (mean)" if how == "mean" else "dijumlah (sum)"
    return out, f"{before} baris → {len(out)} baris; data per waktu '{time_col}' {word}."


def _fix_merge_time_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    pattern = _split_time_pattern(df)
    if not pattern:
        # jika pola tidak dikenali, apply_fix akan melempar ValueError yang jelas
        raise ValueError("Pola tahun+bulan tidak ditemukan; tidak bisa menggabungkan waktu.")
    year, month, day = pattern["year"], pattern["month"], pattern.get("day") or ""
    y = pd.to_numeric(df[year], errors="coerce")
    m = pd.to_numeric(df[month], errors="coerce")
    d = pd.to_numeric(df[day], errors="coerce") if day else None

    def build(row_idx: int) -> Optional[str]:
        try:
            yy, mm = int(y.iloc[row_idx]), int(m.iloc[row_idx])
        except (TypeError, ValueError):
            return None
        if not (1900 <= yy <= 2100 and 1 <= mm <= 12):
            return None
        dd = 1
        if day and d is not None:
            try:
                dd_val = int(d.iloc[row_idx])
                if 1 <= dd_val <= 31:
                    dd = dd_val
            except (TypeError, ValueError):
                pass
        return f"{yy:04d}-{mm:02d}-{dd:02d}"

    dates = [build(i) for i in range(len(df))]
    valid = [d for d in dates if d]
    if not valid:
        raise ValueError("Gagal membentuk kolom tanggal dari pola tahun+bulan.")
    out = df.copy()
    if "DATE" in out.columns:
        out["DATE"] = dates
    else:
        # sisipkan tepat setelah kolom bulan agar mudah ditemukan
        cols = list(out.columns)
        pos = cols.index(month) + 1
        out.insert(pos, "DATE", dates)
    return out, f"Kolom DATE ditambahkan: {valid[0]} … {valid[-1]} dari {year}+{month}" + (f"+{day}" if day else "") + "."


def _fix_convert_numeric(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    converted: List[str] = []
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        rate = float(pd.to_numeric(s, errors="coerce").notna().mean()) if len(s) else 0.0
        if rate >= 0.8:
            out[col] = pd.to_numeric(s, errors="coerce")
            converted.append(str(col))
    if not converted:
        return out, "Tidak ada kolom teks yang perlu dikonversi ke angka."
    return out, f"Kolom dikonversi ke angka: {', '.join(converted)}."


def _fix_drop_constant_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    constant = [c for c in df.columns if int(df[c].nunique(dropna=False)) <= 1 and len(df) > 1]
    if not constant:
        return df, "Tidak ada kolom konstan yang perlu dihapus."
    out = df.drop(columns=constant)
    return out, f"Kolom konstan dihapus: {', '.join(str(c) for c in constant)}."


FIXES: Dict[Tuple[str, str], FixFn] = {
    ("missing_values", "fill"): _fix_fill_missing,
    ("missing_values", "drop_rows"): _fix_drop_missing_rows,
    ("duplicate_rows", "drop_duplicates"): _fix_drop_duplicate_rows,
    ("duplicate_timestamps", "merge_to_date"): _fix_merge_time_columns,
    ("duplicate_timestamps", "aggregate_mean"): lambda df: _fix_aggregate(df, "mean"),
    ("duplicate_timestamps", "aggregate_sum"): lambda df: _fix_aggregate(df, "sum"),
    ("multiple_time_columns", "merge_to_date"): _fix_merge_time_columns,
    ("numeric_as_text", "convert_numeric"): _fix_convert_numeric,
    ("constant_columns", "drop_constant_columns"): _fix_drop_constant_columns,
}


def apply_fix(df: pd.DataFrame, issue_id: str, fix_id: str) -> Tuple[pd.DataFrame, str]:
    """Terapkan satu perbaikan; kembalikan (DataFrame baru, deskripsi perubahan)."""
    key = (str(issue_id), str(fix_id))
    fn = FIXES.get(key)
    if not fn:
        raise ValueError(
            f"Perbaikan '{fix_id}' untuk masalah '{issue_id}' tidak dikenali. "
            f"Pilihan tersedia: {sorted({f'{i}:{f}' for (i, f) in FIXES})}."
        )
    new_df, description = fn(df)
    return new_df, description


# ---------------------------------------------------------------- laporan

def _suggest_target(df: pd.DataFrame) -> Optional[str]:
    """Saran target sederhana: kolom numerik bermakna, bukan kolom waktu."""
    time_cols = set(_time_column_candidates(df))
    candidates = [
        str(c) for c in df.columns
        if str(c) not in time_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and int(df[c].nunique()) > 1
    ]
    if not candidates:
        return None
    hints = ("target", "label", "hasil", "prediksi", "nilai", "prec", "curah",
             "hujan", "suhu", "temp", "harga", "penjualan", "sales")
    for col in reversed(candidates):
        if any(h in col.lower() for h in hints):
            return col
    return candidates[-1]


def inspect_dataset(df: pd.DataFrame, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Periksa kesehatan dataset; kembalikan daftar masalah + saran perbaikan."""
    issues: List[Issue] = []
    for detector in _DETECTORS:
        try:
            issue = detector(df)
        except Exception:
            issue = None
        if issue:
            issues.append(issue)
    fixable = sum(1 for i in issues if i["fixes"])
    summary = (
        "Semua terlihat baik — tidak ada masalah terdeteksi."
        if not issues
        else f"{len(issues)} masalah ditemukan; {fixable} di antaranya bisa diperbaiki otomatis."
    )
    suggested_time: Optional[str] = None
    for issue in issues:
        if issue["id"] in ("multiple_time_columns", "duplicate_timestamps"):
            suggested_time = "DATE"
            break
    if suggested_time is None:
        cands = _time_column_candidates(df)
        suggested_time = cands[0] if cands else None
    return {
        "dataset_id": dataset_id,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "issues": issues,
        "suggested_target": _suggest_target(df),
        "suggested_time_column": suggested_time,
        "summary": summary,
    }


# ------------------------------------------------- error ramah untuk UI

_ERROR_PATTERNS: List[Tuple[str, Dict[str, Any]]] = [
    (
        "timestamp duplikat",
        {
            "suggestion": "Gabungkan kolom tahun+bulan menjadi satu kolom tanggal (DATE), "
                          "atau rata-ratakan data per waktu sebelum forecasting.",
            "fixes": [
                {"issue_id": "duplicate_timestamps", "fix_id": "merge_to_date",
                 "label": "Gabungkan tahun+bulan jadi tanggal"},
                {"issue_id": "duplicate_timestamps", "fix_id": "aggregate_mean",
                 "label": "Ratakan data per waktu"},
            ],
        },
    ),
    (
        "time_column",
        {
            "suggestion": "Pilih kolom tanggal/waktu pada dataset. Kalau waktu terpisah "
                          "(tahun & bulan), gabungkan dulu menjadi kolom DATE.",
            "fixes": [
                {"issue_id": "multiple_time_columns", "fix_id": "merge_to_date",
                 "label": "Gabungkan tahun+bulan jadi tanggal"},
            ],
        },
    ),
    (
        "20 baris",
        {
            "suggestion": "Tambahkan jumlah data, atau pilih jenis masalah lain "
                          "(regresi/klasifikasi) yang tidak butuh banyak baris.",
            "fixes": [],
        },
    ),
]


def friendly_error(message: str) -> Optional[Dict[str, Any]]:
    """Petakan pesan error teknis umum ke struktur ramah {message, suggestion, fixes}."""
    msg = str(message or "")
    for pattern, extra in _ERROR_PATTERNS:
        if pattern in msg:
            return {"message": msg, **extra}
    return None