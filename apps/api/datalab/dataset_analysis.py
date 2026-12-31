"""Analisis dataset otomatis untuk Olah Data ramah pemula.

Menjawab tiga pertanyaan untuk pengguna:
1. Apa yang unik dari masing-masing kolom (tipe, keunikan, kelengkapan, distribusi)
2. Korelasi dan pola antar kolom
3. Masalah + saran perbaikan (memakai deteksi data_health yang sudah ada)

Semua analisis deterministik (pandas murni, tanpa layanan berat) sehingga aman
untuk laptop RAM kecil.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pandas as pd

from datalab import data_health
from datalab import data_utils


def _json_safe(value: Any) -> Any:
    """Ubah nilai numpy/pandas menjadi tipe JSON murni."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if hasattr(value, "item"):  # skalar numpy
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def _fmt_num(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return f"{round(f, 2):g}"


def _kind_of(col: str, s: pd.Series, types: Dict[str, List[str]]) -> str:
    for kind in ("numeric", "boolean", "datetime", "text", "categorical"):
        if col in types.get(kind, []):
            return kind
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "text"


def _role_hint(col: str, s: pd.Series, kind: str) -> str:
    """Peran perkiraan kolom dalam bahasa manusia."""
    if int(s.nunique(dropna=True)) <= 1 and len(s) > 1:
        return "kolom konstan"
    lname = str(col).lower()
    if kind == "datetime" or any(
        k in lname for k in ("tanggal", "date", "waktu", "time", "tahun", "bulan", "month")
    ):
        return "waktu"
    if data_utils.is_id_like(col, s):
        return "pengenal"
    if kind in ("numeric", "boolean"):
        return "kandidat target/fitur"
    return "teks/kategori"


def _column_summary(s: pd.Series, kind: str) -> str:
    """Satu kalimat bahasa manusia tentang keunikan kolom."""
    n = max(len(s), 1)
    nulls = int(s.isna().sum())
    uniq = int(s.nunique(dropna=True))
    if kind == "numeric":
        nums = pd.to_numeric(s, errors="coerce").dropna()
        if nums.empty:
            head = "kolom angka"
        else:
            head = (
                f"kolom angka {_fmt_num(nums.min())}–{_fmt_num(nums.max())} "
                f"(median {_fmt_num(nums.median())})"
            )
    elif kind == "datetime":
        head = "kolom tanggal/waktu"
    elif kind == "boolean":
        head = "kolom ya/tidak"
    elif kind in ("text", "categorical"):
        examples = [str(v) for v in s.dropna().unique()[:3]]
        ex = ", ".join(f"'{e}'" for e in examples)
        head = f"kolom teks/kategori — contoh: {ex}" + ("…" if uniq > 3 else "")
    else:
        head = f"kolom {kind}"
    parts = [f"{head}, {uniq} nilai unik"]
    if nulls == 0:
        parts.append("lengkap tanpa nilai kosong")
    else:
        parts.append(f"{nulls} nilai kosong ({nulls / n * 100:.0f}%)")
    if uniq <= 1 and n > 1:
        parts.append("semua nilainya sama — kolom ini tidak memberi informasi")
    return ", ".join(parts) + "."


def _correlations(df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]:
    """Korelasi Pearson terkuat antar kolom numerik (maks. 8 pasang, |r| >= 0.3)."""
    usable = [c for c in numeric_cols if int(df[c].nunique(dropna=True)) > 1]
    if len(usable) < 2:
        return []
    sub = df[usable].apply(pd.to_numeric, errors="coerce")
    try:
        corr = sub.corr(method="pearson")
    except Exception:
        return []
    pairs: List[tuple] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.isna(r):
                continue
            pairs.append((abs(float(r)), cols[i], cols[j], float(r)))
    pairs.sort(key=lambda t: -t[0])
    out: List[Dict[str, Any]] = []
    for absr, a, b, r in pairs[:8]:
        if absr < 0.3:
            continue
        strength = "kuat" if absr >= 0.8 else "sedang" if absr >= 0.5 else "lemah"
        arah = "naik bersamaan" if r > 0 else "berlawanan arah"
        note = (
            f"'{a}' dan '{b}' {arah} (korelasi {strength}, r={r:.2f})"
            + (" — keduanya mungkin membawa informasi serupa." if absr >= 0.8 else "")
        )
        out.append({"a": a, "b": b, "r": round(r, 3), "strength": strength, "note": note})
    return out


def _patterns(
    columns: List[Dict[str, Any]],
    correlations: List[Dict[str, Any]],
    issues: List[Dict[str, Any]],
) -> List[str]:
    """Pengamatan pola singkat bahasa manusia."""
    out: List[str] = []
    complete = sum(1 for c in columns if c["missing"] == 0)
    if complete == len(columns) and columns:
        out.append(f"Semua {len(columns)} kolom lengkap — tidak ada nilai kosong yang perlu diisi.")
    elif complete:
        out.append(
            f"{complete} dari {len(columns)} kolom lengkap; sisanya punya nilai kosong."
        )
    strong = [c for c in correlations if c["strength"] == "kuat"]
    if strong:
        out.append(
            f"Ada {len(strong)} pasangan kolom berkorelasi sangat kuat — kemungkinan redundan "
            "(membawa informasi serupa)."
        )
    time_cols = [c["name"] for c in columns if c["role"] == "waktu"]
    if time_cols:
        out.append(
            f"Kolom waktu terdeteksi: {', '.join(time_cols[:3])} — cocok untuk peramalan (forecasting)."
        )
    fixable = [i for i in issues if i["fixes"]]
    if fixable:
        out.append(f"{len(fixable)} masalah bisa diperbaiki otomatis di Langkah 2.")
    return out[:6]


def analyze_dataset(df: pd.DataFrame, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Analisis otomatis dataset: keunikan per kolom, korelasi, pola, masalah."""
    if df is None or len(df) == 0:
        raise ValueError("Dataset kosong; tidak ada yang bisa dianalisis.")
    types = data_utils.detect_column_types(df)
    columns: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        kind = _kind_of(str(col), s, types)
        n = max(len(s), 1)
        uniq = int(s.nunique(dropna=True))
        nulls = int(s.isna().sum())
        columns.append({
            "name": str(col),
            "kind": kind,
            "role": _role_hint(str(col), s, kind),
            "unique": uniq,
            "unique_pct": round(uniq / n * 100, 1),
            "missing": nulls,
            "missing_pct": round(nulls / n * 100, 1),
            "summary": _column_summary(s, kind),
        })
    numeric_cols = [c["name"] for c in columns if c["kind"] == "numeric"]
    correlations = _correlations(df, numeric_cols)
    health = data_health.inspect_dataset(df, dataset_id=dataset_id)
    issues: List[Dict[str, Any]] = health["issues"]
    patterns = _patterns(columns, correlations, issues)
    return {
        "dataset_id": dataset_id,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": columns,
        "correlations": correlations,
        "patterns": patterns,
        "issues": issues,
        "suggested_target": health["suggested_target"],
        "suggested_time_column": health["suggested_time_column"],
        "summary": (
            f"Dianalisis {len(df)} baris × {len(df.columns)} kolom; "
            f"{len(correlations)} korelasi menonjol, {len(issues)} masalah terdeteksi."
        ),
    }


def preview_transforms(df: pd.DataFrame, fixes: List[Dict[str, str]]) -> Dict[str, Any]:
    """Pratinjau before/after dari perbaikan terpilih, tanpa menyimpan apa pun."""
    if not fixes:
        raise ValueError("Pilih minimal satu perbaikan untuk dipratinjau.")
    out = df
    changes: List[str] = []
    for f in fixes:
        issue_id = str(f.get("issue_id") or "").strip()
        fix_id = str(f.get("fix_id") or "").strip()
        if not issue_id or not fix_id:
            raise ValueError("Setiap perbaikan wajib punya issue_id dan fix_id.")
        out, desc = data_health.apply_fix(out, issue_id, fix_id)
        changes.append(desc)
    out = out.reset_index(drop=True)
    sample_rows = [
        {str(c): _json_safe(row[c]) for c in out.columns}
        for _, row in out.head(5).iterrows()
    ]
    return {
        "before": {
            "rows": int(len(df)), "cols": int(len(df.columns)),
            "columns": [str(c) for c in df.columns],
        },
        "after": {
            "rows": int(len(out)), "cols": int(len(out.columns)),
            "columns": [str(c) for c in out.columns],
        },
        "changes": changes,
        "sample": sample_rows,
    }