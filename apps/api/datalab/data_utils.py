from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from . import storage

ALLOWED_EXT = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm"}


def _max_upload_mb() -> int:
    raw = os.environ.get("MAX_UPLOAD_MB", "100").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 100
    return value if value > 0 else 100


DATE_HINTS = ("tanggal", "date", "time", "waktu", "tgl", "timestamp", "bulan", "tahun", "datetime")


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_sep(text: str) -> str:
    sample = "\n".join(text.splitlines()[:60])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    if not data.strip():
        raise ValueError("File CSV kosong.")
    text = _decode_text(data)
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        raise ValueError("File CSV tidak memiliki baris header.")
    candidates: list[str] = []
    for sep in (_sniff_sep(text), ",", ";", "\t", "|"):
        if sep and sep not in candidates:
            candidates.append(sep)
    last_err: Exception | None = None
    for sep in candidates:
        try:
            probe = pd.read_csv(io.StringIO(text), sep=sep, nrows=50)
            if probe.shape[1] > 1:
                return pd.read_csv(io.StringIO(text), sep=sep)
        except Exception as exc:
            last_err = exc
    try:
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception:
        if last_err:
            raise ValueError(f"Gagal membaca CSV: {last_err}") from last_err
        raise


def _read_excel_bytes(data: bytes, sheet_name: int | str = 0) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(data), sheet_name=sheet_name, engine="openpyxl")


def read_dataframe(path: str | Path, sheet_name: int | str = 0) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    data = path.read_bytes()
    if suffix in (".xlsx", ".xlsm"):
        df = _read_excel_bytes(data, sheet_name)
    elif suffix == ".xls":
        raise ValueError("Format .xls lama belum didukung. Simpan ulang sebagai .xlsx atau CSV.")
    elif suffix in (".csv", ".tsv", ".txt"):
        df = _read_csv_bytes(data)
    else:
        raise ValueError(f"Format file tidak didukung: {suffix or '(tanpa ekstensi)'}")
    if df.empty and len(df.columns) == 0:
        raise ValueError("Dataset tidak memiliki kolom/baris yang bisa dibaca.")
    df.columns = [str(c).strip() or f"kolom_{i + 1}" for i, c in enumerate(df.columns)]
    return df


def excel_sheet_names(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".xlsm"):
        return []
    try:
        with pd.ExcelFile(path, engine="openpyxl") as xl:
            return list(xl.sheet_names)
    except Exception:
        return []


def safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "dataset"
    return stem[:60]


def dataset_id_for(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _profile(df: pd.DataFrame) -> dict[str, Any]:
    return profile_dataframe(df)


def register_dataframe(ds_id: str, name: str, path: Path, sha256: str, df: pd.DataFrame) -> dict[str, Any]:
    profile = _profile(df)
    storage.save_dataset(
        id=ds_id, name=name, path=config.rel(path), sha256=sha256,
        rows=int(df.shape[0]), cols=int(df.shape[1]), profile=profile,
    )
    ds = storage.get_dataset(ds_id)
    assert ds is not None
    return ds


def ingest_bytes(filename: str, data: bytes, *, name: str | None = None,
                 sheet_name: int | str = 0) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        raise ValueError("Format tidak didukung. Gunakan CSV, TSV, TXT, XLSX, atau XLSM.")
    if not data:
        raise ValueError("File kosong.")
    if len(data) > _max_upload_mb() * 1024 * 1024:
        raise ValueError(f"Ukuran file melebihi batas {_max_upload_mb()} MB.")
    storage.init_db()
    sha = hashlib.sha256(data).hexdigest()
    ds_id = sha[:16]
    existing = storage.get_dataset(ds_id)
    if existing is not None and (previous := config.abs_path(existing["path"])).exists():
        return existing

    config.ensure_dirs()
    display_name = name or Path(filename).name
    if suffix in (".xlsx", ".xlsm"):
        df = _read_excel_bytes(data, sheet_name)
        if isinstance(sheet_name, str) and sheet_name:
            display_name = f"{display_name} [{sheet_name}]"
    else:
        df = _read_csv_bytes(data)
    out_path = config.DATA_DIR / f"{ds_id}_{safe_stem(filename)}{suffix}"
    out_path.write_bytes(data)
    return register_dataframe(ds_id, display_name, out_path, sha, df)


def ingest_path(path: str | Path, name: str | None = None) -> dict[str, Any]:
    path = Path(path)
    return ingest_bytes(name or path.name, path.read_bytes(), name=name)


def load_dataset_frame(dataset: dict[str, Any]) -> pd.DataFrame:
    return read_dataframe(config.abs_path(dataset["path"]))


def canonical_csv(dataset: dict[str, Any], df: pd.DataFrame | None = None) -> Path:
    config.ensure_dirs()
    out = config.ARTIFACTS_DIR / "cache" / f"{dataset['id']}.csv"
    if out.exists() and out.stat().st_size > 0:
        return out
    if df is None:
        df = load_dataset_frame(dataset)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    return out


def _looks_like_date_strings(sample: pd.Series) -> bool:
    s = sample.astype(str).str.strip()
    if s.empty:
        return False
    has_sep = s.str.contains(r"[-/:]", regex=True).mean() >= 0.8
    has_digit = s.str.contains(r"\d", regex=True).mean() >= 0.9
    # Wajib ada >=2 kelompok angka (mis. 2024-01-15, 15/01/2024) supaya kode
    # pendek seperti "ST-01" tidak dianggap tanggal.
    has_groups = (s.str.count(r"\d+") >= 2).mean() >= 0.8
    return bool(has_sep and has_digit and has_groups)


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric = [c for c in df.select_dtypes(include=["number"]).columns]
    boolean = [c for c in df.select_dtypes(include=["bool"]).columns]
    datetime_cols: list[str] = []
    categorical: list[str] = []
    text: list[str] = []
    for col in df.columns:
        if col in numeric or col in boolean:
            continue
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(col)
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        if not pd.api.types.is_numeric_dtype(non_null):
            sample = non_null.head(200)
            name_hint = any(k in str(col).lower() for k in DATE_HINTS)
            if _looks_like_date_strings(sample):
                try:
                    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                    ratio = float(parsed.notna().mean())
                except Exception:
                    ratio = 0.0
                if ratio >= 0.9 and (name_hint or ratio >= 0.98):
                    datetime_cols.append(col)
                    continue
        nunique = int(non_null.nunique())
        total = max(len(non_null), 1)
        avg_len = float(non_null.astype(str).str.len().mean())
        if nunique <= 15 and (avg_len <= 35 or nunique / total < 0.2):
            categorical.append(col)
        elif avg_len >= 40 and nunique / total > 0.3:
            text.append(col)
        elif nunique <= 50:
            categorical.append(col)
        else:
            text.append(col)
    return {
        "numeric": numeric, "boolean": boolean, "datetime": datetime_cols,
        "categorical": categorical, "text": text,
    }


def is_id_like(name: str, s: pd.Series) -> bool:
    lname = str(name).lower()
    if lname in {"id", "no", "nomor", "kode", "code", "index"} or lname.endswith("_id") or lname.startswith("id_"):
        return True
    try:
        if pd.api.types.is_integer_dtype(s) and len(s) > 10:
            ratio = s.nunique() / max(s.notna().sum(), 1)
            return ratio > 0.98
    except Exception:
        pass
    return False


def quality_issues(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    n = len(df)
    if n == 0:
        return ["Dataset tidak memiliki baris data."]
    dup = int(df.duplicated().sum())
    if dup:
        issues.append(f"{dup} baris duplikat ({dup / n * 100:.1f}%).")
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        pct = nulls / n * 100
        if nulls == n:
            issues.append(f"Kolom '{col}' kosong seluruhnya — pertimbangkan untuk dihapus.")
        elif pct >= 30:
            issues.append(f"Kolom '{col}' memiliki {pct:.1f}% data kosong ({nulls} baris).")
        non_null = df[col].dropna()
        if 1 <= non_null.nunique() <= 1 and nulls < n and len(non_null) > 0:
            issues.append(f"Kolom '{col}' bernilai konstan — tidak informatif.")
    types = detect_column_types(df)
    for col in types["text"][:5]:
        nu = int(df[col].dropna().nunique())
        issues.append(f"Kolom teks '{col}' punya {nu:,} nilai unik — cocok untuk analisis teks/TF-IDF.")
    small = n < 30
    if small:
        issues.append(f"Dataset hanya {n} baris; hasil statistik/model belum stabil.")
    return issues


def missing_fraction(df: pd.DataFrame) -> float:
    cells = df.shape[0] * df.shape[1]
    if cells == 0:
        return 0.0
    return float(df.isna().sum().sum() / cells)


def _describe_numeric(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    if not numeric:
        return pd.DataFrame()
    sub = df[numeric].apply(pd.to_numeric, errors="coerce")
    desc = sub.describe().T
    return desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    total_null = int(df.isna().sum().sum())
    types = detect_column_types(df)
    columns = []
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        columns.append({
            "name": str(col),
            "dtype": str(s.dtype),
            "nulls": nulls,
            "null_pct": round(nulls / n_rows * 100, 2) if n_rows else 0.0,
            "unique": int(s.nunique(dropna=True)),
            "kind": (
                "numeric" if col in types["numeric"] else
                "boolean" if col in types["boolean"] else
                "datetime" if col in types["datetime"] else
                "text" if col in types["text"] else
                "categorical" if col in types["categorical"] else "other"
            ),
        })
    try:
        mem_mb = float(df.memory_usage(deep=True).sum()) / 1024**2
    except Exception:
        mem_mb = 0.0
    desc = _describe_numeric(df, types["numeric"][:40])
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "memory_mb": round(mem_mb, 3),
        "total_nulls": total_null,
        "missing_pct": round(total_null / (n_rows * n_cols) * 100, 2) if n_rows * n_cols else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
        "types": types,
        "numeric_describe": desc.round(3).to_dict(orient="index") if not desc.empty else {},
        "quality_issues": quality_issues(df),
    }


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n... [dipotong, total {len(text):,} karakter]"


def summarize_dataframe(df: pd.DataFrame, max_cols: int = 40, max_chars: int = 16000) -> str:
    n_rows, n_cols = df.shape
    types = detect_column_types(df)
    lines: list[str] = []
    lines.append(f"Jumlah baris: {n_rows:,}, jumlah kolom: {n_cols}")
    try:
        mem_mb = df.memory_usage(deep=True).sum() / 1024**2
        lines.append(f"Memori: {mem_mb:.1f} MB | duplikat baris: {int(df.duplicated().sum()):,} | sel kosong: {int(df.isna().sum().sum()):,}")
    except Exception:
        pass

    lines.append("\nTipe kolom:")
    for kind in ("numeric", "categorical", "datetime", "text", "boolean"):
        if types[kind]:
            lines.append(f"- {kind}: {', '.join(map(str, types[kind][:40]))}" +
                         (f" (+{len(types[kind]) - 40} lagi)" if len(types[kind]) > 40 else ""))

    lines.append("\nDaftar kolom & tipe data:")
    show_cols = list(df.columns[:max_cols])
    for col in show_cols:
        s = df[col]
        nulls = int(s.isna().sum())
        uniq = int(s.nunique(dropna=True))
        sample = s.dropna().head(2).astype(str).str.slice(0, 35).tolist()
        lines.append(f"- {col} ({s.dtype}) | kosong: {nulls} | unik: {uniq} | contoh: {sample}")
    if len(df.columns) > max_cols:
        lines.append(f"- ... {len(df.columns) - max_cols} kolom lain tidak ditampilkan.")

    lines.append("\nContoh 5 baris pertama:")
    head_cols = list(df.columns[: min(20, n_cols)])
    lines.append(_truncate(df[head_cols].head(5).to_string(index=False, max_colwidth=40), 4000))

    numeric = [c for c in types["numeric"] if c in show_cols][:25]
    if numeric:
        lines.append("\nStatistik deskriptif (numerik):")
        desc = _describe_numeric(df, numeric)
        lines.append(_truncate(desc.round(3).to_string(), 5000))

    cats = [c for c in types["categorical"] if c in show_cols][:8]
    if cats:
        lines.append("\nNilai kategori teratas:")
        for col in cats:
            counts = df[col].value_counts(dropna=False).head(6)
            top = ", ".join(f"{str(k)[:30]}={int(v)}" for k, v in counts.items())
            lines.append(f"- {col}: {top}")

    for col in types["text"][:3]:
        s = df[col].dropna().astype(str)
        if len(s):
            lens = s.str.len()
            lines.append(
                f"\nKolom teks '{col}': {len(s)} non-kosong, {s.nunique()} unik, "
                f"panjang rata-rata {lens.mean():.0f} karakter. Contoh: \"{s.iloc[0][:160]}\""
            )

    if len(numeric) >= 2:
        try:
            corr = df[numeric].apply(pd.to_numeric, errors="coerce").corr(numeric_only=True)
            pairs = []
            for i, a in enumerate(numeric):
                for b in numeric[i + 1:]:
                    v = corr.loc[a, b]
                    if pd.notna(v) and abs(v) >= 0.4:
                        pairs.append((abs(v), v, a, b))
            pairs.sort(reverse=True)
            if pairs:
                lines.append("\nKorelasi numerik kuat (|r| >= 0.4):")
                for _, v, a, b in pairs[:12]:
                    lines.append(f"- {a} vs {b}: r = {v:.3f}")
        except Exception:
            pass

    issues = quality_issues(df)
    if issues:
        lines.append("\nCatatan kualitas data:")
        lines.extend(f"- {i}" for i in issues[:15])

    return _truncate("\n".join(lines), max_chars)
