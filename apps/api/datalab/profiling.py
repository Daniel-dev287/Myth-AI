"""Profiling data: muat dataframe, ringkasan kolom, korelasi, `analyze_data`."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from file_tools import SandboxError, _ensure_parent_dir, _get_root, resolve_sandbox_path
from schemas import ToolResult

logger = logging.getLogger(__name__)

_ANALYSIS_EXTENSIONS = {".csv", ".xlsx", ".xls"}


_MAX_TOP_VALUES = 5


_MAX_CORRELATION_PAIRS = 10


class _AnalysisError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type
        self.message = message


def _round(value: Any, digits: int = 4) -> Optional[float]:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits)


_CURRENCY_TOKENS = (
    "revenue", "profit", "cost", "harga", "price", "penjualan", "pendapatan",
    "omzet", "gaji", "salary", "amount", "nilai",
)


def _format_metric(value: Optional[float], column_name: Optional[str] = None) -> Optional[str]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    is_currency = any(
        token in str(column_name or "").lower() for token in _CURRENCY_TOKENS
    )
    sign = "-" if number < 0 else ""
    magnitude = abs(number)
    if abs(number - round(number)) < 0.005:
        exact_num = f"{abs(int(round(number))):,}".replace(",", ".")
    else:
        exact_num = f"{abs(number):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if not is_currency:
        return sign + exact_num
    prefix = "Rp " + sign
    if magnitude >= 1e12:
        scaled, unit = number / 1e12, "triliun"
    elif magnitude >= 1e9:
        scaled, unit = number / 1e9, "miliar"
    elif magnitude >= 1e6:
        scaled, unit = number / 1e6, "juta"
    else:
        return prefix + exact_num
    short = f"{abs(scaled):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    short = short.rstrip("0").rstrip(",")
    return f"{prefix}{short} {unit}"


def _json_scalar(value: Any, pd: Any) -> Any:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _round(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return _round(value)
    if isinstance(value, (bool, int, str)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _load_dataframe(path: Path, sheet: Optional[str], max_rows: int) -> Tuple[Any, Optional[str], List[str]]:
    import pandas as pd

    ext = path.suffix.lower()
    if ext not in _ANALYSIS_EXTENSIONS:
        raise _AnalysisError(
            "unsupported_format",
            f"Format '{ext}' tidak didukung untuk analisis (csv/xlsx/xls).",
        )

    if ext == ".csv":
        if sheet not in (None, ""):
            raise _AnalysisError("invalid_arguments", "Parameter 'sheet' hanya untuk file Excel.")
        try:
            df = pd.read_csv(path, nrows=max_rows + 1)
        except Exception as exc:
            raise _AnalysisError("invalid_data", f"Gagal membaca CSV: {exc}") from exc
        selected = None
        available: List[str] = []
    else:
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        try:
            with pd.ExcelFile(path, engine=engine) as workbook:
                available = [str(name) for name in workbook.sheet_names]
            if not available:
                raise _AnalysisError("empty_data", "File Excel tidak memiliki sheet.")
            selected = str(sheet).strip() if sheet not in (None, "") else available[0]
            if selected not in available:
                raise _AnalysisError(
                    "invalid_arguments",
                    f"Sheet '{selected}' tidak ditemukan. Sheet tersedia: {', '.join(available)}",
                )
            df = pd.read_excel(path, sheet_name=selected, engine=engine, nrows=max_rows + 1)
        except _AnalysisError:
            raise
        except ImportError:
            raise
        except Exception as exc:
            raise _AnalysisError("invalid_data", f"Gagal membaca Excel: {exc}") from exc

    df.columns = [str(col) for col in df.columns]
    if len(df) > max_rows:
        raise _AnalysisError(
            "too_many_rows",
            f"Data melebihi batas {max_rows} baris (MAX_ANALYSIS_ROWS). "
            "Naikkan batas di .env atau filter datanya dulu.",
        )
    return df, selected, available


def _resolve_and_load(
    path: str,
    sheet: Optional[str],
    root: Optional[Path],
) -> Tuple[Path, Path, Any, Optional[str], List[str]]:
    # Lewat facade analysis_tools supaya patch("analysis_tools.get_settings") tetap berlaku.
    import analysis_tools

    settings = analysis_tools.get_settings()
    base = _get_root(root)
    target = resolve_sandbox_path(path, base)
    if not target.is_file():
        raise _AnalysisError("not_found", f"File '{path}' tidak ditemukan.")
    max_rows = int(settings.max_analysis_rows)
    df, selected, available = _load_dataframe(target, sheet, max_rows)
    return base, target, df, selected, available


def _find_datetime_columns(df: Any, pd: Any) -> List[str]:
    cols: List[str] = [str(c) for c in df.select_dtypes(include=["datetime", "datetimetz"]).columns]
    for col in df.columns:
        if str(col) in cols:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        sample = series.astype(str).head(50)
        if sample.str.contains(r"[-/:]", regex=True).mean() < 0.8:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            cols.append(str(col))
    return cols


def _numeric_stats(series: Any, pd: Any) -> Optional[Dict[str, Any]]:
    clean = series.dropna()
    if clean.empty:
        return None
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = int(((clean < lower) | (clean > upper)).sum())
    return {
        "count": int(clean.count()),
        "mean": _round(clean.mean()),
        "std": _round(clean.std()),
        "min": _round(clean.min()),
        "q1": _round(q1),
        "median": _round(clean.median()),
        "q3": _round(q3),
        "max": _round(clean.max()),
        "iqr": _round(iqr),
        "outliers": outliers,
        "skew": _round(clean.skew()) if len(clean) >= 3 else None,
        "sum": _round(clean.sum()),
    }


def _column_profile(df: Any, col: Any, pd: Any) -> Dict[str, Any]:
    series = df[col]
    total = len(series)
    missing = int(series.isna().sum())
    non_null = int(series.notna().sum())
    profile: Dict[str, Any] = {
        "name": str(col),
        "dtype": str(series.dtype),
        "non_null": non_null,
        "missing": missing,
        "missing_pct": round(missing / total * 100, 2) if total else 0.0,
        "unique": int(series.nunique(dropna=True)),
    }
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        stats = _numeric_stats(series, pd)
        if stats is not None:
            profile["stats"] = stats
    else:
        counts = series.dropna().astype(str).value_counts().head(_MAX_TOP_VALUES)
        denom = non_null or 1
        profile["top_values"] = [
            {
                "value": str(idx)[:80],
                "count": int(cnt),
                "pct": round(int(cnt) / denom * 100, 2),
            }
            for idx, cnt in counts.items()
        ]
    return profile


def _correlation_pairs(df: Any, pd: Any) -> List[Dict[str, Any]]:
    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric[[c for c in numeric.columns if not pd.api.types.is_bool_dtype(numeric[c])]]
    cols = list(numeric.columns)
    pairs: List[Dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            subset = numeric[[cols[i], cols[j]]].dropna()
            if len(subset) < 3:
                continue
            corr = subset[cols[i]].corr(subset[cols[j]])
            if corr is None or pd.isna(corr):
                continue
            pairs.append({
                "column_a": str(cols[i]),
                "column_b": str(cols[j]),
                "pearson": _round(corr),
            })
    pairs.sort(key=lambda item: abs(item.get("pearson") or 0.0), reverse=True)
    return pairs[:_MAX_CORRELATION_PAIRS]


def _build_profile(
    df: Any,
    target: Path,
    selected: Optional[str],
    available: List[str],
    pd: Any,
) -> Dict[str, Any]:
    columns = [_column_profile(df, col, pd) for col in df.columns]
    numeric_cols = [
        str(c) for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    datetime_cols = _find_datetime_columns(df, pd)
    categorical_cols = [
        str(c) for c in df.columns
        if str(c) not in numeric_cols and str(c) not in datetime_cols
    ]
    numeric_summary: Dict[str, Any] = {}
    for item in columns:
        stats = item.get("stats")
        if stats:
            numeric_summary[item["name"]] = {
                key: stats.get(key) for key in ("count", "mean", "std", "min", "max", "median")
            }

    total_cells = int(df.shape[0] * df.shape[1])
    missing_cells = int(df.isna().sum().sum())
    quality = {
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100, 2) if total_cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1],
        "columns_with_missing": [str(c) for c in df.columns if int(df[c].isna().sum()) > 0],
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
    }
    overview = {
        "file": str(target.name),
        "sheet": selected,
        "available_sheets": available,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2),
        "column_names": [str(c) for c in df.columns],
        "numeric_summary": numeric_summary,
    }
    return {
        "overview": overview,
        "quality": quality,
        "columns": columns,
        "correlations": _correlation_pairs(df, pd),
    }


def analyze_data(
    path: str,
    root: Optional[Path] = None,
    chart: bool = False,
    sheet: Optional[str] = None,
) -> ToolResult:
    try:
        base, target, df, selected, available = _resolve_and_load(path, sheet, root)
        if df.empty:
            return ToolResult.failure("empty_data", f"File '{path}' tidak berisi data.")

        import pandas as pd

        data = _build_profile(df, target, selected, available, pd)
        chart_path = None
        if chart:
            # Impor lokal untuk memutus ketergantungan melingkar profiling <-> visualization.
            from datalab.visualization import _make_chart

            chart_path = _make_chart(df, target, base)
        if chart_path:
            data["chart_path"] = chart_path

        metadata = {"file": str(target.name), "rows": int(len(df))}
        if selected:
            metadata["sheet"] = selected
        return ToolResult.success(data, metadata=metadata)
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except _AnalysisError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except ImportError as exc:
        return ToolResult.failure("missing_dependency", f"Library analisis belum terpasang: {exc}")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal analisis data: {exc}")
