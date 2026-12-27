import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import get_settings
from file_tools import SandboxError, _ensure_parent_dir, _get_root, resolve_sandbox_path
from schemas import ToolResult

logger = logging.getLogger(__name__)

_ANALYSIS_EXTENSIONS = {".csv", ".xlsx", ".xls"}
_FILTER_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "contains"}
_AGG_FUNCTIONS = {"sum", "mean", "count", "min", "max", "median"}
_MAX_TOP_VALUES = 5
_MAX_CORRELATION_PAIRS = 10
_EXPORT_EXTENSIONS = {".csv", ".xlsx"}
_PLOT_TYPES = {"bar", "line", "scatter", "histogram", "box", "pie", "corr_heatmap"}
_PLOT_AGG_FUNCTIONS = {"sum", "mean", "count", "min", "max", "median"}
_BAR_MAX_BARS = 20
_PIE_MAX_SLICES = 8
_BOX_MAX_GROUPS = 12
_SCATTER_MAX_POINTS = 5000
_STATS_METHODS = {
    "summary",
    "t_test",
    "anova",
    "correlation",
    "regression",
    "chi_square",
    "normality",
}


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
    settings = get_settings()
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


def _apply_filter(
    df: Any,
    pd: Any,
    column: str,
    operator: str,
    value: Any,
) -> Any:
    if column not in df.columns:
        available_cols = ", ".join(str(c) for c in df.columns)
        raise _AnalysisError(
            "invalid_arguments",
            f"Kolom filter '{column}' tidak ditemukan. Kolom tersedia: {available_cols}",
        )
    op = str(operator or "==").strip().lower()
    if op not in _FILTER_OPERATORS:
        raise _AnalysisError("invalid_arguments", f"Operator filter tidak didukung: '{op}'.")

    series = df[column]
    if op == "contains":
        mask = series.astype(str).str.contains(str(value), case=False, na=False, regex=False)
        return df[mask].copy()

    target = value
    if pd.api.types.is_bool_dtype(series):
        if isinstance(value, bool):
            target = value
        else:
            low = str(value).strip().lower()
            if low in ("true", "1", "ya"):
                target = True
            elif low in ("false", "0", "tidak"):
                target = False
            else:
                raise _AnalysisError("invalid_arguments", f"Nilai filter '{value}' bukan boolean.")
    elif pd.api.types.is_numeric_dtype(series):
        try:
            target = float(value)
        except (TypeError, ValueError) as exc:
            raise _AnalysisError(
                "invalid_arguments",
                f"Nilai filter '{value}' bukan angka untuk kolom numerik '{column}'.",
            ) from exc
    elif pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise _AnalysisError("invalid_arguments", f"Nilai filter '{value}' bukan tanggal yang valid.")
        target = parsed
    else:
        target = str(value)

    try:
        if op == "==":
            mask = series == target
        elif op == "!=":
            mask = series != target
        elif op == ">":
            mask = series > target
        elif op == ">=":
            mask = series >= target
        elif op == "<":
            mask = series < target
        else:
            mask = series <= target
    except (TypeError, ValueError) as exc:
        raise _AnalysisError(
            "invalid_arguments",
            f"Filter '{op}' dengan nilai '{value}' tidak cocok untuk kolom '{column}'.",
        ) from exc
    mask = mask.fillna(False)
    return df[mask].copy()


def _validate_agg_series(pd: Any, series: Any, func: str, column: str) -> None:
    if func in ("sum", "mean", "median") and not pd.api.types.is_numeric_dtype(series):
        raise _AnalysisError(
            "invalid_arguments",
            f"agg_func '{func}' butuh kolom numerik; kolom '{column}' bertipe {series.dtype}.",
        )


def _run_query(
    df: Any,
    pd: Any,
    *,
    filter_column: Optional[str],
    filter_operator: Optional[str],
    filter_value: Any,
    group_by: Optional[str],
    agg_column: Optional[str],
    agg_func: Optional[str],
    sort_by: Optional[str],
    ascending: bool,
) -> Tuple[Any, Any]:
    filtered = df
    if filter_column not in (None, ""):
        if filter_value is None:
            raise _AnalysisError("invalid_arguments", "filter_value wajib diisi jika filter_column diberikan.")
        filtered = _apply_filter(
            df,
            pd,
            str(filter_column),
            str(filter_operator or "=="),
            filter_value,
        )

    agg_col_name: Optional[str] = None
    agg_name: Optional[str] = None
    if group_by not in (None, ""):
        group_col = str(group_by)
        if group_col not in filtered.columns:
            available_cols = ", ".join(str(c) for c in filtered.columns)
            raise _AnalysisError(
                "invalid_arguments",
                f"Kolom group_by '{group_col}' tidak ditemukan. Kolom tersedia: {available_cols}",
            )
        func = str(agg_func or "").strip().lower()
        if agg_column not in (None, ""):
            agg_col = str(agg_column)
            if agg_col not in filtered.columns:
                available_cols = ", ".join(str(c) for c in filtered.columns)
                raise _AnalysisError(
                    "invalid_arguments",
                    f"Kolom agg_column '{agg_col}' tidak ditemukan. Kolom tersedia: {available_cols}",
                )
            if not func:
                func = "mean"
            if func not in _AGG_FUNCTIONS:
                raise _AnalysisError(
                    "invalid_arguments",
                    f"agg_func tidak didukung: '{func}'. Pilih: {', '.join(sorted(_AGG_FUNCTIONS))}.",
                )
            _validate_agg_series(pd, filtered[agg_col], func, agg_col)
            agg_col_name = agg_col
            agg_name = f"{func}_{agg_col}"
            aggregated = filtered.groupby(group_col, dropna=False)[agg_col].agg(func).reset_index()
            aggregated.columns = [group_col, agg_name]
            result = aggregated
        else:
            if func and func not in ("count", "size"):
                raise _AnalysisError(
                    "invalid_arguments",
                    "agg_column wajib diisi untuk agg_func selain count.",
                )
            result = filtered.groupby(group_col, dropna=False).size().reset_index(name="count")
    elif agg_column not in (None, ""):
        agg_col = str(agg_column)
        if agg_col not in filtered.columns:
            available_cols = ", ".join(str(c) for c in filtered.columns)
            raise _AnalysisError(
                "invalid_arguments",
                f"Kolom agg_column '{agg_col}' tidak ditemukan. Kolom tersedia: {available_cols}",
            )
        func = str(agg_func or "mean").strip().lower()
        if func not in _AGG_FUNCTIONS:
            raise _AnalysisError(
                "invalid_arguments",
                f"agg_func tidak didukung: '{func}'. Pilih: {', '.join(sorted(_AGG_FUNCTIONS))}.",
            )
        _validate_agg_series(pd, filtered[agg_col], func, agg_col)
        agg_col_name = agg_col
        agg_name = f"{func}_{agg_col}"
        value = filtered[agg_col].agg(func) if not filtered.empty else None
        result = pd.DataFrame([{agg_name: value}])
    else:
        result = filtered.copy()

    if sort_by not in (None, ""):
        sort_col = str(sort_by)
        if sort_col not in result.columns:
            if agg_col_name and agg_name and sort_col == agg_col_name and agg_name in result.columns:
                sort_col = agg_name
        if sort_col not in result.columns:
            available_cols = ", ".join(str(c) for c in result.columns)
            raise _AnalysisError(
                "invalid_arguments",
                f"Kolom sort_by '{sort_col}' tidak ada di hasil. Kolom tersedia: {available_cols}",
            )
        result = result.sort_values(
            by=sort_col,
            ascending=bool(ascending),
            kind="mergesort",
            na_position="last",
        )

    return filtered, result


def _dataframe_records(df: Any, pd: Any) -> List[Dict[str, Any]]:
    return [
        {str(col): _json_scalar(value, pd) for col, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def _export_result(result: Any, save_to: str, base: Path) -> str:
    raw = str(save_to).strip()
    candidate = Path(raw)
    if len(candidate.parts) == 1:
        candidate = Path("exports") / candidate
    target = resolve_sandbox_path(str(candidate), base)
    ext = target.suffix.lower()
    if ext not in _EXPORT_EXTENSIONS:
        raise _AnalysisError(
            "invalid_arguments",
            f"Format save_to '{ext}' tidak didukung. Gunakan .csv atau .xlsx.",
        )
    if target.exists() and target.is_dir():
        raise _AnalysisError("invalid_arguments", f"Target save_to '{candidate}' adalah direktori.")
    _ensure_parent_dir(base, target.parent, True)
    if ext == ".csv":
        result.to_csv(target, index=False)
    else:
        result.to_excel(target, index=False, engine="openpyxl")
    return str(target.relative_to(base))


def query_data(
    path: str,
    sheet: Optional[str] = None,
    filter_column: Optional[str] = None,
    filter_operator: Optional[str] = None,
    filter_value: Any = None,
    group_by: Optional[str] = None,
    agg_column: Optional[str] = None,
    agg_func: Optional[str] = None,
    sort_by: Optional[str] = None,
    ascending: bool = True,
    limit: int = 20,
    save_to: Optional[str] = None,
    root: Optional[Path] = None,
) -> ToolResult:
    try:
        try:
            limit_int = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failure("invalid_arguments", "limit harus integer.")
        if limit_int < 1 or limit_int > 100:
            return ToolResult.failure("invalid_arguments", "limit harus di rentang 1..100.")

        base, target, df, selected, available = _resolve_and_load(path, sheet, root)
        if df.empty:
            return ToolResult.failure("empty_data", f"File '{path}' tidak berisi data.")

        import pandas as pd

        filtered, full_result = _run_query(
            df,
            pd,
            filter_column=filter_column,
            filter_operator=filter_operator,
            filter_value=filter_value,
            group_by=group_by,
            agg_column=agg_column,
            agg_func=agg_func,
            sort_by=sort_by,
            ascending=ascending,
        )
        preview = full_result.head(limit_int)
        rows_result = int(len(full_result))

        data: Dict[str, Any] = {
            "overview": {
                "file": str(target.name),
                "sheet": selected,
                "available_sheets": available,
                "rows_source": int(len(df)),
            },
            "rows_matched": int(len(filtered)),
            "rows_result": rows_result,
            "columns": [str(c) for c in full_result.columns],
            "rows": _dataframe_records(preview, pd),
            "truncated": rows_result > len(preview),
        }

        metadata: Dict[str, Any] = {
            "file": str(target.name),
            "rows_source": int(len(df)),
            "rows_result": rows_result,
        }
        if save_to not in (None, ""):
            save_path = str(save_to).strip()
            saved_path = _export_result(full_result, save_path, base)
            data["saved_path"] = saved_path
            data["rows_saved"] = rows_result
            metadata["saved_path"] = saved_path

        return ToolResult.success(data, metadata=metadata)
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except _AnalysisError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except ImportError as exc:
        return ToolResult.failure("missing_dependency", f"Library analisis belum terpasang: {exc}")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal query data: {exc}")


def _make_chart(df: Any, source: Path, base: Path) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib belum terpasang; grafik dilewati.")
        return None

    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        return None

    try:
        truncated = len(numeric) > 200
        plot_df = numeric.head(200) if truncated else numeric
        fig, ax = plt.subplots(figsize=(8, 4.5))
        cols = list(plot_df.columns)[:6]
        plot_df[cols].plot(ax=ax, kind="bar", legend=False)
        title = f"Analisis: {source.name}"
        if truncated:
            title += " (200 baris pertama)"
        ax.set_title(title)
        ax.set_ylabel("Nilai")
        fig.tight_layout()

        out_dir = base / "charts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{source.stem}_chart.png"
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return f"charts/{out_path.name}"
    except Exception as exc:
        logger.warning("Gagal membuat grafik: %s", exc)
        return None


def _matplotlib_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise _AnalysisError("missing_dependency", f"matplotlib belum terpasang: {exc}") from exc


def _safe_stem(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return safe or "data"


def _chart_output_path(base: Path, source: Path, suffix: str) -> Path:
    filename = f"{_safe_stem(source.stem)}_{_safe_stem(suffix)}.png"
    target = resolve_sandbox_path(f"charts/{filename}", base)
    _ensure_parent_dir(base, target.parent, True)
    return target


def _require_column(df: Any, column: Optional[str], arg_name: str) -> str:
    if column in (None, ""):
        raise _AnalysisError("invalid_arguments", f"Parameter '{arg_name}' wajib diisi untuk grafik ini.")
    col = str(column)
    if col not in df.columns:
        available = ", ".join(str(c) for c in df.columns)
        raise _AnalysisError(
            "invalid_arguments",
            f"Kolom {arg_name} '{col}' tidak ditemukan. Kolom tersedia: {available}",
        )
    return col


def _require_numeric_column(df: Any, pd: Any, column: str) -> Any:
    series = df[column]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise _AnalysisError(
            "invalid_arguments",
            f"Kolom '{column}' harus numerik; tipenya {series.dtype}.",
        )
    return series


def _try_to_datetime(series: Any, pd: Any) -> Optional[Any]:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    non_null = series.dropna()
    if non_null.empty:
        return None
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return None
    sample = non_null.astype(str).head(50)
    if sample.str.contains(r"[-/:]", regex=True).mean() < 0.8:
        return None
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        try:
            parsed = pd.to_datetime(series, errors="coerce")
        except Exception:
            return None
    if parsed.notna().sum() / max(len(non_null), 1) >= 0.8:
        return parsed
    return None


def _aggregate_for_plot(
    df: Any,
    pd: Any,
    x_col: str,
    y_col: Optional[str],
    agg: str,
) -> Tuple[Any, str, int]:
    if agg == "count":
        work = df[[x_col]].dropna(subset=[x_col])
        if work.empty:
            raise _AnalysisError("empty_data", "Tidak ada nilai x yang valid untuk diplot.")
        grouped = work.groupby(x_col).size().reset_index(name="count")
        return grouped, "count", int(len(work))

    if not y_col:
        raise _AnalysisError("invalid_arguments", f"Parameter 'y_column' wajib diisi untuk agg '{agg}'.")
    _require_numeric_column(df, pd, y_col)
    work = df[[x_col, y_col]].dropna(subset=[x_col, y_col])
    if work.empty:
        raise _AnalysisError("empty_data", "Tidak ada baris valid untuk diplot setelah membuang nilai kosong.")
    grouped = work.groupby(x_col)[y_col].agg(agg).reset_index()
    value_name = f"{agg}_{y_col}"
    grouped.columns = [x_col, value_name]
    return grouped, value_name, int(len(work))


def _series_preview(labels: List[Any], values: List[Any], pd: Any, limit: int = 12) -> Dict[str, Any]:
    pairs = [
        {"label": str(label)[:80], "value": _json_scalar(value, pd)}
        for label, value in zip(labels, values)
    ]
    return {"items": pairs[:limit], "truncated": len(pairs) > limit}


def plot_data(
    path: str,
    chart_type: str = "bar",
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    agg: Optional[str] = None,
    title: Optional[str] = None,
    sheet: Optional[str] = None,
    root: Optional[Path] = None,
) -> ToolResult:
    plt = None
    fig = None
    try:
        ctype = str(chart_type or "bar").strip().lower()
        if ctype not in _PLOT_TYPES:
            raise _AnalysisError(
                "invalid_arguments",
                f"chart_type tidak didukung: '{ctype}'. Pilih: {', '.join(sorted(_PLOT_TYPES))}.",
            )
        agg_val = str(agg).strip().lower() if agg not in (None, "") else None
        if agg_val is not None and agg_val not in _PLOT_AGG_FUNCTIONS:
            raise _AnalysisError(
                "invalid_arguments",
                f"agg tidak didukung: '{agg_val}'. Pilih: {', '.join(sorted(_PLOT_AGG_FUNCTIONS))}.",
            )

        base, target, df, selected, available = _resolve_and_load(path, sheet, root)
        if df.empty:
            return ToolResult.failure("empty_data", f"File '{path}' tidak berisi data.")

        import pandas as pd

        plt = _matplotlib_pyplot()
        title_text = str(title).strip()[:200] if title not in (None, "") else ""
        data: Dict[str, Any] = {
            "file": str(target.name),
            "sheet": selected,
            "available_sheets": available,
            "chart_type": ctype,
            "chart_path": None,
        }

        if ctype == "corr_heatmap":
            numeric_cols = [
                str(c) for c in df.select_dtypes(include=[np.number]).columns
                if not pd.api.types.is_bool_dtype(df[c])
            ]
            if len(numeric_cols) < 2:
                raise _AnalysisError(
                    "invalid_data",
                    "corr_heatmap butuh minimal 2 kolom numerik.",
                )
            corr = df[numeric_cols].corr(numeric_only=True)
            valid_cols = [c for c in numeric_cols if int(corr[c].notna().sum()) >= 2]
            if len(valid_cols) < 2:
                raise _AnalysisError(
                    "invalid_data",
                    "Butuh minimal 2 kolom numerik bervariasi untuk corr_heatmap.",
                )
            corr = corr.loc[valid_cols, valid_cols].fillna(0.0)
            size = max(6.0, min(14.0, len(valid_cols) * 0.75 + 2.0))
            fig, ax = plt.subplots(figsize=(size, max(4.5, size * 0.75)))
            image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
            ax.set_xticks(range(len(valid_cols)))
            ax.set_xticklabels(valid_cols, rotation=45, ha="right")
            ax.set_yticks(range(len(valid_cols)))
            ax.set_yticklabels(valid_cols)
            ax.set_title(title_text or f"Korelasi Pearson: {target.name}")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            for i in range(len(valid_cols)):
                for j in range(len(valid_cols)):
                    ax.text(
                        j, i, f"{corr.values[i, j]:.2f}",
                        ha="center", va="center", fontsize=8, color="#111111",
                    )
            data["rows_used"] = int(len(df))
            data["columns"] = valid_cols
            data["top_correlations"] = _correlation_pairs(df[valid_cols], pd)[:5]
            suffix = f"corr_heatmap_{len(valid_cols)}cols"
        elif ctype == "histogram":
            x_col = _require_column(df, x_column, "x_column")
            series = _require_numeric_column(df, pd, x_col).dropna()
            if series.empty:
                raise _AnalysisError("empty_data", f"Kolom '{x_col}' tidak punya nilai numerik untuk histogram.")
            n = int(len(series))
            bins = max(3, min(50, int(round(math.sqrt(n)))))
            mean = float(series.mean())
            median = float(series.median())
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(series.astype(float), bins=bins, color="#4C78A8", edgecolor="white")
            ax.axvline(mean, color="#E45756", linestyle="--", linewidth=1.5, label=f"Mean: {mean:.2f}")
            ax.axvline(median, color="#54A24B", linestyle=":", linewidth=1.5, label=f"Median: {median:.2f}")
            ax.legend()
            ax.set_xlabel(x_col)
            ax.set_ylabel("Frekuensi")
            ax.set_title(title_text or f"Histogram: {x_col} ({target.name})")
            data.update({
                "x_column": x_col,
                "y_column": None,
                "rows_used": n,
                "summary": {
                    "count": n,
                    "mean": _round(mean),
                    "median": _round(median),
                    "std": _round(series.std()),
                    "min": _round(series.min()),
                    "max": _round(series.max()),
                },
            })
            suffix = f"histogram_{x_col}"
        elif ctype in ("bar", "line", "pie"):
            x_col = _require_column(df, x_column, "x_column")
            y_col = str(y_column) if y_column not in (None, "") else None
            if y_col:
                _require_column(df, y_col, "y_column")
                _require_numeric_column(df, pd, y_col)
            agg_use = agg_val or ("sum" if y_col else "count")
            if agg_use not in _PLOT_AGG_FUNCTIONS:
                raise _AnalysisError(
                    "invalid_arguments",
                    f"agg tidak didukung: '{agg_use}'. Pilih: {', '.join(sorted(_PLOT_AGG_FUNCTIONS))}.",
                )
            agg_df, value_col, valid_rows = _aggregate_for_plot(df, pd, x_col, y_col, agg_use)
            if agg_df.empty:
                raise _AnalysisError("empty_data", "Hasil agregasi kosong; tidak ada data untuk diplot.")

            if ctype == "bar":
                dt = _try_to_datetime(agg_df[x_col], pd)
                if dt is not None:
                    agg_df = agg_df.assign(_order=dt).dropna(subset=["_order"]).sort_values("_order")
                else:
                    agg_df = agg_df.sort_values(value_col, ascending=False, kind="mergesort")
                if agg_df.empty:
                    raise _AnalysisError("empty_data", "Tidak ada nilai x tanggal yang valid untuk bar chart.")
                groups_total = int(len(agg_df))
                truncated = groups_total > _BAR_MAX_BARS
                if truncated:
                    agg_df = agg_df.tail(_BAR_MAX_BARS) if dt is not None else agg_df.head(_BAR_MAX_BARS)
                labels = agg_df[x_col].astype(str).tolist()
                values = agg_df[value_col].tolist()
                fig, ax = plt.subplots(figsize=(max(8.0, min(14.0, len(labels) * 0.6 + 2.0)), 4.8))
                positions = list(range(len(labels)))
                ax.bar(positions, values, color="#4C78A8")
                ax.set_xticks(positions)
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_xlabel(x_col)
                ax.set_ylabel(value_col)
                ax.set_title(title_text or f"{agg_use}: {y_col or 'rows'} per {x_col}")
                data.update({
                    "x_column": x_col,
                    "y_column": y_col,
                    "agg": agg_use,
                    "value_column": value_col,
                    "rows_used": valid_rows,
                    "groups_total": groups_total,
                    "groups_plotted": len(labels),
                    "truncated": truncated,
                    "series_preview": _series_preview(labels, values, pd),
                })
                suffix = f"bar_{x_col}"
            elif ctype == "line":
                if not y_col:
                    raise _AnalysisError("invalid_arguments", "line chart butuh parameter 'y_column'.")
                if agg_use == "count":
                    raise _AnalysisError("invalid_arguments", "line chart tidak mendukung agg='count' tanpa nilai y.")
                dt = _try_to_datetime(agg_df[x_col], pd)
                fig, ax = plt.subplots(figsize=(9, 4.8))
                if dt is not None:
                    ordered = agg_df.assign(_order=dt).dropna(subset=["_order"]).sort_values("_order")
                    if ordered.empty:
                        raise _AnalysisError("empty_data", "Tidak ada nilai x tanggal yang valid untuk line chart.")
                    labels = ordered[x_col].astype(str).tolist()
                    values = ordered[value_col].tolist()
                    ax.plot(ordered["_order"], values, marker="o" if len(values) <= 30 else None,
                            linewidth=1.5, color="#4C78A8")
                    fig.autofmt_xdate()
                else:
                    ordered = agg_df.sort_values(x_col, kind="mergesort")
                    labels = ordered[x_col].astype(str).tolist()
                    values = ordered[value_col].tolist()
                    positions = list(range(len(values)))
                    ax.plot(positions, values, marker="o" if len(values) <= 30 else None,
                            linewidth=1.5, color="#4C78A8")
                    if len(labels) <= 30:
                        ax.set_xticks(positions)
                        ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_xlabel(x_col)
                ax.set_ylabel(value_col)
                ax.set_title(title_text or f"Line: {value_col} per {x_col}")
                preview = _series_preview(labels, values, pd, limit=6)
                if len(values) > 12:
                    tail = [
                        {"label": str(l)[:80], "value": _json_scalar(v, pd)}
                        for l, v in list(zip(labels, values))[-6:]
                    ]
                    preview["tail"] = tail
                data.update({
                    "x_column": x_col,
                    "y_column": y_col,
                    "agg": agg_use,
                    "value_column": value_col,
                    "rows_used": valid_rows,
                    "points": len(values),
                    "series_preview": preview,
                })
                suffix = f"line_{x_col}"
            else:
                values_num = pd.to_numeric(agg_df[value_col], errors="coerce").dropna()
                if values_num.empty:
                    raise _AnalysisError("invalid_data", "Pie chart butuh nilai numerik.")
                if bool((values_num < 0).any()):
                    raise _AnalysisError("invalid_arguments", "Pie chart tidak mendukung nilai negatif.")
                total = float(values_num.sum())
                if total <= 0:
                    raise _AnalysisError("invalid_data", "Total nilai pie chart harus lebih dari 0.")
                agg_df = agg_df.loc[values_num.index].copy()
                agg_df[value_col] = pd.to_numeric(agg_df[value_col])
                agg_df = agg_df.sort_values(value_col, ascending=False, kind="mergesort")
                groups_total = int(len(agg_df))
                truncated = groups_total > _PIE_MAX_SLICES
                if truncated:
                    top = agg_df.head(_PIE_MAX_SLICES).copy()
                    rest = float(agg_df.iloc[_PIE_MAX_SLICES:][value_col].sum())
                    rest_row = pd.DataFrame({x_col: ["Lainnya"], value_col: [rest]})
                    slice_df = pd.concat([top, rest_row], ignore_index=True)
                else:
                    slice_df = agg_df
                labels = slice_df[x_col].astype(str).tolist()
                values = slice_df[value_col].tolist()
                fig, ax = plt.subplots(figsize=(7.5, 5.0))
                ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90,
                       colors=plt.cm.tab10.colors[:len(values)] if len(values) <= 10 else None)
                ax.axis("equal")
                ax.set_title(title_text or f"Pie: {value_col} per {x_col}")
                data.update({
                    "x_column": x_col,
                    "y_column": y_col,
                    "agg": agg_use,
                    "value_column": value_col,
                    "rows_used": valid_rows,
                    "groups_total": groups_total,
                    "groups_plotted": len(labels),
                    "truncated": truncated,
                    "series_preview": _series_preview(labels, values, pd),
                })
                suffix = f"pie_{x_col}"
        elif ctype == "scatter":
            x_col = _require_column(df, x_column, "x_column")
            y_col = _require_column(df, y_column, "y_column")
            y_series = _require_numeric_column(df, pd, y_col)
            x_dt = _try_to_datetime(df[x_col], pd)
            if x_dt is None:
                _require_numeric_column(df, pd, x_col)
                work = df[[x_col, y_col]].dropna()
                x_values = work[x_col]
            else:
                work = pd.DataFrame({x_col: x_dt, y_col: y_series}).dropna()
                x_values = work[x_col]
            if work.empty:
                raise _AnalysisError("empty_data", "Tidak ada baris valid untuk scatter (setelah membuang nilai kosong).")
            total_points = int(len(work))
            truncated = total_points > _SCATTER_MAX_POINTS
            if truncated:
                work = work.head(_SCATTER_MAX_POINTS)
                x_values = x_values.head(_SCATTER_MAX_POINTS)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(x_values, work[y_col], alpha=0.65, s=24, color="#4C78A8")
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(title_text or f"Scatter: {y_col} vs {x_col}")
            if x_dt is not None:
                fig.autofmt_xdate()
            corr_val = None
            if x_dt is None:
                pair = pd.to_numeric(work[x_col], errors="coerce").to_frame().join(work[y_col])
                if len(pair.dropna()) >= 3:
                    corr_val = _round(pair.dropna().iloc[:, 0].corr(pair.dropna().iloc[:, 1]))
            data.update({
                "x_column": x_col,
                "y_column": y_col,
                "rows_used": total_points,
                "points_plotted": int(len(work)),
                "truncated": truncated,
                "pearson": corr_val,
            })
            suffix = f"scatter_{x_col}_{y_col}"
        else:
            y_col = _require_column(df, y_column, "y_column")
            _require_numeric_column(df, pd, y_col)
            x_col = str(x_column) if x_column not in (None, "") else None
            if x_col:
                _require_column(df, x_col, "x_column")
                work = df[[x_col, y_col]].dropna()
                if work.empty:
                    raise _AnalysisError("empty_data", "Tidak ada baris valid untuk box plot.")
                counts = work.groupby(x_col).size().sort_values(ascending=False)
                groups_total = int(len(counts))
                truncated = groups_total > _BOX_MAX_GROUPS
                keep = list(counts.head(_BOX_MAX_GROUPS).index)
                ordered_groups = [g for g in sorted(keep, key=str)]
                labels = [str(g) for g in ordered_groups]
                datasets = [work.loc[work[x_col] == g, y_col].to_numpy() for g in ordered_groups]
                group_summaries = []
                for label, arr in zip(labels, datasets):
                    series_arr = pd.Series(arr)
                    group_summaries.append({
                        "group": label[:80],
                        "count": int(series_arr.count()),
                        "median": _round(series_arr.median()),
                        "q1": _round(series_arr.quantile(0.25)),
                        "q3": _round(series_arr.quantile(0.75)),
                    })
                rows_used = int(len(work))
                preview = {"groups": group_summaries[:12], "truncated": len(group_summaries) > 12}
            else:
                series = df[y_col].dropna()
                if series.empty:
                    raise _AnalysisError("empty_data", f"Kolom '{y_col}' tidak punya nilai untuk box plot.")
                labels = [y_col]
                datasets = [series.to_numpy()]
                groups_total = 1
                truncated = False
                rows_used = int(len(series))
                preview = {
                    "groups": [{
                        "group": y_col,
                        "count": int(series.count()),
                        "median": _round(series.median()),
                        "q1": _round(series.quantile(0.25)),
                        "q3": _round(series.quantile(0.75)),
                    }],
                    "truncated": False,
                }
            fig, ax = plt.subplots(figsize=(max(7.0, min(14.0, len(labels) * 0.7 + 2.0)), 4.8))
            ax.boxplot(datasets, tick_labels=labels, patch_artist=True)
            ax.set_ylabel(y_col)
            if x_col:
                ax.set_xlabel(x_col)
                ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_title(title_text or f"Box plot: {y_col}" + (f" per {x_col}" if x_col else ""))
            data.update({
                "x_column": x_col,
                "y_column": y_col,
                "rows_used": rows_used,
                "groups_total": groups_total,
                "groups_plotted": len(labels),
                "truncated": truncated,
                "series_preview": preview,
            })
            suffix = f"box_{y_col}" + (f"_by_{x_col}" if x_col else "")

        fig.tight_layout()
        chart_target = _chart_output_path(base, target, suffix)
        fig.savefig(chart_target, dpi=120)
        data["chart_path"] = str(chart_target.relative_to(base))
        return ToolResult.success(
            data,
            metadata={
                "file": str(target.name),
                "chart_type": ctype,
                "chart_path": data["chart_path"],
            },
        )
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except _AnalysisError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except ImportError as exc:
        return ToolResult.failure("missing_dependency", f"Library analisis belum terpasang: {exc}")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal membuat grafik data: {exc}")
    finally:
        if fig is not None and plt is not None:
            try:
                plt.close(fig)
            except Exception:
                pass


# --- Phase 4: advanced statistics (pure numpy/pandas, no scipy) ---

def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - _log_beta(a, b))
    if x < (a + 1.0) / (a + b + 2.0):
        value = bt * _betacf(a, b, x) / a
    else:
        value = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return max(0.0, min(1.0, value))


def _t_two_sided_p(t_stat: float, df: float) -> float:
    if not math.isfinite(t_stat):
        return 0.0
    if df <= 0:
        return 1.0
    return _reg_incomplete_beta(df / 2.0, 0.5, df / (df + t_stat * t_stat))


def _f_upper_p(f_stat: float, df1: float, df2: float) -> float:
    if not math.isfinite(f_stat):
        return 0.0
    if f_stat <= 0:
        return 1.0
    if df1 <= 0 or df2 <= 0:
        return 1.0
    return _reg_incomplete_beta(df2 / 2.0, df1 / 2.0, df2 / (df2 + df1 * f_stat))


def _gamma_q(a: float, x: float) -> float:
    if x <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    eps = 3e-12
    if x < a + 1.0:
        ap = a
        summ = 1.0 / a
        delta = summ
        for _ in range(300):
            ap += 1.0
            delta *= x / ap
            summ += delta
            if abs(delta) < abs(summ) * eps:
                break
        p_val = summ * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p_val))
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q_val = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q_val))


def _chi2_upper_p(stat: float, df: int) -> float:
    if stat <= 0:
        return 1.0
    if df <= 0:
        return 1.0
    return _gamma_q(df / 2.0, stat / 2.0)


def _p_round(value: float) -> Optional[float]:
    if not math.isfinite(value):
        return None
    value = float(value)
    if value == 0.0:
        return 0.0
    if value < 1e-6:
        return float(f"{value:.3e}")
    return round(value, 6)


def _stats_numeric_columns(df: Any, pd: Any) -> List[str]:
    return [
        str(c) for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]


def _pearson_with_p(x: Any, y: Any) -> Tuple[float, float]:
    r = float(x.corr(y))
    n = int(len(x))
    if not math.isfinite(r):
        return float("nan"), float("nan")
    if abs(r) >= 1.0:
        p_val = 0.0 if n >= 3 else 1.0
    elif n < 3:
        p_val = 1.0
    else:
        t_stat = r * math.sqrt((n - 2) / max(1.0 - r * r, 1e-300))
        p_val = _t_two_sided_p(t_stat, n - 2)
    return r, p_val


def _spearman_with_p(x: Any, y: Any, pd: Any) -> Tuple[float, float]:
    rx = x.rank(method="average")
    ry = y.rank(method="average")
    return _pearson_with_p(rx, ry)


def _stats_summary(df: Any, pd: Any) -> Dict[str, Any]:
    numeric_cols = _stats_numeric_columns(df, pd)
    columns: Dict[str, Any] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        clean = series.dropna()
        if clean.empty:
            continue
        n = int(clean.count())
        mean = float(clean.mean())
        std = float(clean.std()) if n > 1 else None
        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        skew = float(clean.skew()) if n >= 3 else None
        kurt = float(clean.kurtosis()) if n >= 4 else None
        columns[col] = {
            "count": n,
            "missing": int(series.isna().sum()),
            "mean": _round(mean),
            "std": _round(std),
            "se": _round(std / math.sqrt(n)) if std is not None and n > 0 else None,
            "min": _round(clean.min()),
            "q1": _round(q1),
            "median": _round(clean.median()),
            "q3": _round(q3),
            "max": _round(clean.max()),
            "iqr": _round(q3 - q1),
            "skew": _round(skew),
            "excess_kurtosis": _round(kurt),
            "cv_pct": _round(std / abs(mean) * 100) if std is not None and mean != 0 else None,
        }
    if not columns:
        raise _AnalysisError("invalid_data", "Tidak ada kolom numerik yang bisa diringkas.")
    return {"numeric_columns": numeric_cols, "columns": columns, "rows_used": int(len(df))}


def _stats_t_test(df: Any, pd: Any, x_column: Optional[str], y_column: Optional[str], paired: bool, alpha: float) -> Dict[str, Any]:
    if paired:
        x_col, x_series = _numeric_pair(df, pd, x_column, "x_column")
        y_col, y_series = _numeric_pair(df, pd, y_column, "y_column")
        pair = pd.DataFrame({x_col: x_series, y_col: y_series}).dropna()
        n = int(len(pair))
        if n < 2:
            raise _AnalysisError("invalid_data", "Uji t berpasangan butuh minimal 2 pasang data valid.")
        x_vals = pair[x_col].astype(float)
        y_vals = pair[y_col].astype(float)
        diffs = x_vals - y_vals
        mean_diff = float(diffs.mean())
        std_diff = float(diffs.std(ddof=1))
        se = std_diff / math.sqrt(n) if n > 0 else 0.0
        if se == 0:
            t_stat = 0.0 if mean_diff == 0 else math.copysign(float("inf"), mean_diff)
            p_val = 1.0 if mean_diff == 0 else 0.0
        else:
            t_stat = mean_diff / se
            p_val = _t_two_sided_p(t_stat, n - 1)
        cohens_d = mean_diff / std_diff if std_diff > 0 else None
        return {
            "test": "paired_t_test",
            "paired": True,
            "x_column": x_col,
            "y_column": y_col,
            "rows_used": n,
            "mean_x": _round(x_vals.mean()),
            "mean_y": _round(y_vals.mean()),
            "mean_diff": _round(mean_diff),
            "std_diff": _round(std_diff),
            "t_stat": _round(t_stat),
            "df": n - 1,
            "p_value": _p_round(p_val),
            "cohens_d": _round(cohens_d),
            "alpha": alpha,
            "significant": bool(p_val < alpha),
        }

    group_col = _require_column(df, x_column, "x_column")
    value_col, _ = _numeric_pair(df, pd, y_column, "y_column")
    work = df[[group_col, value_col]].dropna()
    if work.empty:
        raise _AnalysisError("empty_data", "Tidak ada baris valid untuk uji t.")
    groups = list(pd.unique(work[group_col]))
    if len(groups) != 2:
        if len(groups) > 2:
            raise _AnalysisError(
                "invalid_arguments",
                f"t_test butuh tepat 2 grup pada '{group_col}', ditemukan {len(groups)}. "
                "Gunakan method='anova' untuk lebih dari 2 grup.",
            )
        raise _AnalysisError("invalid_data", f"Kolom grup '{group_col}' butuh minimal 2 grup.")
    groups_sorted = sorted(groups, key=str)
    arrays: Dict[Any, Any] = {}
    summaries = []
    for g in groups_sorted:
        vals = pd.to_numeric(work.loc[work[group_col] == g, value_col], errors="coerce").dropna().astype(float)
        if len(vals) < 2:
            raise _AnalysisError(
                "invalid_data",
                f"Grup '{g}' hanya punya {len(vals)} data; uji t butuh minimal 2 per grup.",
            )
        arrays[g] = vals
        summaries.append({
            "group": str(g)[:80],
            "count": int(len(vals)),
            "mean": _round(vals.mean()),
            "std": _round(vals.std(ddof=1)),
        })
    g1, g2 = groups_sorted
    v1, v2 = arrays[g1], arrays[g2]
    n1, n2 = int(len(v1)), int(len(v2))
    m1, m2 = float(v1.mean()), float(v2.mean())
    s1, s2 = float(v1.var(ddof=1)), float(v2.var(ddof=1))
    se2 = s1 / n1 + s2 / n2
    mean_diff = m1 - m2
    if se2 <= 0:
        t_stat = 0.0 if mean_diff == 0 else math.copysign(float("inf"), mean_diff)
        p_val = 1.0 if mean_diff == 0 else 0.0
        df_welch = float(n1 + n2 - 2)
    else:
        se = math.sqrt(se2)
        t_stat = mean_diff / se
        a_term = (s1 / n1) ** 2 / (n1 - 1) if n1 > 1 else 0.0
        b_term = (s2 / n2) ** 2 / (n2 - 1) if n2 > 1 else 0.0
        denom = a_term + b_term
        df_welch = se2 * se2 / denom if denom > 0 else float(n1 + n2 - 2)
        p_val = _t_two_sided_p(t_stat, df_welch)
    pooled_var = ((n1 - 1) * s1 + (n2 - 1) * s2) / max(n1 + n2 - 2, 1)
    pooled_sd = math.sqrt(pooled_var) if pooled_var > 0 else 0.0
    cohens_d = mean_diff / pooled_sd if pooled_sd > 0 else None
    return {
        "test": "welch_t_test",
        "paired": False,
        "x_column": group_col,
        "y_column": value_col,
        "rows_used": n1 + n2,
        "groups": summaries,
        "mean_diff": _round(mean_diff),
        "t_stat": _round(t_stat),
        "df": _round(df_welch),
        "p_value": _p_round(p_val),
        "cohens_d": _round(cohens_d),
        "alpha": alpha,
        "significant": bool(p_val < alpha),
    }


def _numeric_pair(df: Any, pd: Any, column: Optional[str], arg_name: str) -> Tuple[str, Any]:
    col = _require_column(df, column, arg_name)
    series = _require_numeric_column(df, pd, col)
    return col, series


def _stats_anova(df: Any, pd: Any, x_column: Optional[str], y_column: Optional[str], alpha: float) -> Dict[str, Any]:
    group_col = _require_column(df, x_column, "x_column")
    value_col, _ = _numeric_pair(df, pd, y_column, "y_column")
    work = df[[group_col, value_col]].dropna()
    if work.empty:
        raise _AnalysisError("empty_data", "Tidak ada baris valid untuk ANOVA.")
    group_series: List[Any] = []
    summaries = []
    for g in sorted(pd.unique(work[group_col]), key=str):
        vals = pd.to_numeric(work.loc[work[group_col] == g, value_col], errors="coerce").dropna().astype(float)
        if len(vals) < 2:
            raise _AnalysisError(
                "invalid_data",
                f"Grup '{g}' butuh minimal 2 data untuk ANOVA (dimiliki {len(vals)}).",
            )
        group_series.append(vals)
        summaries.append({
            "group": str(g)[:80],
            "count": int(len(vals)),
            "mean": _round(vals.mean()),
            "std": _round(vals.std(ddof=1)),
        })
    k = len(group_series)
    if k < 2:
        raise _AnalysisError("invalid_data", f"ANOVA butuh minimal 2 grup pada '{group_col}'.")
    all_vals = pd.concat(group_series, ignore_index=True).astype(float)
    n_total = int(len(all_vals))
    grand_mean = float(all_vals.mean())
    ss_between = float(sum(len(v) * (float(v.mean()) - grand_mean) ** 2 for v in group_series))
    ss_within = float(sum(((v - float(v.mean())) ** 2).sum() for v in group_series))
    df_between = k - 1
    df_within = n_total - k
    if df_within <= 0:
        raise _AnalysisError("invalid_data", "Derajat kebebasan dalam grup tidak cukup untuk ANOVA.")
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    if ms_within <= 0:
        raise _AnalysisError("invalid_data", "Variasi dalam grup nol; ANOVA tidak dapat dihitung.")
    f_stat = ms_between / ms_within
    p_val = _f_upper_p(f_stat, df_between, df_within)
    ss_total = ss_between + ss_within
    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
    return {
        "test": "one_way_anova",
        "x_column": group_col,
        "y_column": value_col,
        "rows_used": n_total,
        "groups_total": k,
        "groups": summaries[:20],
        "groups_truncated": k > 20,
        "f_stat": _round(f_stat),
        "df_between": df_between,
        "df_within": df_within,
        "p_value": _p_round(p_val),
        "eta_squared": _round(eta_sq),
        "alpha": alpha,
        "significant": bool(p_val < alpha),
    }


def _stats_correlation(
    df: Any,
    pd: Any,
    x_column: Optional[str],
    y_column: Optional[str],
    alpha: float,
) -> Dict[str, Any]:
    has_x = x_column not in (None, "")
    has_y = y_column not in (None, "")
    if has_x != has_y:
        raise _AnalysisError(
            "invalid_arguments",
            "correlation butuh x_column dan y_column sekaligus, atau kosongkan keduanya untuk semua pasangan numerik.",
        )
    if has_x and has_y:
        x_col, x_series = _numeric_pair(df, pd, x_column, "x_column")
        y_col, y_series = _numeric_pair(df, pd, y_column, "y_column")
        if x_col == y_col:
            raise _AnalysisError("invalid_arguments", "x_column dan y_column tidak boleh sama.")
        pair = pd.DataFrame({"x": x_series, "y": y_series}).dropna().astype(float)
        n = int(len(pair))
        if n < 3:
            raise _AnalysisError("invalid_data", "Korelasi butuh minimal 3 baris valid.")
        if float(pair["x"].std()) == 0 or float(pair["y"].std()) == 0:
            raise _AnalysisError("invalid_data", "Korelasi tidak bisa dihitung jika salah satu kolom konstan.")
        r, p_r = _pearson_with_p(pair["x"], pair["y"])
        rho, p_rho = _spearman_with_p(pair["x"], pair["y"], pd)
        return {
            "x_column": x_col,
            "y_column": y_col,
            "rows_used": n,
            "alpha": alpha,
            "pearson": {
                "r": _round(r),
                "p_value": _p_round(p_r),
                "significant": bool(p_r < alpha),
            },
            "spearman": {
                "rho": _round(rho),
                "p_value": _p_round(p_rho),
                "significant": bool(p_rho < alpha),
            },
        }

    numeric_cols = _stats_numeric_columns(df, pd)
    if len(numeric_cols) < 2:
        raise _AnalysisError("invalid_data", "Korelasi butuh minimal 2 kolom numerik.")
    corr_p = df[numeric_cols].apply(pd.to_numeric, errors="coerce").corr(method="pearson")
    corr_s = df[numeric_cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    pairs = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            a, b = numeric_cols[i], numeric_cols[j]
            value_p = corr_p.loc[a, b]
            value_s = corr_s.loc[a, b]
            if pd.isna(value_p):
                continue
            pair_data = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            pairs.append({
                "column_a": a,
                "column_b": b,
                "pearson": _round(value_p),
                "spearman": _round(value_s),
                "rows_used": int(len(pair_data)),
            })
    pairs.sort(key=lambda item: abs(item["pearson"] or 0.0), reverse=True)
    top_pairs = pairs[:_MAX_CORRELATION_PAIRS]
    return {
        "numeric_columns": numeric_cols,
        "pairs_total": len(pairs),
        "pairs_truncated": len(pairs) > len(top_pairs),
        "correlations": top_pairs,
    }


def _stats_regression(df: Any, pd: Any, x_column: Optional[str], y_column: Optional[str], alpha: float) -> Dict[str, Any]:
    x_col, x_series = _numeric_pair(df, pd, x_column, "x_column")
    y_col, y_series = _numeric_pair(df, pd, y_column, "y_column")
    if x_col == y_col:
        raise _AnalysisError("invalid_arguments", "x_column dan y_column tidak boleh sama.")
    pair = pd.DataFrame({"x": x_series, "y": y_series}).dropna().astype(float)
    n = int(len(pair))
    if n < 3:
        raise _AnalysisError("invalid_data", "Regresi linear butuh minimal 3 baris valid.")
    x_vals = pair["x"].to_numpy(dtype=float)
    y_vals = pair["y"].to_numpy(dtype=float)
    x_mean = float(x_vals.mean())
    y_mean = float(y_vals.mean())
    x_dev = x_vals - x_mean
    y_dev = y_vals - y_mean
    sxx = float(np.sum(x_dev ** 2))
    sxy = float(np.sum(x_dev * y_dev))
    syy = float(np.sum(y_dev ** 2))
    if sxx <= 0:
        raise _AnalysisError("invalid_data", f"Kolom '{x_col}' konstan; regresi tidak dapat dihitung.")
    if syy <= 0:
        raise _AnalysisError("invalid_data", f"Kolom '{y_col}' konstan; regresi tidak dapat dihitung.")
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    fitted = intercept + slope * x_vals
    residuals = y_vals - fitted
    sse = float(np.sum(residuals ** 2))
    mse = sse / (n - 2)
    r2 = 1.0 - sse / syy
    r = slope * math.sqrt(sxx / syy)
    se_slope = math.sqrt(mse / sxx) if mse >= 0 else float("nan")
    se_intercept = math.sqrt(mse * (1.0 / n + (x_mean * x_mean) / sxx))
    if se_slope == 0:
        t_stat = 0.0 if slope == 0 else math.copysign(float("inf"), slope)
        p_val = 1.0 if slope == 0 else 0.0
    else:
        t_stat = slope / se_slope
        p_val = _t_two_sided_p(t_stat, n - 2)
    rmse = math.sqrt(sse / n)
    mae = float(np.mean(np.abs(residuals)))
    return {
        "x_column": x_col,
        "y_column": y_col,
        "rows_used": n,
        "slope": _round(slope),
        "intercept": _round(intercept),
        "equation": f"{y_col} = {slope:.4f} * {x_col} + {intercept:.4f}",
        "r": _round(r),
        "r_squared": _round(r2),
        "std_error": _round(math.sqrt(mse)),
        "slope_std_error": _round(se_slope),
        "intercept_std_error": _round(se_intercept),
        "t_stat": _round(t_stat),
        "p_value": _p_round(p_val),
        "rmse": _round(rmse),
        "mae": _round(mae),
        "alpha": alpha,
        "significant": bool(p_val < alpha),
    }


def _stats_chi_square(
    df: Any,
    pd: Any,
    x_column: Optional[str],
    y_column: Optional[str],
    alpha: float,
) -> Dict[str, Any]:
    x_col = _require_column(df, x_column, "x_column")
    y_col = _require_column(df, y_column, "y_column")
    if x_col == y_col:
        raise _AnalysisError("invalid_arguments", "x_column dan y_column tidak boleh sama.")
    work = df[[x_col, y_col]].dropna()
    if work.empty:
        raise _AnalysisError("empty_data", "Tidak ada baris valid untuk uji chi-square.")
    table = pd.crosstab(work[x_col], work[y_col])
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise _AnalysisError(
            "invalid_data",
            "Uji chi-square butuh minimal 2 kategori unik di masing-masing kolom.",
        )
    observed = table.to_numpy(dtype=float)
    total = float(observed.sum())
    if total <= 0:
        raise _AnalysisError("invalid_data", "Total observasi chi-square nol.")
    row_totals = observed.sum(axis=1, keepdims=True)
    col_totals = observed.sum(axis=0, keepdims=True)
    expected = row_totals @ col_totals / total
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_terms = np.where(expected > 0, (observed - expected) ** 2 / expected, 0.0)
    chi2_stat = float(np.sum(chi2_terms))
    df_val = int((table.shape[0] - 1) * (table.shape[1] - 1))
    p_val = _chi2_upper_p(chi2_stat, df_val)
    min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = math.sqrt(chi2_stat / (total * min_dim)) if min_dim > 0 else 0.0
    low_expected = int(np.sum(expected < 5))
    low_expected_pct = low_expected / expected.size * 100.0 if expected.size else 0.0

    max_cats = 10
    row_labels = [str(idx) for idx in table.index]
    col_labels = [str(idx) for idx in table.columns]
    truncated = len(row_labels) > max_cats or len(col_labels) > max_cats
    obs_preview = table.iloc[:max_cats, :max_cats].astype(int).values.tolist()
    return {
        "x_column": x_col,
        "y_column": y_col,
        "rows_used": int(len(work)),
        "contingency_shape": [int(table.shape[0]), int(table.shape[1])],
        "chi2_stat": _round(chi2_stat),
        "df": df_val,
        "p_value": _p_round(p_val),
        "cramers_v": _round(cramers_v),
        "min_expected": _round(float(expected.min())),
        "cells_expected_lt5": low_expected,
        "cells_expected_lt5_pct": _round(low_expected_pct, 2),
        "warning": (
            "Sebagian sel memiliki expected count < 5; interpretasi chi-square hati-hati."
            if low_expected_pct > 20.0
            else None
        ),
        "alpha": alpha,
        "significant": bool(p_val < alpha),
        "table_preview": {
            "rows": row_labels[:max_cats],
            "columns": col_labels[:max_cats],
            "observed": obs_preview,
            "truncated": truncated,
        },
    }


def _stats_normality(
    df: Any,
    pd: Any,
    x_column: Optional[str],
    y_column: Optional[str],
    alpha: float,
) -> Dict[str, Any]:
    column = y_column if y_column not in (None, "") else x_column
    if column in (None, ""):
        raise _AnalysisError("invalid_arguments", "normality butuh x_column atau y_column berisi kolom numerik.")
    col, series = _numeric_pair(df, pd, column, "y_column" if y_column not in (None, "") else "x_column")
    clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    n = int(len(clean))
    if n < 8:
        raise _AnalysisError("invalid_data", "Uji normalitas Jarque-Bera butuh minimal 8 data valid.")
    arr = clean.to_numpy(dtype=float)
    mean = float(arr.mean())
    diff = arr - mean
    m2 = float(np.mean(diff ** 2))
    if m2 <= 0:
        raise _AnalysisError("invalid_data", f"Kolom '{col}' konstan; uji normalitas tidak dapat dihitung.")
    m3 = float(np.mean(diff ** 3))
    m4 = float(np.mean(diff ** 4))
    skew = m3 / (m2 ** 1.5)
    raw_kurt = m4 / (m2 ** 2)
    excess = raw_kurt - 3.0
    jb_stat = (n / 6.0) * (skew ** 2 + (excess ** 2) / 4.0)
    p_val = math.exp(-jb_stat / 2.0) if jb_stat >= 0 else 1.0
    return {
        "test": "jarque_bera",
        "column": col,
        "rows_used": n,
        "mean": _round(mean),
        "std": _round(float(clean.std())),
        "median": _round(float(clean.median())),
        "skewness": _round(skew),
        "excess_kurtosis": _round(excess),
        "jb_stat": _round(jb_stat),
        "p_value": _p_round(p_val),
        "alpha": alpha,
        "is_normal": bool(p_val >= alpha),
        "significant": bool(p_val < alpha),
    }


def analyze_stats(
    path: str,
    method: str = "summary",
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    paired: bool = False,
    alpha: float = 0.05,
    sheet: Optional[str] = None,
    root: Optional[Path] = None,
) -> ToolResult:
    try:
        meth = str(method or "summary").strip().lower()
        if meth not in _STATS_METHODS:
            raise _AnalysisError(
                "invalid_arguments",
                f"method tidak didukung: '{meth}'. Pilih: {', '.join(sorted(_STATS_METHODS))}.",
            )
        try:
            alpha_val = float(alpha)
        except (TypeError, ValueError) as exc:
            raise _AnalysisError("invalid_arguments", "Parameter 'alpha' harus berupa angka.") from exc
        if not (0.0 < alpha_val < 1.0):
            raise _AnalysisError("invalid_arguments", "Parameter 'alpha' harus di antara 0 dan 1.")

        base, target, df, selected, available = _resolve_and_load(path, sheet, root)
        if df.empty:
            return ToolResult.failure("empty_data", f"File '{path}' tidak berisi data.")

        import pandas as pd

        if meth == "summary":
            details = _stats_summary(df, pd)
        elif meth == "t_test":
            details = _stats_t_test(df, pd, x_column, y_column, bool(paired), alpha_val)
        elif meth == "anova":
            details = _stats_anova(df, pd, x_column, y_column, alpha_val)
        elif meth == "correlation":
            details = _stats_correlation(df, pd, x_column, y_column, alpha_val)
        elif meth == "regression":
            details = _stats_regression(df, pd, x_column, y_column, alpha_val)
        elif meth == "chi_square":
            details = _stats_chi_square(df, pd, x_column, y_column, alpha_val)
        else:
            details = _stats_normality(df, pd, x_column, y_column, alpha_val)

        data: Dict[str, Any] = {
            "file": str(target.name),
            "sheet": selected,
            "available_sheets": available,
            "method": meth,
        }
        data.update(details)
        return ToolResult.success(
            data,
            metadata={
                "file": str(target.name),
                "method": meth,
            },
        )
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except _AnalysisError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except ImportError as exc:
        return ToolResult.failure("missing_dependency", f"Library analisis belum terpasang: {exc}")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal menganalisis statistik: {exc}")


def _pick_pipeline_value_column(numeric_cols: List[str]) -> Optional[str]:
    preferred = (
        "revenue", "penjualan", "profit", "laba", "sales", "amount",
        "total", "nilai", "value", "price", "harga",
    )
    for token in preferred:
        for col in numeric_cols:
            if token in col.lower():
                return col
    return numeric_cols[0] if numeric_cols else None


def _pipeline_group_summary(
    df: Any,
    pd: Any,
    group_col: str,
    value_col: Optional[str],
    agg_val: str,
) -> Dict[str, Any]:
    cols = [group_col] + ([value_col] if value_col else [])
    work = df[cols].dropna(subset=[group_col])
    rows: List[Dict[str, Any]] = []
    for key, sub in work.groupby(group_col, dropna=True, observed=True, sort=False):
        item: Dict[str, Any] = {"group": str(key)[:80], "n": int(len(sub))}
        if value_col:
            series = pd.to_numeric(sub[value_col], errors="coerce").dropna()
            if series.empty:
                value = None
            elif agg_val == "sum":
                value = float(series.sum())
            elif agg_val == "mean":
                value = float(series.mean())
            elif agg_val == "median":
                value = float(series.median())
            elif agg_val == "min":
                value = float(series.min())
            elif agg_val == "max":
                value = float(series.max())
            else:
                value = float(series.count())
            item["value"] = _round(value)
            item["value_display"] = _format_metric(item["value"], value_col)
        rows.append(item)
    rows.sort(
        key=lambda item: (
            item["value"] if item.get("value") is not None else item["n"]
        ),
        reverse=True,
    )
    truncated = len(rows) > 15
    result: Dict[str, Any] = {
        "agg": agg_val if value_col else "count",
        "rows": rows[:15],
    }
    if value_col:
        result["value_column"] = value_col
    if truncated:
        result["truncated"] = True
    return result


def _pipeline_compare(
    df: Any,
    pd: Any,
    path: str,
    compare_sheet: str,
    compare_key: Optional[str],
    group_by: Optional[str],
    value_col: Optional[str],
    root: Optional[Path],
) -> Dict[str, Any]:
    _base, _target, cdf, _selected, _available = _resolve_and_load(path, compare_sheet, root)
    if cdf.empty:
        raise _AnalysisError("empty_data", f"Sheet pembanding '{compare_sheet}' kosong.")
    key = None
    if compare_key not in (None, ""):
        key = str(compare_key)
        if key not in df.columns or key not in cdf.columns:
            raise _AnalysisError(
                "invalid_arguments",
                f"compare_key '{key}' harus ada di kedua sheet.",
            )
    else:
        candidates: List[str] = []
        if group_by and group_by in df.columns and group_by in cdf.columns:
            candidates.append(group_by)
        for col in cdf.columns:
            if str(col) in df.columns and str(col) not in candidates:
                candidates.append(str(col))
        if not candidates:
            raise _AnalysisError("invalid_arguments", "Tidak ada kolom kunci yang sama antar sheet.")
        key = candidates[0]

    actual: Dict[str, Dict[str, Any]] = {}
    work = df[[key] + ([value_col] if value_col else [])].dropna(subset=[key])
    for group_value, sub in work.groupby(key, dropna=True, observed=True, sort=False):
        entry: Dict[str, Any] = {"n": int(len(sub)), "value": None}
        if value_col:
            series = pd.to_numeric(sub[value_col], errors="coerce").dropna()
            entry["value"] = _round(float(series.sum())) if not series.empty else None
        actual[str(group_value)] = entry

    target_cols = [
        str(col) for col in cdf.columns
        if str(col) != key
        and pd.api.types.is_numeric_dtype(cdf[col])
        and not pd.api.types.is_bool_dtype(cdf[col])
    ]
    unique_compare = cdf.drop_duplicates(subset=[key])
    rows: List[Dict[str, Any]] = []
    for _, row in unique_compare.iterrows():
        key_value = str(row[key])
        act = actual.get(key_value, {"n": 0, "value": None})
        item: Dict[str, Any] = {
            "key": _json_scalar(row[key], pd),
            "actual_count": act["n"],
        }
        if value_col:
            item[f"actual_{value_col}"] = act["value"]
            item[f"actual_{value_col}_display"] = _format_metric(act["value"], value_col)
        for col in target_cols:
            raw_value = row[col]
            if pd.isna(raw_value):
                continue
            target_value = float(raw_value)
            item[col] = _round(target_value)
            item[f"{col}_display"] = _format_metric(item[col], col)
            low = col.lower()
            compare_value = None
            if value_col and value_col.lower() in low:
                compare_value = act["value"]
            elif any(token in low for token in ("order", "count", "qty", "jumlah", "transaksi")):
                compare_value = act["n"]
            if compare_value is not None and target_value > 0:
                item[f"{col}_pct"] = _round(compare_value / target_value * 100, 2)
        rows.append(item)
    return {
        "sheet": compare_sheet,
        "key": key,
        "rows": rows[:20],
    }


def analyze_pipeline(
    path: str,
    sheet: Optional[str] = None,
    group_by: Optional[str] = None,
    value_column: Optional[str] = None,
    extra_groups: Optional[str] = None,
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    agg: Optional[str] = None,
    compare_sheet: Optional[str] = None,
    compare_key: Optional[str] = None,
    chart_types: Optional[str] = None,
    export_path: Optional[str] = None,
    alpha: float = 0.05,
    root: Optional[Path] = None,
) -> ToolResult:
    try:
        try:
            alpha_val = float(alpha)
        except (TypeError, ValueError) as exc:
            raise _AnalysisError("invalid_arguments", "Parameter 'alpha' harus berupa angka.") from exc
        if not (0.0 < alpha_val < 1.0):
            raise _AnalysisError("invalid_arguments", "Parameter 'alpha' harus di antara 0 dan 1.")
        agg_val = str(agg or "sum").strip().lower()
        if agg_val not in _AGG_FUNCTIONS:
            raise _AnalysisError(
                "invalid_arguments",
                f"agg tidak didukung: '{agg_val}'. Pilih: {', '.join(sorted(_AGG_FUNCTIONS))}.",
            )

        base, target, df, selected, available = _resolve_and_load(path, sheet, root)
        if df.empty:
            return ToolResult.failure("empty_data", f"File '{path}' tidak berisi data.")

        import pandas as pd

        profile = _build_profile(df, target, selected, available, pd)
        overview = profile["overview"]
        quality = profile["quality"]
        columns = profile["columns"]
        numeric_cols = [str(c) for c in quality.get("numeric_columns", [])]

        value_col: Optional[str] = None
        if value_column not in (None, ""):
            value_col = _require_column(df, value_column, "value_column")
            _require_numeric_column(df, pd, value_col)
        elif group_by or chart_types or export_path or compare_sheet:
            value_col = _pick_pipeline_value_column(numeric_cols)

        group_cols: List[str] = []
        for raw in [group_by] + str(extra_groups or "").split(","):
            name = str(raw).strip() if raw is not None else ""
            if not name or name in group_cols:
                continue
            if name not in df.columns:
                raise _AnalysisError(
                    "invalid_arguments",
                    f"Kolom grup '{name}' tidak ditemukan. Kolom tersedia: {', '.join(str(c) for c in df.columns)}",
                )
            group_cols.append(name)

        groups_result: Dict[str, Any] = {}
        for gcol in group_cols:
            groups_result[gcol] = _pipeline_group_summary(df, pd, gcol, value_col, agg_val)

        stats: Dict[str, Any] = {}
        if value_col:
            anova_results: List[Dict[str, Any]] = []
            ttest_results: List[Dict[str, Any]] = []
            for gcol in group_cols:
                group_count = int(df[gcol].dropna().nunique())
                if 2 <= group_count <= 20:
                    try:
                        anova = _stats_anova(df, pd, gcol, value_col, alpha_val)
                        anova_results.append({
                            "x_column": gcol,
                            "groups_total": anova["groups_total"],
                            "f_stat": anova["f_stat"],
                            "df_between": anova["df_between"],
                            "df_within": anova["df_within"],
                            "p_value": anova["p_value"],
                            "eta_squared": anova["eta_squared"],
                            "significant": anova["significant"],
                        })
                    except _AnalysisError:
                        pass
                if group_count == 2:
                    try:
                        ttest = _stats_t_test(df, pd, gcol, value_col, False, alpha_val)
                        ttest_results.append({
                            "x_column": gcol,
                            "groups": [
                                {"group": item["group"], "count": item["count"], "mean": item["mean"]}
                                for item in ttest.get("groups", [])
                            ],
                            "mean_diff": ttest["mean_diff"],
                            "t_stat": ttest["t_stat"],
                            "df": ttest["df"],
                            "p_value": ttest["p_value"],
                            "cohens_d": ttest["cohens_d"],
                            "significant": ttest["significant"],
                        })
                    except _AnalysisError:
                        pass
            if anova_results:
                stats["anova"] = anova_results
            if ttest_results:
                stats["t_test"] = ttest_results
            if x_column not in (None, "") and y_column not in (None, ""):
                stats["correlation"] = _stats_correlation(df, pd, x_column, y_column, alpha_val)
                regression = _stats_regression(df, pd, x_column, y_column, alpha_val)
                stats["regression"] = {
                    key: regression[key]
                    for key in (
                        "x_column", "y_column", "slope", "intercept", "r",
                        "r_squared", "p_value", "rmse", "mae", "significant",
                    )
                    if key in regression
                }
            else:
                top_pairs = (profile.get("correlations") or [])[:3]
                if top_pairs:
                    stats["top_correlations"] = top_pairs

        charts: List[str] = []
        chart_errors: List[Dict[str, Any]] = []
        raw_chart_types = [part.strip().lower() for part in str(chart_types or "").split(",") if part.strip()]
        if not raw_chart_types and group_by and value_col:
            raw_chart_types = ["bar"]
        rel_path = str(target.relative_to(base))
        for ctype in raw_chart_types:
            if ctype not in _PLOT_TYPES:
                raise _AnalysisError(
                    "invalid_arguments",
                    f"chart_type tidak didukung: '{ctype}'. Pilih: {', '.join(sorted(_PLOT_TYPES))}.",
                )
            kwargs: Dict[str, Any] = {
                "path": rel_path,
                "chart_type": ctype,
                "sheet": selected,
                "root": base,
            }
            if ctype == "histogram":
                if not value_col:
                    chart_errors.append({"chart_type": ctype, "error": "butuh value_column"})
                    continue
                kwargs["x_column"] = value_col
            elif ctype == "scatter":
                if not x_column or not y_column:
                    chart_errors.append({"chart_type": ctype, "error": "butuh x_column dan y_column"})
                    continue
                kwargs["x_column"] = x_column
                kwargs["y_column"] = y_column
            elif ctype != "corr_heatmap":
                chart_x = group_by or (group_cols[0] if group_cols else None)
                if not chart_x or not value_col:
                    chart_errors.append({"chart_type": ctype, "error": "butuh group_by dan value_column"})
                    continue
                kwargs["x_column"] = chart_x
                kwargs["y_column"] = value_col
                if ctype in ("bar", "line", "pie"):
                    kwargs["agg"] = agg_val
            chart_result = plot_data(**kwargs)
            if chart_result.ok:
                charts.append(chart_result.data.get("chart_path"))
            else:
                chart_errors.append({"chart_type": ctype, "error": chart_result.error})

        saved_path = None
        if export_path not in (None, ""):
            if not group_by or group_by not in groups_result:
                raise _AnalysisError("invalid_arguments", "export_path butuh parameter group_by.")
            exp_rows = []
            value_name = f"{agg_val}_{value_col}" if value_col else None
            for row in groups_result[group_by]["rows"]:
                item = {group_by: row["group"], "count": row["n"]}
                if value_name:
                    item[value_name] = row.get("value")
                exp_rows.append(item)
            saved_path = _export_result(pd.DataFrame(exp_rows), export_path, base)

        compare_result: Optional[Dict[str, Any]] = None
        if compare_sheet not in (None, ""):
            try:
                compare_result = _pipeline_compare(
                    df, pd, path, str(compare_sheet), compare_key, group_by, value_col, root,
                )
            except _AnalysisError as exc:
                compare_result = {"sheet": compare_sheet, "error": exc.message}

        missing_by_column = {
            str(col["name"]): int(col["missing"])
            for col in columns
            if isinstance(col, dict) and col.get("missing")
        }
        data: Dict[str, Any] = {
            "file": str(target.name),
            "sheet": selected,
            "available_sheets": available,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "quality": {
                "missing_cells": quality.get("missing_cells"),
                "missing_pct": quality.get("missing_pct"),
                "missing_pct_display": f"{quality.get('missing_pct')}%",
                "missing_display": (
                    f"{quality.get('missing_cells')} sel ({quality.get('missing_pct')}%)"
                ),
                "duplicate_rows": quality.get("duplicate_rows"),
                "missing_by_column": missing_by_column,
                "numeric_columns": quality.get("numeric_columns", []),
                "categorical_columns": quality.get("categorical_columns", []),
            },
            "numeric_summary": overview.get("numeric_summary", {}),
        }
        if value_col:
            data["value_column"] = value_col
        if groups_result:
            data["groups"] = groups_result
        if stats:
            data["stats"] = stats
        if charts:
            data["charts"] = charts
        if chart_errors:
            data["chart_errors"] = chart_errors
        if saved_path:
            data["export_path"] = saved_path
        if compare_result is not None:
            data["compare"] = compare_result

        metadata = {"file": str(target.name), "rows": int(len(df))}
        if selected:
            metadata["sheet"] = selected
        if saved_path:
            metadata["saved_path"] = saved_path
        return ToolResult.success(data, metadata=metadata)
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except _AnalysisError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except ImportError as exc:
        return ToolResult.failure("missing_dependency", f"Library analisis belum terpasang: {exc}")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal menjalankan pipeline analisis: {exc}")
