"""Operasi kueri & ekspor data: filter, agregasi, `query_data`."""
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

from datalab.profiling import _AnalysisError, _json_scalar, _resolve_and_load

_FILTER_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


_AGG_FUNCTIONS = {"sum", "mean", "count", "min", "max", "median"}


_EXPORT_EXTENSIONS = {".csv", ".xlsx"}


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
