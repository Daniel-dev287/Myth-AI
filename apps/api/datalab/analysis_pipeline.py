"""Operasi analisis gabungan: `analyze_pipeline`."""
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

from datalab.profiling import _AnalysisError, _build_profile, _format_metric, _json_scalar, _resolve_and_load, _round
from datalab.querying import _AGG_FUNCTIONS, _export_result
from datalab.visualization import _PLOT_TYPES, _require_column, _require_numeric_column, plot_data
from datalab.statistics import _stats_anova, _stats_correlation, _stats_regression, _stats_t_test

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
