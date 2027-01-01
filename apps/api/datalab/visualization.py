"""Visualisasi data: pembuatan grafik `plot_data` (matplotlib)."""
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

from datalab.profiling import _AnalysisError, _correlation_pairs, _json_scalar, _resolve_and_load, _round

_PLOT_TYPES = {"bar", "line", "scatter", "histogram", "box", "pie", "corr_heatmap"}


_PLOT_AGG_FUNCTIONS = {"sum", "mean", "count", "min", "max", "median"}


_BAR_MAX_BARS = 20


_PIE_MAX_SLICES = 8


_BOX_MAX_GROUPS = 12


_SCATTER_MAX_POINTS = 5000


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
