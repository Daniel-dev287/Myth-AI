from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data_utils import detect_column_types, is_id_like

THEMES: dict[str, dict[str, Any]] = {
    "dark": {
        "bg": "#0f172a", "text": "#e2e8f0", "muted": "#94a3b8", "grid": "#334155",
        "colors": ["#60a5fa", "#fb923c", "#34d399", "#f87171", "#a78bfa", "#38bdf8", "#facc15", "#f472b6"],
    },
    "light": {
        "bg": "#ffffff", "text": "#1f2937", "muted": "#6b7280", "grid": "#cbd5e1",
        "colors": ["#2563eb", "#f97316", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9", "#eab308", "#ec4899"],
    },
}


def theme_rc(theme: str) -> dict[str, Any]:
    t = THEMES["dark" if str(theme).lower() == "dark" else "light"]
    dark = t is THEMES["dark"]
    return {
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["text"], "axes.labelcolor": t["text"], "axes.titlecolor": "#f8fafc" if dark else t["text"],
        "axes.edgecolor": t["grid"], "xtick.color": "#cbd5e1" if dark else "#374151",
        "ytick.color": "#cbd5e1" if dark else "#374151", "legend.facecolor": t["bg"], "legend.edgecolor": t["grid"],
        "legend.labelcolor": t["text"], "grid.color": t["grid"], "grid.alpha": 0.45,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "figure.autolayout": False,
    }


def apply_theme(theme: str) -> dict[str, Any]:
    plt.rcParams.update(theme_rc(theme))
    return THEMES["dark" if str(theme).lower() == "dark" else "light"]


_apply_theme = apply_theme


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return s[:40] or "chart"


def _save(fig, out_dir: Path, name: str, t: dict[str, Any]) -> str:
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=t["bg"])
    plt.close(fig)
    return config.rel(path)


def _style(ax, title: str, xlabel: str = "", ylabel: str = "", t: dict[str, Any] | None = None) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _missing_chart(df: pd.DataFrame, out_dir: Path, t: dict[str, Any]) -> dict[str, Any] | None:
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=True).tail(15)
    if missing.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.35 * len(missing) + 1.2)))
    bars = ax.barh([str(c)[:28] for c in missing.index], missing.values, color=t["colors"][3])
    for bar, val in zip(bars, missing.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {int(val)}", va="center", fontsize=8)
    _style(ax, "Jumlah Nilai Kosong per Kolom", "Jumlah baris kosong")
    fig.tight_layout()
    return {
        "title": "Nilai Kosong per Kolom",
        "caption": "Jumlah nilai kosong pada setiap kolom yang memiliki missing value.",
        "path": _save(fig, out_dir, "01_nilai_kosong", t),
    }


def _distribution_chart(df: pd.DataFrame, numeric: list[str], out_dir: Path, t: dict[str, Any]) -> dict[str, Any] | None:
    cols = numeric[:4]
    if not cols:
        return None
    n = len(cols)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.6 * nrows), squeeze=False)
    for i, col in enumerate(cols):
        ax = axes[i // ncols][i % ncols]
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        ax.hist(vals, bins=min(25, max(5, int(np.sqrt(max(len(vals), 1))))),
                color=t["colors"][i % len(t["colors"])], edgecolor=t["bg"])
        med = float(vals.median()) if len(vals) else float("nan")
        ax.axvline(med, color=t["text"], linestyle="--", linewidth=1.2, label=f"median={med:,.2f}")
        _style(ax, f"Distribusi: {col}", str(col), "Frekuensi")
        ax.legend(fontsize=8)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    return {
        "title": "Distribusi Kolom Numerik",
        "caption": "Histogram kolom numerik utama beserta median.",
        "path": _save(fig, out_dir, "02_distribusi_numerik", t),
    }


def _correlation_chart(df: pd.DataFrame, numeric: list[str], out_dir: Path, t: dict[str, Any]) -> dict[str, Any] | None:
    if len(numeric) < 2:
        return None
    cols = numeric[:10]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.5, 0.85 * len(cols) + 1.8))
    im = ax.imshow(corr.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
    labels = [str(c)[:16] for c in cols]
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), labels, fontsize=8)
    if len(cols) <= 10:
        for i in range(len(cols)):
            for j in range(len(cols)):
                v = corr.values[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > 0.6 else "#111827")
    ax.set_title("Matriks Korelasi (Pearson)", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=t["text"], labelsize=8)
    cbar.outline.set_edgecolor(t["grid"])
    ax.grid(False)
    fig.tight_layout()
    return {
        "title": "Matriks Korelasi",
        "caption": "Korelasi Pearson antar kolom numerik (nilai mendekati 1 atau -1 berarti hubungan linear kuat).",
        "path": _save(fig, out_dir, "03_korelasi", t),
    }


def _category_chart(df: pd.DataFrame, col: str, out_dir: Path, idx: int, t: dict[str, Any]) -> dict[str, Any] | None:
    s = df[col].dropna().astype(str)
    if s.empty or s.nunique() < 2:
        return None
    vc = s.value_counts().head(10).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(2.6, 0.4 * len(vc) + 1.2)))
    bars = ax.barh([v[:28] for v in vc.index], vc.values, color=t["colors"][idx % len(t["colors"])])
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {int(val)}", va="center", fontsize=8)
    _style(ax, f"Sebaran Kategori: {str(col)[:40]}", "Jumlah baris")
    fig.tight_layout()
    return {
        "title": f"Sebaran Kategori: {col}",
        "caption": f"10 nilai terbanyak pada kolom '{col}'.",
        "path": _save(fig, out_dir, f"04_kategori_{idx}_{_slug(str(col))}", t),
    }


def _time_chart(df: pd.DataFrame, dt_col: str, numeric: list[str], out_dir: Path, t: dict[str, Any]) -> dict[str, Any] | None:
    if not numeric:
        return None
    dates = pd.to_datetime(df[dt_col], errors="coerce", format="mixed")
    if dates.notna().sum() < 5:
        return None
    tmp = df.assign(_dt=dates).dropna(subset=["_dt"])
    tmp["_period"] = tmp["_dt"].dt.to_period("M").dt.to_timestamp()
    cols = numeric[:2]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, col in enumerate(cols):
        vals = pd.to_numeric(tmp[col], errors="coerce")
        grouped = vals.groupby(tmp["_period"]).mean().dropna()
        if len(grouped) >= 2:
            ax.plot(grouped.index, grouped.values, marker="o", markersize=4, linewidth=1.8,
                    color=t["colors"][i], label=f"rata-rata {col}")
    _style(ax, f"Tren Bulanan berdasarkan {dt_col}", "Periode", "Rata-rata")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    return {
        "title": f"Tren Bulanan ({dt_col})",
        "caption": f"Rata-rata kolom numerik per bulan berdasarkan '{dt_col}'.",
        "path": _save(fig, out_dir, "05_tren_waktu", t),
    }


def generate_auto_charts(df: pd.DataFrame, dataset_id: str, theme: str | None = None) -> list[dict[str, Any]]:
    config.ensure_dirs()
    theme_name = "dark" if str(theme or config.CHART_THEME).lower() == "dark" else "light"
    t = _apply_theme(theme_name)
    out_dir = config.ARTIFACTS_DIR / "charts" / dataset_id / theme_name
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if df is None or df.empty:
        return []
    types = detect_column_types(df)
    numeric = [c for c in types["numeric"] if not is_id_like(c, df[c]) and df[c].notna().any()][:10]
    categorical = [c for c in types["categorical"] if 2 <= df[c].dropna().nunique() <= 15]

    charts: list[dict[str, Any]] = []
    for builder in (
        lambda: _missing_chart(df, out_dir, t),
        lambda: _distribution_chart(df, numeric, out_dir, t),
        lambda: _correlation_chart(df, numeric, out_dir, t),
    ):
        try:
            item = builder()
            if item:
                charts.append(item)
        except Exception:
            plt.close("all")

    for i, col in enumerate(categorical[:2]):
        try:
            item = _category_chart(df, col, out_dir, i, t)
            if item:
                charts.append(item)
        except Exception:
            plt.close("all")

    for dt_col in types["datetime"][:1]:
        try:
            item = _time_chart(df, dt_col, numeric, out_dir, t)
            if item:
                charts.append(item)
        except Exception:
            plt.close("all")

    return charts[:6]
