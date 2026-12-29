"""Statistical diagnostics, confidence interval, dan grafik diagnostik Tahap 2."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import config
from .data_utils import is_id_like
from .metrics import compute_metrics, normalize_task, primary_metric


def _f(value: Any, digits: int = 4) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return round(val, digits)


def _status_from_p(p: float | None, alpha: float = 0.05) -> str:
    if p is None:
        return "tidak dapat dihitung"
    return "lolos" if p >= alpha else "perlu ditinjau"


def _vif_for_matrix(values: np.ndarray, names: list[str]) -> list[dict[str, Any]]:
    n, k = values.shape
    if n < 10 or k < 2:
        return []
    results: list[dict[str, Any]] = []
    for j in range(k):
        y = values[:, j]
        X = np.delete(values, j, axis=1)
        X = np.column_stack([np.ones(n), X])
        try:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ beta
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
            vif = 1.0 / max(1.0 - r2, 1e-6) if r2 < 0.999999 else 999.0
        except Exception:
            continue
        results.append({"feature": names[j], "vif": _f(vif, 3)})
    results.sort(key=lambda item: float(item["vif"] or 0), reverse=True)
    return results


def build_data_diagnostics(df: pd.DataFrame, target: str, task: str) -> dict[str, Any]:
    task = normalize_task(task)
    warnings_list: list[str] = []
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    missing_pct = _f(float(df.isna().sum().sum() / max(n_rows * n_cols, 1) * 100.0), 2)
    duplicates = int(df.duplicated().sum())
    if duplicates:
        warnings_list.append(f"{duplicates} baris duplikat ditemukan.")

    target_info: dict[str, Any] = {
        "name": target,
        "missing_pct": _f(float(df[target].isna().mean() * 100.0), 2) if target in df.columns else None,
    }
    if target in df.columns:
        y_raw = df[target].dropna()
        if task in ("classification", "ordinal_classification"):
            counts = y_raw.astype(str).value_counts()
            total = int(counts.sum())
            target_info["kind"] = "categorical"
            target_info["n_classes"] = int(len(counts))
            target_info["class_counts"] = {str(k): int(v) for k, v in counts.head(20).items()}
            if len(counts):
                minority = int(counts.min())
                majority = int(counts.max())
                ratio = majority / max(minority, 1)
                target_info["imbalance_ratio"] = _f(ratio, 2)
                target_info["minority_pct"] = _f(minority / max(total, 1) * 100.0, 2)
                if ratio >= 3 or (total > 0 and minority / total < 0.05):
                    warnings_list.append(
                        f"Distribusi kelas tidak seimbang (rasio mayoritas/minoritas {ratio:.1f}; minoritas {minority / max(total, 1) * 100:.1f}%)."
                    )
        else:
            y_num = pd.to_numeric(y_raw, errors="coerce").dropna()
            if len(y_num):
                target_info.update({
                    "kind": "numeric",
                    "count": int(len(y_num)),
                    "mean": _f(y_num.mean()),
                    "std": _f(y_num.std()),
                    "min": _f(y_num.min()),
                    "q1": _f(y_num.quantile(0.25)),
                    "median": _f(y_num.median()),
                    "q3": _f(y_num.quantile(0.75)),
                    "max": _f(y_num.max()),
                    "skewness": _f(y_num.skew()),
                    "kurtosis": _f(y_num.kurtosis()),
                })
                if y_num.nunique() > 1 and target_info["skewness"] is not None and abs(float(target_info["skewness"])) > 1.0:
                    warnings_list.append(f"Target numerik condong (skewness {target_info['skewness']}).")
                if task == "count_prediction":
                    mean = float(y_num.mean())
                    var = float(y_num.var(ddof=1)) if len(y_num) > 1 else 0.0
                    dispersion = var / mean if mean > 0 else None
                    target_info["mean"] = _f(mean)
                    target_info["variance"] = _f(var)
                    target_info["dispersion_index"] = _f(dispersion)
                    if dispersion is not None and dispersion > 1.5:
                        warnings_list.append(
                            f"Indikasi overdispersion (variance/mean={dispersion:.2f}); pertimbangkan model count yang sesuai."
                        )

    # Pemeriksaan outlier pada fitur numerik (bukan target).
    outliers: list[dict[str, Any]] = []
    numeric_cols: list[str] = []
    for col in df.columns:
        if str(col) == str(target):
            continue
        s = pd.to_numeric(df[col], errors="coerce") if not pd.api.types.is_datetime64_any_dtype(df[col]) else pd.Series(dtype=float)
        if s.notna().sum() < 5:
            continue
        if is_id_like(str(col), df[col]):
            continue
        numeric_cols.append(str(col))
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((s < low) | (s > high)).sum())
            pct = count / max(int(s.notna().sum()), 1) * 100.0
            if count:
                outliers.append({"feature": str(col), "count": count, "pct": _f(pct, 2)})
    outliers.sort(key=lambda item: item["count"], reverse=True)
    if outliers:
        top = outliers[0]
        if float(top["pct"] or 0) >= 5.0:
            warnings_list.append(f"Fitur '{top['feature']}' memiliki {top['pct']}% outlier IQR.")

    # Multikolinearitas fitur numerik asli.
    vif: list[dict[str, Any]] = []
    condition_number: float | None = None
    if len(numeric_cols) >= 2:
        mat = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        if len(mat) > 5000:
            mat = mat.sample(5000, random_state=42)
        mat = mat.fillna(mat.median(numeric_only=True)).fillna(0.0)
        keep = [c for c in mat.columns if float(mat[c].std() or 0.0) > 1e-12]
        if len(keep) >= 2:
            values = mat[keep].to_numpy(dtype=float)
            std = values.std(axis=0)
            std[std <= 1e-12] = 1.0
            standardized = (values - values.mean(axis=0)) / std
            try:
                sing = np.linalg.svd(standardized, compute_uv=False)
                if sing.size and sing[-1] > 1e-12:
                    condition_number = _f(float(sing[0] / sing[-1]), 2)
            except Exception:
                condition_number = None
            vif = _vif_for_matrix(standardized, [str(c) for c in keep])
            high = [item for item in vif if float(item["vif"] or 0) >= 10.0]
            if high:
                warnings_list.append(
                    "Multikolinearitas tinggi terdeteksi (VIF>=10) pada: "
                    + ", ".join(f"{item['feature']} ({item['vif']})" for item in high[:5])
                )
            elif condition_number is not None and condition_number > 30:
                warnings_list.append(f"Condition number fitur numerik tinggi ({condition_number}).")

    if missing_pct is not None and missing_pct >= 10:
        warnings_list.append(f"Proporsi sel kosong {missing_pct}%.")
    if task in ("time_series_forecast",) and not warnings_list:
        warnings_list.append("Validasi temporal dipakai; urutan waktu harus dipastikan benar sebelum interpretasi.")

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicates,
        "target": target_info,
        "outliers": outliers[:10],
        "multicollinearity": {
            "vif": vif[:15],
            "condition_number": condition_number,
            "note": "VIF dihitung pada fitur numerik asli sebelum encoding/imputasi.",
        },
        "warnings": warnings_list,
    }


def _normality(residuals: np.ndarray) -> dict[str, Any]:
    n = len(residuals)
    out: dict[str, Any] = {}
    if n >= 3:
        try:
            jb = stats.jarque_bera(residuals)
            out["jarque_bera_stat"] = _f(jb.statistic)
            out["jarque_bera_p"] = _f(jb.pvalue, 6)
        except Exception:
            pass
        if n <= 5000:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sh = stats.shapiro(residuals)
                out["shapiro_stat"] = _f(sh.statistic)
                out["shapiro_p"] = _f(sh.pvalue, 6)
            except Exception:
                pass
        p = out.get("jarque_bera_p")
        out["status"] = _status_from_p(p)
    else:
        out["status"] = "tidak dapat dihitung"
    return out


def _breusch_pagan(y_true: np.ndarray, residuals: np.ndarray) -> dict[str, Any]:
    n = len(residuals)
    if n < 5:
        return {"p_value": None, "status": "tidak dapat dihitung"}
    e2 = residuals ** 2
    X = np.column_stack([np.ones(n), y_true])
    try:
        beta, *_ = np.linalg.lstsq(X, e2, rcond=None)
        pred = X @ beta
        ss_res = float(np.sum((e2 - pred) ** 2))
        ss_tot = float(np.sum((e2 - np.mean(e2)) ** 2))
        if ss_tot <= 1e-12:
            return {"p_value": None, "status": "tidak dapat dihitung"}
        r2 = 1.0 - ss_res / ss_tot
        stat = n * max(r2, 0.0)
        p = float(stats.chi2.sf(stat, df=1))
        return {
            "stat": _f(stat),
            "p_value": _f(p, 6),
            "status": "lolos" if p >= 0.05 else "perlu ditinjau",
        }
    except Exception:
        return {"p_value": None, "status": "tidak dapat dihitung"}


def _durbin_watson(residuals: np.ndarray) -> float | None:
    denom = float(np.sum(residuals ** 2))
    if len(residuals) < 2 or denom <= 1e-12:
        return None
    num = float(np.sum(np.diff(residuals) ** 2))
    return _f(num / denom)


def _autocorrelation(residuals: np.ndarray, max_lag: int = 5) -> dict[str, Any]:
    n = len(residuals)
    out: dict[str, Any] = {"values": [], "ljung_box_p": None}
    if n < 5:
        return out
    centered = residuals - np.mean(residuals)
    denom = float(np.sum(centered ** 2))
    if denom <= 1e-12:
        return out
    lags = min(max_lag, n - 1)
    acf: list[float] = []
    for k in range(1, lags + 1):
        rho = float(np.sum(centered[:-k] * centered[k:]) / denom)
        acf.append(_f(rho, 4) or 0.0)
    out["values"] = acf
    q = n * (n + 2) * sum((float(rho) ** 2) / max(n - k, 1) for k, rho in enumerate(acf, start=1))
    out["ljung_box_stat"] = _f(q)
    out["ljung_box_p"] = _f(float(stats.chi2.sf(q, df=lags)), 6) if lags > 0 else None
    out["status"] = _status_from_p(out.get("ljung_box_p"))
    return out


def build_model_diagnostics(
    *,
    task: str,
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None = None,
    classes: list[str] | None = None,
    class_order: list[str] | None = None,
    time_values: Any | None = None,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    task = normalize_task(task)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    warnings_list: list[str] = []
    assumptions: dict[str, Any] = {}

    if task in ("regression", "count_prediction", "time_series_forecast"):
        yt_num = yt.astype(float)
        yp_num = yp.astype(float)
        residuals = yt_num - yp_num
        alpha = 1.0 - float(confidence_level)
        q_low, q_high = np.quantile(residuals, [alpha / 2.0, 1.0 - alpha / 2.0]) if len(residuals) else (0.0, 0.0)
        normal = _normality(residuals)
        bp = _breusch_pagan(yt_num, residuals)
        dw = _durbin_watson(residuals)
        assumptions["normality_residuals"] = normal
        assumptions["homoscedasticity_breusch_pagan"] = bp
        assumptions["independence_durbin_watson"] = {
            "stat": dw,
            "status": "lolos" if dw is not None and 1.5 <= dw <= 2.5 else "perlu ditinjau",
            "note": "Nilai mendekati 2 menunjukkan residual tidak berautokorelasi.",
        }
        if normal.get("status") == "perlu ditinjau":
            warnings_list.append("Uji normalitas residual menolak asumsi normalitas (p<0.05).")
        if bp.get("status") == "perlu ditinjau":
            warnings_list.append("Indikasi heteroskedastisitas pada residual (Breusch-Pagan p<0.05).")
        if dw is not None and not (1.5 <= dw <= 2.5):
            warnings_list.append(f"Durbin-Watson {dw} mengindikasikan autokorelasi residual.")

        out: dict[str, Any] = {
            "residuals": {
                "mean": _f(np.mean(residuals)),
                "std": _f(np.std(residuals, ddof=1)) if len(residuals) > 1 else None,
                "median": _f(np.median(residuals)),
                "min": _f(np.min(residuals)),
                "max": _f(np.max(residuals)),
                "skewness": _f(stats.skew(residuals)) if len(residuals) > 2 else None,
                "kurtosis": _f(stats.kurtosis(residuals)) if len(residuals) > 2 else None,
                "outliers_gt_3sd": int(np.sum(np.abs(residuals - np.mean(residuals)) > 3 * max(float(np.std(residuals)), 1e-9))),
            },
            "prediction_interval": {
                "confidence_level": _f(confidence_level, 3),
                "residual_lower": _f(q_low),
                "residual_upper": _f(q_high),
                "note": "Interval prediksi perkiraan: prediksi + residual_lower sampai prediksi + residual_upper.",
            },
            "assumptions": assumptions,
            "warnings": warnings_list,
        }
        if task == "time_series_forecast":
            out["residual_autocorrelation"] = _autocorrelation(residuals)
            if out["residual_autocorrelation"].get("status") == "perlu ditinjau":
                warnings_list.append("Residual time series masih menunjukkan autokorelasi (Ljung-Box p<0.05).")
        return out

    # Klasifikasi / ordinal
    labels = [str(c) for c in (class_order or classes or sorted(set(yt.astype(str).tolist()) | set(yp.astype(str).tolist())))]
    yt_s = yt.astype(str)
    yp_s = yp.astype(str)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt_s, yp_s, labels=labels, average=None, zero_division=0,
    )
    per_class = [
        {
            "class": lab,
            "precision": _f(precision[i]),
            "recall": _f(recall[i]),
            "f1": _f(f1[i]),
            "support": int(support[i]),
        }
        for i, lab in enumerate(labels)
    ]
    total_support = int(sum(int(x) for x in support))
    minority_pct = (_f(min(int(x) for x in support) / max(total_support, 1) * 100.0, 2) if total_support else None)
    if minority_pct is not None and minority_pct < 5:
        warnings_list.append(f"Kelas minoritas hanya {minority_pct}% dari data uji.")
    out = {
        "per_class": per_class,
        "classes_evaluated": labels[:50],
        "confusion_matrix": None,
        "probabilities": None,
        "assumptions": {
            "note": "Model klasifikasi tidak memakai asumsi normalitas/heteroskedastisitas residual; perhatikan keseimbangan kelas dan kalibrasi probabilitas.",
        },
        "warnings": warnings_list,
    }
    if len(labels) <= 12:
        cm = confusion_matrix(yt_s, yp_s, labels=labels)
        out["confusion_matrix"] = {"labels": labels, "matrix": cm.astype(int).tolist()}
    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        prob_info: dict[str, Any] = {}
        if proba.ndim == 2 and proba.shape[1] == len(labels) and proba.shape[0] == len(yt_s):
            prob_info["mean_max_confidence"] = _f(float(np.mean(np.max(proba, axis=1))))
            try:
                from sklearn.metrics import log_loss
                prob_info["log_loss"] = _f(float(log_loss(yt_s, proba, labels=labels)))
            except Exception:
                pass
            if len(labels) == 2:
                y_bin = (yt_s == labels[1]).astype(int)
                try:
                    from sklearn.metrics import brier_score_loss
                    prob_info["brier_score"] = _f(float(brier_score_loss(y_bin, proba[:, 1])))
                except Exception:
                    pass
                if "brier_score" in prob_info and float(prob_info["brier_score"]) > 0.25:
                    warnings_list.append("Brier score > 0.25: probabilitas prediksi belum terkalibrasi baik.")
        elif proba.ndim == 1 and len(labels) == 2 and len(proba) == len(yt_s):
            prob_info["mean_max_confidence"] = _f(float(np.mean(np.maximum(proba, 1 - proba))))
            try:
                from sklearn.metrics import brier_score_loss
                prob_info["brier_score"] = _f(float(brier_score_loss((yt_s == labels[1]).astype(int), proba)))
            except Exception:
                pass
        out["probabilities"] = prob_info or None
    if task == "ordinal_classification" and labels:
        index = {c: i for i, c in enumerate(labels)}
        ti = np.array([index.get(v, 0) for v in yt_s], dtype=int)
        pi = np.array([index.get(v, 0) for v in yp_s], dtype=int)
        adjacent = float(np.mean(np.abs(ti - pi) <= 1))
        out["adjacent_accuracy"] = _f(adjacent)
    return out


def bootstrap_intervals(
    task: str,
    y_true: Any,
    y_pred: Any,
    *,
    y_proba: np.ndarray | None = None,
    classes: list[str] | None = None,
    class_order: list[str] | None = None,
    iterations: int = 300,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    n = len(y_true)
    if iterations <= 0 or n == 0:
        return {"iterations": 0, "confidence_level": confidence_level, "metrics": {}}
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    proba = np.asarray(y_proba, dtype=float) if y_proba is not None else None
    point = compute_metrics(task, yt, yp, proba=proba, classes=classes, class_order=class_order)
    samples: dict[str, list[float]] = {k: [] for k, v in point.items() if v is not None}
    rng = np.random.default_rng(random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(int(iterations)):
            idx = rng.integers(0, n, n)
            try:
                boot = compute_metrics(
                    task, yt[idx], yp[idx],
                    proba=proba[idx] if proba is not None else None,
                    classes=classes, class_order=class_order,
                )
            except Exception:
                continue
            for key in samples:
                val = boot.get(key)
                if val is not None:
                    samples[key].append(float(val))
    alpha = 1.0 - float(confidence_level)
    out_metrics: dict[str, Any] = {}
    for key, vals in samples.items():
        if not vals:
            continue
        lower, upper = np.percentile(vals, [alpha / 2 * 100, (1 - alpha / 2) * 100])
        out_metrics[key] = {
            "point": _f(point.get(key)),
            "lower": _f(lower),
            "upper": _f(upper),
            "std": _f(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        }
    return {
        "iterations": int(iterations),
        "confidence_level": float(confidence_level),
        "metrics": out_metrics,
    }


def generate_diagnostic_charts(
    *,
    task: str,
    y_true: Any,
    y_pred: Any,
    model_diag: dict[str, Any],
    out_dir: Path,
    run_id: str,
    time_values: Any | None = None,
) -> list[dict[str, str]]:
    task = normalize_task(task)
    if task not in ("regression", "count_prediction", "time_series_forecast"):
        return []
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = yt - yp
    charts: list[dict[str, str]] = []
    try:
        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        ax.scatter(yp, residuals, s=18, alpha=0.55, color="#2563eb", edgecolor="none")
        ax.axhline(0.0, linestyle="--", color="#111827", linewidth=1.2)
        ax.set_title("Residual vs Prediksi", fontsize=11, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Residual (aktual - prediksi)")
        ax.grid(True, alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        p = out_dir / f"{run_id}_residuals.png"
        fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        charts.append({
            "title": "Residual vs Prediksi",
            "caption": "Pemeriksaan pola residual: sebaran di sekitar nol dan kemungkinan heteroskedastisitas.",
            "path": config.rel(p),
        })
    except Exception:
        plt.close("all")
    try:
        fig = plt.figure(figsize=(5.8, 4.8))
        ax = fig.add_subplot(111)
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title("Q-Q Plot Residual", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = out_dir / f"{run_id}_qq_residuals.png"
        fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        charts.append({
            "title": "Q-Q Plot Residual",
            "caption": "Perbandingan kuantil residual dengan distribusi normal untuk memeriksa asumsi normalitas.",
            "path": config.rel(p),
        })
    except Exception:
        plt.close("all")
    if time_values is not None and len(time_values) == len(residuals):
        try:
            tv = pd.to_datetime(pd.Series(time_values), errors="coerce")
            if tv.notna().any():
                fig, ax = plt.subplots(figsize=(7.0, 4.0))
                ax.plot(tv, residuals, marker="o", markersize=3, linewidth=1.0, color="#2563eb")
                ax.axhline(0.0, linestyle="--", color="#111827", linewidth=1.1)
                ax.set_title("Residual terhadap Waktu", fontsize=11, fontweight="bold")
                ax.set_xlabel("Waktu")
                ax.set_ylabel("Residual")
                ax.grid(True, alpha=0.3)
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
                fig.tight_layout()
                p = out_dir / f"{run_id}_residual_time.png"
                fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                charts.append({
                    "title": "Residual terhadap Waktu",
                    "caption": "Pemeriksaan autokorelasi/struktur waktu pada residual model.",
                    "path": config.rel(p),
                })
        except Exception:
            plt.close("all")
    return charts
