"""Statistik inferensial: ringkasan, uji-t, ANOVA, korelasi, regresi, chi-square, normalitas."""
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

from datalab.profiling import _AnalysisError, _MAX_CORRELATION_PAIRS, _resolve_and_load, _round
from datalab.visualization import _require_column, _require_numeric_column

_STATS_METHODS = {
    "summary",
    "t_test",
    "anova",
    "correlation",
    "regression",
    "chi_square",
    "normality",
}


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
