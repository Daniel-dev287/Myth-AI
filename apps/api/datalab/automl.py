"""Auto-ML dengan protokol validasi ilmiah Tahap 2.

Alur utama:
1. Data dibersihkan dan target divalidasi sesuai jenis masalah.
2. Test set diisolasi sejak awal (acak/stratified atau periode terakhir).
3. Model dibandingkan memakai repeated K-Fold CV / stratified CV / temporal
   rolling-origin pada data non-test. Pemilihan model hanya memakai CV.
4. Model terpilih dilatih ulang pada seluruh data non-test lalu dievaluasi
   sekali pada test set, disertai bootstrap CI dan diagnostik statistik.
"""

from __future__ import annotations

import math
import uuid
import warnings
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from . import agent
from . import charts as charts_mod
from . import config
from . import diagnostics
from . import forecasting
from . import metrics as metrics_mod
from . import problem_types
from . import validation
from .data_utils import detect_column_types, is_id_like
from .ordinal import OrdinalCumulativeClassifier

MAX_ROWS = 20_000
COLORS = ["#2563eb", "#f97316", "#10b981", "#ef4444", "#8b5cf6"]
SVM_MAX_TRAIN = 5000


def _to_py(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def detect_task(y: pd.Series) -> str:
    """Heuristik lama dipertahankan untuk kompatibilitas; gunakan problem_types."""
    if pd.api.types.is_numeric_dtype(y):
        nunique = int(y.nunique())
        if nunique > 15:
            return "regression"
        if pd.api.types.is_float_dtype(y) and nunique > 10:
            return "regression"
    return "classification"


def _algorithm_registry(task: str, class_order: list[str] | None = None) -> dict[str, Any]:
    task = metrics_mod.normalize_task(task)
    rs = 42
    if task == "classification":
        return {
            "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=150, random_state=rs, n_jobs=2),
            "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=200, random_state=rs, n_jobs=2),
            "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=120, random_state=rs),
            "Histogram Gradient Boosting": lambda: HistGradientBoostingClassifier(max_iter=150, random_state=rs),
            "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=7, n_jobs=2),
            "Support Vector Machine (RBF)": lambda: SVC(C=1.0, kernel="rbf", gamma="scale"),
            "Neural Network (MLP)": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=rs),
        }
    if task == "ordinal_classification":
        bases: dict[str, Any] = {
            "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=150, random_state=rs, n_jobs=2),
            "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=200, random_state=rs, n_jobs=2),
            "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=120, random_state=rs),
            "Histogram Gradient Boosting": lambda: HistGradientBoostingClassifier(max_iter=150, random_state=rs),
            "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=7, n_jobs=2),
            "Neural Network (MLP)": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=rs),
        }
        return {
            name: (lambda factory=factory: OrdinalCumulativeClassifier(estimator=factory(), class_order=class_order))
            for name, factory in bases.items()
        }
    if task == "count_prediction":
        return {
            "Poisson Gradient Boosting": lambda: HistGradientBoostingRegressor(
                loss="poisson", max_iter=150, random_state=rs
            ),
            "Random Forest": lambda: RandomForestRegressor(n_estimators=150, random_state=rs, n_jobs=2),
            "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=200, random_state=rs, n_jobs=2),
            "Gradient Boosting": lambda: GradientBoostingRegressor(loss="poisson", n_estimators=120, random_state=rs),
            "Ridge": lambda: Ridge(alpha=1.0),
        }
    if task == "time_series_forecast":
        return {
            "Ridge": lambda: Ridge(alpha=1.0),
            "Random Forest": lambda: RandomForestRegressor(n_estimators=150, random_state=rs, n_jobs=2),
            "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=200, random_state=rs, n_jobs=2),
            "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=120, random_state=rs),
            "Histogram Gradient Boosting": lambda: HistGradientBoostingRegressor(max_iter=150, random_state=rs),
        }
    return {
        "Ridge": lambda: Ridge(alpha=1.0),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=150, random_state=rs, n_jobs=2),
        "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=200, random_state=rs, n_jobs=2),
        "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=120, random_state=rs),
        "Histogram Gradient Boosting": lambda: HistGradientBoostingRegressor(max_iter=150, random_state=rs),
        "K-Nearest Neighbors": lambda: KNeighborsRegressor(n_neighbors=7, n_jobs=2),
        "Support Vector Machine (RBF)": lambda: TransformedTargetRegressor(
            regressor=SVR(C=1.0, kernel="rbf", gamma="scale"), transformer=StandardScaler()
        ),
        "Neural Network (MLP)": lambda: TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=rs),
            transformer=StandardScaler(),
        ),
    }


def available_algorithms(task: str) -> list[str]:
    return list(_algorithm_registry(task).keys())


def _default_algorithms(task: str, available: list[str]) -> list[str]:
    task = metrics_mod.normalize_task(task)
    if task in ("classification", "ordinal_classification"):
        names = ["Logistic Regression", "Random Forest"]
    elif task == "count_prediction":
        names = ["Poisson Gradient Boosting", "Random Forest"]
    else:
        names = ["Ridge", "Random Forest"]
    return [n for n in names if n in available] or list(available[:2])


def _validate_algorithms(names: list[str] | None, available: list[str]) -> list[str]:
    mapping = {a.lower(): a for a in available}
    chosen: list[str] = []
    for name in names or []:
        key = str(name).strip().lower()
        if key in mapping and mapping[key] not in chosen:
            chosen.append(mapping[key])
    return chosen


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Tidak diketahui")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=40, sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def clean_data(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    notes: list[str] = []
    info: dict[str, Any] = {
        "rows_original": int(len(df)),
        "duplicates_removed": 0,
        "rows_target_missing_removed": 0,
        "rows_missing_removed": 0,
        "rows_invalid_target_removed": 0,
        "rows_remaining": 0,
        "missing_strategy": "hapus baris dengan nilai kosong (dropna) + hapus duplikat",
        "fallback_impute": False,
    }
    if len(df) == 0:
        raise ValueError("Dataset kosong.")

    work = df.drop_duplicates()
    info["duplicates_removed"] = int(len(df) - len(work))
    if info["duplicates_removed"]:
        notes.append(f"Data dibersihkan: {info['duplicates_removed']} baris duplikat dihapus otomatis.")

    before = len(work)
    work = work.dropna(subset=[target])
    info["rows_target_missing_removed"] = int(before - len(work))
    if info["rows_target_missing_removed"]:
        notes.append(f"{info['rows_target_missing_removed']} baris dengan target kosong dihapus.")

    before = len(work)
    complete = work.dropna()
    dropped = int(before - len(complete))
    if len(complete) >= 20:
        work = complete
        info["rows_missing_removed"] = dropped
        if dropped:
            notes.append(
                f"Data dibersihkan: {dropped} baris yang mengandung nilai kosong/NaN dihapus otomatis "
                "sebelum training."
            )
    else:
        info["missing_strategy"] = "imputasi otomatis (median untuk numerik, 'Tidak diketahui' untuk kategori)"
        info["fallback_impute"] = True
        notes.append(
            f"Terlalu banyak nilai kosong (hanya {len(complete)} baris lengkap). Baris tidak dihapus; "
            "nilai kosong diimputasi otomatis saat training."
        )

    work = work.reset_index(drop=True)
    info["rows_remaining"] = int(len(work))
    if info["rows_remaining"] < 20:
        raise ValueError(
            f"Butuh minimal 20 baris bersih untuk Auto-ML (tersisa {info['rows_remaining']} setelah "
            f"{info['duplicates_removed']} duplikat dan {info['rows_target_missing_removed']} target kosong dihapus)."
        )
    return work, info, notes


def _context_for_ai(df: pd.DataFrame, target: str, task: str, cleaning: dict[str, Any]) -> str:
    lines = [
        f"{cleaning.get('rows_remaining', len(df))} baris bersih x {df.shape[1]} kolom.",
        f"Duplikat dihapus: {cleaning.get('duplicates_removed', 0)} | baris NaN dihapus: {cleaning.get('rows_missing_removed', 0)}.",
        f"Jenis masalah: {problem_types.task_label(task)} ({task}).",
    ]
    for col in list(df.columns)[:30]:
        s = df[col]
        lines.append(f"- {col}: {s.dtype}, unik={int(s.nunique(dropna=True))}, kosong={int(s.isna().sum())}")
    y = df[target]
    if task in ("classification", "ordinal_classification"):
        vc = y.astype(str).value_counts().head(12)
        lines.append("Distribusi kelas target: " + ", ".join(f"{k}={int(v)}" for k, v in vc.items()))
    else:
        yn = pd.to_numeric(y, errors="coerce")
        lines.append(f"Target numerik: min={yn.min():.3f}, median={yn.median():.3f}, max={yn.max():.3f}.")
    return "\n".join(lines)


def _quick_summary(df: pd.DataFrame) -> str:
    head = df.head(3).to_string(index=False, max_colwidth=30)
    return (
        f"Bentuk data: {df.shape[0]:,} baris x {df.shape[1]} kolom.\n"
        f"Kolom: {', '.join(map(str, df.columns[:40]))}\n"
        f"Contoh 3 baris:\n{head}"
    )


def _natural_key(value: str) -> tuple[Any, ...]:
    parts: list[Any] = []
    digits = ""
    for ch in str(value):
        if ch.isdigit():
            digits += ch
        else:
            if digits:
                parts.append(int(digits))
                digits = ""
            parts.append(ch.lower())
    if digits:
        parts.append(int(digits))
    return tuple(parts)


def _ordered_classes(classes: list[str], class_order: list[str] | None, raw_target: pd.Series) -> list[str]:
    present = set(classes)
    if class_order:
        order = [str(c) for c in class_order]
        if len(order) != len(set(order)):
            raise ValueError("class_order tidak boleh berisi kelas duplikat.")
        missing = sorted(present - set(order))
        if missing:
            raise ValueError(
                "class_order harus memuat semua kelas target. Kelas yang belum ada: " + ", ".join(missing[:10])
            )
        return [c for c in order if c in present]
    numeric_raw = pd.to_numeric(raw_target, errors="coerce")
    if numeric_raw.notna().all():
        mapping = {str(v): float(v) for v in numeric_raw.dropna().unique()}
        if all(c in mapping for c in present):
            return sorted(classes, key=lambda c: mapping.get(c, 0.0))
    return sorted(classes, key=_natural_key)


def _predict_with_proba(pipe: Pipeline, X: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray | None]:
    pred = pipe.predict(X)
    proba = None
    if task in ("classification", "ordinal_classification"):
        model = pipe.named_steps["model"]
        if hasattr(model, "predict_proba"):
            try:
                proba = np.asarray(pipe.predict_proba(X), dtype=float)
            except Exception:
                proba = None
        elif hasattr(model, "decision_function"):
            try:
                score = np.asarray(pipe.decision_function(X), dtype=float)
                if score.ndim == 1:
                    proba = score
            except Exception:
                proba = None
    return pred, proba


def _fit_pipeline(
    *,
    name: str,
    factory: Any,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    notes: list[str],
    silent_subsample: bool = False,
) -> Pipeline:
    estimator = factory()
    fit_X, fit_y = X_train, y_train
    if name == "Support Vector Machine (RBF)" and len(X_train) > SVM_MAX_TRAIN:
        sampled = X_train.sample(SVM_MAX_TRAIN, random_state=random_state)
        fit_X, fit_y = sampled, y_train.loc[sampled.index]
        if not silent_subsample:
            notes.append(f"SVM dilatih pada subsampel {SVM_MAX_TRAIN:,} baris agar tetap cepat.")
    pipe = Pipeline([("pre", preprocessor), ("model", estimator)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        pipe.fit(fit_X, fit_y)
    return pipe


def _aggregate_folds(fold_metrics: list[dict[str, Any]], primary_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    keys: list[str] = []
    for row in fold_metrics:
        for key in row:
            if key not in keys:
                keys.append(key)
    mean: dict[str, Any] = {}
    std: dict[str, Any] = {}
    for key in keys:
        vals = [float(row[key]) for row in fold_metrics if isinstance(row.get(key), (int, float))]
        if not vals:
            continue
        mean[key] = round(float(np.mean(vals)), 4)
        std[key] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return mean, std


def run_automl(
    df: pd.DataFrame,
    target: str,
    *,
    task: str = "auto",
    test_size: float = 0.2,
    random_state: int = 42,
    dataset_id: str = "ds",
    algorithms: list[str] | None = None,
    algorithm_choice: dict[str, Any] | None = None,
    use_ai: bool = False,
    model: str | None = None,
    summary: str = "",
    clean: bool = True,
    validation_strategy: str = "cv",
    cv_folds: int = 5,
    cv_repeats: int = 1,
    val_size: float = 0.2,
    time_column: str | None = None,
    forecast_horizon: int = 1,
    class_order: list[str] | None = None,
    confidence_level: float = 0.95,
    bootstrap_iterations: int = 300,
    purge_gap: int = 0,
) -> dict[str, Any]:
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")
    task_key = str(task or "auto").strip().lower()
    if task_key != "auto":
        task_key = metrics_mod.normalize_task(task_key)
        if task_key not in problem_types.PROBLEM_TYPES:
            raise ValueError(
                "Jenis tugas tidak dikenal. Pilihan: auto, " + ", ".join(problem_types.PROBLEM_TYPES) + "."
            )
    if not (0.05 <= float(test_size) <= 0.5):
        raise ValueError("test_size harus antara 0.05 dan 0.5.")
    if int(cv_folds) < 2:
        raise ValueError("cv_folds minimal 2.")
    if int(cv_repeats) < 1:
        raise ValueError("cv_repeats minimal 1.")
    if not (0.5 <= float(confidence_level) < 1.0):
        raise ValueError("confidence_level harus antara 0.5 dan <1.")
    if int(bootstrap_iterations) < 0 or int(bootstrap_iterations) > 2000:
        raise ValueError("bootstrap_iterations harus antara 0 dan 2000.")
    if int(forecast_horizon) < 1:
        raise ValueError("forecast_horizon minimal 1.")
    if int(purge_gap) < 0:
        raise ValueError("purge_gap tidak boleh negatif.")

    recommendation = problem_types.recommend_problem_type(df, target, time_column)
    resolved_task = recommendation["recommended"] if task_key == "auto" else task_key
    notes: list[str] = []
    if task_key == "auto":
        notes.append(
            f"Jenis masalah ditentukan dari rekomendasi otomatis: {problem_types.task_label(resolved_task)}."
        )

    if clean:
        data, cleaning, clean_notes = clean_data(df, target)
        notes.extend(clean_notes)
    else:
        data = df.dropna(subset=[target]).reset_index(drop=True)
        cleaning = {
            "rows_original": int(len(df)), "duplicates_removed": 0,
            "rows_target_missing_removed": int(len(df) - len(data)),
            "rows_missing_removed": 0, "rows_invalid_target_removed": 0,
            "rows_remaining": int(len(data)),
            "missing_strategy": "tanpa pembersihan otomatis (imputasi di pipeline)",
            "fallback_impute": True,
        }
        if len(data) < 20:
            raise ValueError("Butuh minimal 20 baris dengan target terisi untuk menjalankan Auto-ML.")

    # Tentukan kolom waktu sebelum sampling agar data time series tetap urut.
    detected_time_cols = [c for c in detect_column_types(data).get("datetime", []) if str(c) != str(target)]
    resolved_time_col = str(time_column) if time_column else None
    if resolved_time_col and resolved_time_col not in data.columns:
        raise ValueError(f"Kolom waktu '{resolved_time_col}' tidak ditemukan.")
    if resolved_task == "time_series_forecast" or str(validation_strategy or "cv").lower() in ("temporal", "temporal_holdout"):
        if not resolved_time_col:
            if len(detected_time_cols) == 1:
                resolved_time_col = str(detected_time_cols[0])
            elif detected_time_cols:
                candidates = ", ".join(map(str, detected_time_cols[:8]))
                raise ValueError(f"Pilih time_column secara eksplisit. Kandidat kolom waktu: {candidates}.")
    if resolved_task == "time_series_forecast" and not resolved_time_col:
        raise ValueError(
            "Peramalan time series membutuhkan time_column. Pilih kolom tanggal/waktu atau konversi data terlebih dahulu."
        )

    if len(data) > MAX_ROWS:
        if resolved_task == "time_series_forecast" and resolved_time_col:
            parsed_order = pd.to_datetime(data[resolved_time_col], errors="coerce", format="mixed")
            ordered = data.assign(__myth_order=parsed_order).sort_values(
                "__myth_order", kind="stable"
            ).tail(MAX_ROWS)
            data = ordered.drop(columns=["__myth_order"]).reset_index(drop=True)
            cleaning["rows_sampled"] = int(MAX_ROWS)
            notes.append(f"Dataset besar: Auto-ML memakai {MAX_ROWS:,} baris terakhir sesuai urutan waktu.")
        else:
            data = data.sample(MAX_ROWS, random_state=random_state).reset_index(drop=True)
            cleaning["rows_sampled"] = int(MAX_ROWS)
            notes.append(f"Dataset besar: Auto-ML memakai sampel acak {MAX_ROWS:,} baris.")

    return _run_automl_core(
        data=data, target=target, resolved_task=resolved_task, task_key=task_key,
        recommendation=recommendation, cleaning=cleaning, notes=notes,
        test_size=test_size, random_state=random_state, dataset_id=dataset_id,
        algorithms=algorithms, algorithm_choice=algorithm_choice, use_ai=use_ai,
        model=model, summary=summary, validation_strategy=validation_strategy,
        cv_folds=cv_folds, cv_repeats=cv_repeats, val_size=val_size,
        resolved_time_col=resolved_time_col, forecast_horizon=forecast_horizon,
        class_order=class_order, confidence_level=confidence_level,
        bootstrap_iterations=bootstrap_iterations, purge_gap=purge_gap,
    )


def _run_automl_core(
    *,
    data: pd.DataFrame,
    target: str,
    resolved_task: str,
    task_key: str,
    recommendation: dict[str, Any],
    cleaning: dict[str, Any],
    notes: list[str],
    test_size: float,
    random_state: int,
    dataset_id: str,
    algorithms: list[str] | None,
    algorithm_choice: dict[str, Any] | None,
    use_ai: bool,
    model: str | None,
    summary: str,
    validation_strategy: str,
    cv_folds: int,
    cv_repeats: int,
    val_size: float,
    resolved_time_col: str | None,
    forecast_horizon: int,
    class_order: list[str] | None,
    confidence_level: float,
    bootstrap_iterations: int,
    purge_gap: int,
) -> dict[str, Any]:
    classes: list[str] = []
    forecast_meta: dict[str, Any] | None = None
    times_out: pd.Series | None = None
    time_order_arr: np.ndarray | None = None
    X: pd.DataFrame
    y: pd.Series

    if resolved_task == "time_series_forecast":
        assert resolved_time_col is not None
        X, y, times_out, forecast_meta = forecasting.build_supervised(
            data, target, resolved_time_col, horizon=int(forecast_horizon)
        )
        if forecast_meta.get("dropped_invalid_time_or_target"):
            notes.append(
                f"{forecast_meta['dropped_invalid_time_or_target']} baris dengan waktu/target tidak valid diabaikan."
            )
        time_order_arr = pd.to_datetime(times_out, errors="coerce").to_numpy()
        classes = []
    else:
        frame = data.copy().reset_index(drop=True)
        raw_target = frame[target]
        if resolved_task in ("classification", "ordinal_classification"):
            y_str = raw_target.astype(str)
            counts = y_str.value_counts()
            small = counts[counts < 2].index.tolist()
            if small:
                mask = ~y_str.isin(small)
                frame = frame[mask].reset_index(drop=True)
                y_str = y_str[mask].reset_index(drop=True)
                notes.append(f"Kelas dengan <2 baris diabaikan: {', '.join(map(str, small[:8]))}.")
            if y_str.nunique() < 2:
                raise ValueError("Target klasifikasi hanya punya satu kelas yang valid.")
            if y_str.nunique() > 50:
                raise ValueError(f"Target punya {y_str.nunique()} kelas; terlalu banyak untuk Auto-ML baseline. Pilih target lain.")
            base_classes = sorted(y_str.unique().tolist())
            if resolved_task == "ordinal_classification":
                classes = _ordered_classes(base_classes, class_order, raw_target)
            else:
                classes = base_classes
            if len(classes) < 2:
                raise ValueError("Klasifikasi ordinal membutuhkan minimal 2 kelas terurut.")
            y = y_str
        else:
            y_num = pd.to_numeric(raw_target, errors="coerce")
            mask = y_num.notna()
            invalid = int((~mask).sum())
            if invalid:
                cleaning["rows_invalid_target_removed"] = invalid
                notes.append(f"{invalid} baris dengan target non-numerik diabaikan.")
                frame = frame[mask].reset_index(drop=True)
                y_num = y_num[mask].reset_index(drop=True)
            if len(y_num) < 20:
                raise ValueError(f"Baris valid terlalu sedikit untuk {problem_types.task_label(resolved_task)}.")
            if y_num.nunique() < 2:
                raise ValueError("Target konstan/tidak memiliki variasi; tidak dapat dilatih.")
            if resolved_task == "count_prediction":
                if bool((y_num < 0).any()):
                    raise ValueError(
                        "Target count_prediction harus bilangan bulat non-negatif; gunakan regresi untuk target negatif."
                    )
                if bool(((y_num % 1).abs() > 1e-9).any()):
                    raise ValueError(
                        "Target count_prediction harus bilangan bulat non-negatif; gunakan regresi untuk target kontinu."
                    )
            y = y_num
            classes = []

        if len(frame) < 20:
            raise ValueError(
                f"Butuh minimal 20 baris valid untuk Auto-ML (tersisa {len(frame)} setelah pemfilteran target)."
            )
        if (
            resolved_task != "time_series_forecast"
            and str(validation_strategy or "cv").lower() in ("temporal", "temporal_holdout")
        ):
            if not resolved_time_col:
                raise ValueError(
                    "Validasi temporal membutuhkan time_column. Pilih kolom tanggal/waktu pada dataset."
                )
            if resolved_time_col not in frame.columns:
                raise ValueError(f"Kolom waktu '{resolved_time_col}' tidak ditemukan.")
            parsed_times = pd.to_datetime(frame[resolved_time_col], errors="coerce", format="mixed")
            bad_times = int(parsed_times.isna().sum())
            if bad_times:
                raise ValueError(
                    f"Kolom waktu '{resolved_time_col}' memiliki {bad_times} nilai tidak valid/tidak dapat diurutkan."
                )
            time_order_arr = parsed_times.to_numpy()
        X = frame.drop(columns=[target]).copy()

    empty_cols = [c for c in X.columns if X[c].notna().sum() == 0]
    if empty_cols:
        X = X.drop(columns=empty_cols)
        notes.append(f"Kolom kosong seluruhnya diabaikan: {', '.join(map(str, empty_cols[:8]))}.")
    id_cols = [c for c in X.columns if is_id_like(str(c), X[c])]
    if id_cols:
        X = X.drop(columns=id_cols)
        notes.append(f"Kolom ID diabaikan agar model tidak bocor/overfit: {', '.join(map(str, id_cols[:8]))}.")
    if X.shape[1] == 0:
        raise ValueError("Tidak ada kolom fitur yang tersisa setelah kolom target/ID diabaikan.")

    detected_dates = set(detect_column_types(X).get("datetime", []))
    datetime_columns: list[str] = []
    categorical_columns: list[str] = []
    numeric_columns: list[str] = []
    for col in list(X.columns):
        if col in detected_dates or pd.api.types.is_datetime64_any_dtype(X[col]):
            datetime_columns.append(str(col))
            parsed = pd.to_datetime(X[col], errors="coerce", format="mixed")
            X[col] = (parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        elif not (pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col])):
            categorical_columns.append(str(col))
            X[col] = X[col].astype(object).where(X[col].notna(), "Tidak diketahui").astype(str)
        else:
            numeric_columns.append(str(col))
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    if resolved_task == "time_series_forecast":
        requested = str(validation_strategy or "cv").strip().lower()
        split_strategy = "temporal_holdout" if requested in ("holdout", "temporal_holdout") else "temporal"
        effective_gap = max(int(purge_gap), int(forecast_horizon))
    else:
        split_strategy = str(validation_strategy or "cv").strip().lower()
        if split_strategy not in ("cv", "holdout", "temporal", "temporal_holdout"):
            raise ValueError("validation_strategy harus 'cv', 'holdout', 'temporal', atau 'temporal_holdout'.")
        if split_strategy in ("temporal", "temporal_holdout"):
            effective_gap = int(purge_gap)
        else:
            effective_gap = 0

    split = validation.make_splits(
        y.to_numpy(), resolved_task,
        validation_strategy=split_strategy, test_size=float(test_size),
        cv_folds=int(cv_folds), cv_repeats=int(cv_repeats),
        random_state=int(random_state), time_order=time_order_arr,
        purge_gap=effective_gap, val_size=float(val_size),
    )
    if effective_gap:
        notes.append(
            f"Validasi temporal memakai purge gap {effective_gap} baris agar target masa depan tidak bocor ke data latih."
        )

    registry = _algorithm_registry(
        resolved_task, classes if resolved_task == "ordinal_classification" else None
    )
    available = list(registry.keys())
    choice: dict[str, Any]
    if algorithms:
        chosen = _validate_algorithms(algorithms, available)
        if not chosen:
            raise ValueError(f"Algoritma tidak dikenal. Pilihan yang tersedia: {', '.join(available)}")
        choice = {"algorithms": chosen, "reason": "Dipilih manual oleh pengguna.", "per_algoritma": {},
                  "source": "manual", "available": available}
    elif algorithm_choice and _validate_algorithms(algorithm_choice.get("algorithms"), available):
        chosen = _validate_algorithms(algorithm_choice.get("algorithms"), available)
        choice = {**algorithm_choice, "algorithms": chosen, "available": available}
        choice.setdefault("source", "ai")
    elif use_ai:
        ctx = _context_for_ai(data, target, resolved_task, cleaning)
        ai_choice = agent.choose_algorithms(
            task=resolved_task, target=target, available=available,
            summary=summary or _quick_summary(data), model=model or config.AI_MODEL, data_context=ctx,
        )
        chosen = _validate_algorithms(ai_choice.get("algorithms"), available) or _default_algorithms(resolved_task, available)
        choice = {**ai_choice, "algorithms": chosen, "available": available}
        if choice.get("source") != "ai":
            notes.append(f"Pemilihan algoritma oleh AI tidak berhasil: {choice.get('reason', '')}")
    else:
        chosen = _default_algorithms(resolved_task, available)
        choice = {"algorithms": chosen, "reason": "Algoritma default (AI tidak dipakai pada mode ini).",
                  "per_algoritma": {}, "source": "default", "available": available}
    if choice.get("source") == "ai":
        notes.append(f"AI memilih algoritma: {', '.join(choice['algorithms'])}.")
    choice["available"] = available

    primary_key, higher_is_better = metrics_mod.primary_metric(resolved_task)
    preprocessor = _build_preprocessor(X)
    models: dict[str, dict[str, Any]] = {}

    for name in choice["algorithms"]:
        factory = registry[name]
        fold_records: list[dict[str, Any]] = []
        failed = False
        for fold in split["folds"]:
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            try:
                pipe = _fit_pipeline(
                    name=name, factory=factory, preprocessor=clone(preprocessor),
                    X_train=X.iloc[tr_idx], y_train=y.iloc[tr_idx],
                    random_state=int(random_state), notes=notes, silent_subsample=True,
                )
                pred, proba = _predict_with_proba(pipe, X.iloc[va_idx], resolved_task)
                fold_metrics = metrics_mod.compute_metrics(
                    resolved_task, y.iloc[va_idx].to_numpy(), pred,
                    proba=proba, classes=classes or None, class_order=classes or None,
                )
                fold_records.append({
                    "repeat": int(fold.get("repeat", 0)),
                    "fold": int(fold.get("fold", 0)),
                    "metrics": fold_metrics,
                })
            except Exception as exc:
                notes.append(
                    f"Model {name} gagal pada fold {fold.get('fold')}: {type(exc).__name__}: {str(exc)[:160]}"
                )
                failed = True
                break
        if failed or not fold_records:
            continue
        mean, std = _aggregate_folds([row["metrics"] for row in fold_records], primary_key)
        primary_mean = mean.get(primary_key)
        if primary_mean is None:
            notes.append(f"Model {name} tidak memiliki metrik utama {primary_key} yang valid.")
            continue
        models[name] = {
            **mean,
            "cv_mean": mean,
            "cv_std": std,
            "cv": {
                "mean": mean,
                "std": std,
                "primary_metric": primary_key,
                "primary_mean": primary_mean,
                "primary_std": std.get(primary_key),
                "folds": fold_records,
            },
        }

    if not models:
        raise ValueError("Semua model gagal dijalankan. " + " | ".join(notes[-3:]))

    if higher_is_better:
        best_name = max(models, key=lambda n: float(models[n]["cv"]["primary_mean"]))
    else:
        best_name = min(models, key=lambda n: float(models[n]["cv"]["primary_mean"]))

    refit_idx = split["refit_idx"]
    best_pipe = _fit_pipeline(
        name=best_name, factory=registry[best_name], preprocessor=clone(preprocessor),
        X_train=X.iloc[refit_idx], y_train=y.iloc[refit_idx],
        random_state=int(random_state), notes=notes, silent_subsample=False,
    )
    test_idx = split["test_idx"]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]
    best_pred, best_test_proba = _predict_with_proba(best_pipe, X_test, resolved_task)
    test_metrics = metrics_mod.compute_metrics(
        resolved_task, y_test.to_numpy(), best_pred,
        proba=best_test_proba, classes=classes or None, class_order=classes or None,
    )
    bootstrap = diagnostics.bootstrap_intervals(
        resolved_task, y_test.to_numpy(), best_pred, y_proba=best_test_proba,
        classes=classes or None, class_order=classes or None,
        iterations=int(bootstrap_iterations), confidence_level=float(confidence_level),
        random_state=int(random_state),
    )
    models[best_name]["test"] = {
        "metrics": test_metrics,
        "confidence_interval": bootstrap.get("metrics", {}),
        "n_test": int(len(test_idx)),
    }

    test_time_values = None
    if resolved_task == "time_series_forecast" and times_out is not None:
        test_time_values = times_out.iloc[test_idx].to_numpy()
    elif split.get("time_ordered") and time_order_arr is not None:
        test_time_values = np.asarray(time_order_arr)[test_idx]

    data_diag = diagnostics.build_data_diagnostics(data, target, resolved_task)
    model_y_true = y_test.to_numpy()
    if resolved_task in ("classification", "ordinal_classification"):
        model_y_true = np.asarray([str(v) for v in model_y_true])
    model_diag = diagnostics.build_model_diagnostics(
        task=resolved_task, y_true=model_y_true, y_pred=best_pred,
        y_proba=best_test_proba, classes=classes or None,
        class_order=classes if resolved_task == "ordinal_classification" else None,
        time_values=test_time_values, confidence_level=float(confidence_level),
    )

    best_model = best_pipe.named_steps["model"]
    pre = best_pipe.named_steps["pre"]
    importance: list[dict[str, Any]] = []
    try:
        names = [str(n) for n in pre.get_feature_names_out()]
        vals = None
        if hasattr(best_model, "feature_importances_"):
            vals = np.asarray(best_model.feature_importances_, dtype=float)
        elif hasattr(best_model, "coef_"):
            coef = np.atleast_2d(np.asarray(best_model.coef_, dtype=float))
            vals = np.mean(np.abs(coef), axis=0)
        if vals is not None and len(vals) == len(names):
            order = np.argsort(vals)[::-1][:15]
            importance = [{"feature": names[i], "importance": round(float(vals[i]), 6)} for i in order]
    except Exception:
        importance = []

    if not importance:
        try:
            scoring = "f1_macro" if resolved_task in ("classification", "ordinal_classification") else "r2"
            X_imp, y_imp = X_test, y_test
            if len(X_imp) > 1000:
                sampled = X_imp.sample(1000, random_state=random_state)
                X_imp, y_imp = sampled, y_test.loc[sampled.index]
            perm = permutation_importance(
                best_pipe, X_imp, y_imp, scoring=scoring, n_repeats=3,
                random_state=random_state, n_jobs=1,
            )
            pairs = sorted(
                zip([str(c) for c in X_imp.columns], perm.importances_mean),
                key=lambda t: t[1], reverse=True,
            )[:15]
            importance = [{"feature": n, "importance": round(float(v), 6)} for n, v in pairs]
        except Exception:
            importance = []

    charts_mod.apply_theme("light")
    charts: list[dict[str, Any]] = []
    out_dir = config.ARTIFACTS_DIR / "ml" / str(dataset_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]

    model_metadata: dict[str, Any] = {
        "target": str(target),
        "task": resolved_task,
        "best_model": str(best_name),
        "classes": [str(c) for c in classes],
        "feature_columns": [str(c) for c in X.columns],
        "datetime_columns": datetime_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "time_column": resolved_time_col,
        "forecast": forecast_meta if resolved_task == "time_series_forecast" else None,
    }
    model_artifact: str | None = None
    try:
        model_path = out_dir / f"{run_id}_model.joblib"
        joblib.dump(best_pipe, model_path)
        model_artifact = config.rel(model_path)
    except Exception as exc:
        notes.append(f"Model terpilih gagal disimpan untuk evaluasi data tambahan: {type(exc).__name__}.")

    if importance:
        fig, ax = plt.subplots(figsize=(8, max(2.8, 0.36 * len(importance) + 1.2)))
        items = list(reversed(importance))
        ax.barh([i["feature"][:45] for i in items], [i["importance"] for i in items], color=COLORS[0])
        ax.set_title(f"Feature Importance — {best_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Tingkat kepentingan")
        ax.grid(True, axis="x", alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        p = out_dir / f"{run_id}_feature_importance.png"
        fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        charts.append({
            "title": "Feature Importance",
            "caption": f"Kontribusi fitur teratas pada model terbaik ({best_name}).",
            "path": config.rel(p),
        })

    if resolved_task in ("classification", "ordinal_classification"):
        y_true_str = pd.Series(y_test).astype(str)
        pred_str = pd.Series(best_pred).astype(str)
        union = sorted(set(y_true_str.tolist()) | set(pred_str.tolist()))
        if resolved_task == "ordinal_classification":
            labels = [c for c in classes if c in union] or union
        else:
            labels = union
        if 2 <= len(labels) <= 12:
            cm = confusion_matrix(y_true_str, pred_str, labels=labels)
            fig, ax = plt.subplots(
                figsize=(max(4.5, 0.7 * len(labels) + 2.5), max(4.0, 0.6 * len(labels) + 2.2))
            )
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)), labels, fontsize=8)
            thresh = cm.max() / 2 if cm.max() else 0.5
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > thresh else "#111827")
            ax.set_title(f"Confusion Matrix — {best_name}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            fig.tight_layout()
            p = out_dir / f"{run_id}_confusion_matrix.png"
            fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            charts.append({
                "title": "Confusion Matrix",
                "caption": f"Confusion matrix data uji untuk model terbaik ({best_name}).",
                "path": config.rel(p),
            })
    else:
        y_true = np.asarray(y_test, dtype=float)
        y_hat = np.asarray(best_pred, dtype=float)
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ax.scatter(y_true, y_hat, s=18, alpha=0.55, color=COLORS[0], edgecolor="none")
        lo, hi = float(min(y_true.min(), y_hat.min())), float(max(y_true.max(), y_hat.max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#111827", linewidth=1.2, label="prediksi sempurna")
        ax.set_title(f"Aktual vs Prediksi — {best_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Aktual")
        ax.set_ylabel("Prediksi")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        p = out_dir / f"{run_id}_actual_vs_pred.png"
        fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        charts.append({
            "title": "Aktual vs Prediksi",
            "caption": f"Perbandingan nilai aktual dan prediksi pada data uji ({best_name}).",
            "path": config.rel(p),
        })

    charts.extend(diagnostics.generate_diagnostic_charts(
        task=resolved_task, y_true=model_y_true, y_pred=best_pred,
        model_diag=model_diag, out_dir=out_dir, run_id=run_id,
        time_values=test_time_values,
    ))

    best_cv = models[best_name]["cv"]
    uncertainty = {
        "confidence_level": float(confidence_level),
        "bootstrap": bootstrap,
        "cv_std": best_cv["std"],
        "prediction_interval": model_diag.get("prediction_interval"),
        "note": (
            "Interval kepercayaan metrik dihitung dengan bootstrap persentil pada data uji; "
            "std CV menunjukkan variasi antar-fold/repeat."
        ),
    }
    validation_payload = {
        "strategy": split["strategy"],
        "validation_strategy": split["validation_strategy"],
        "cv_folds_requested": split["cv_folds_requested"],
        "cv_folds_used": split["cv_folds_used"],
        "cv_repeats": split["cv_repeats"],
        "random_state": int(random_state),
        "test_size": float(test_size),
        "val_size": float(val_size),
        "n_dev": split["n_dev"],
        "n_test": split["n_test"],
        "avg_train_fold": split["n_train"],
        "avg_val_fold": split["n_val"],
        "primary_metric": primary_key,
        "higher_is_better": bool(higher_is_better),
        "time_ordered": bool(split["time_ordered"]),
        "purge_gap": int(effective_gap),
        "purged_rows": split["purged_rows"],
        "test_locked": True,
        "selection": (
            "Model dipilih berdasarkan metrik utama CV pada data non-test; "
            "test hanya dievaluasi sekali untuk model terpilih."
        ),
        "protocol": (
            "Test diisolasi sejak awal; pemilihan model memakai "
            + ("rolling-origin temporal." if split["time_ordered"] else "repeated K-Fold/stratified CV.")
        ),
    }
    cv_payload = {
        "strategy": split["strategy"],
        "folds": split["cv_folds_used"],
        "repeats": split["cv_repeats"],
        "primary_metric": primary_key,
        "higher_is_better": bool(higher_is_better),
        "metric_mean": best_cv["mean"],
        "metric_std": best_cv["std"],
        "note": f"Rata-rata {split['cv_folds_used']} fold × {split['cv_repeats']} repeat.",
    }
    best_cv_metrics = {
        "metric": primary_key,
        "mean": best_cv["primary_mean"],
        "std": best_cv["primary_std"],
        "metrics_mean": best_cv["mean"],
        "metrics_std": best_cv["std"],
    }

    try:
        n_features = int(len(pre.get_feature_names_out()))
    except Exception:
        n_features = int(X.shape[1])

    cleaning["rows_used"] = int(len(X))
    return _to_py({
        "schema_version": 2,
        "target": target,
        "task": resolved_task,
        "problem_type": resolved_task,
        "task_label": problem_types.task_label(resolved_task),
        "task_requested": task_key,
        "task_recommendation": recommendation,
        "n_rows": int(len(X)),
        "n_train": int(split["n_dev"]),
        "n_val": int(split["n_val"]),
        "n_test": int(split["n_test"]),
        "n_features": n_features,
        "classes": classes[:50],
        "models": models,
        "best_model": best_name,
        "best_metrics": test_metrics,
        "best_cv_metrics": best_cv_metrics,
        "cv": cv_payload,
        "validation": validation_payload,
        "split": {
            "n_dev": int(split["n_dev"]),
            "n_train_avg_fold": int(split["n_train"]),
            "n_val_avg_fold": int(split["n_val"]),
            "n_test": int(split["n_test"]),
            "n_dev_purged": int(split["purged_rows"]),
        },
        "uncertainty": uncertainty,
        "diagnostics": {"data": data_diag, "model": model_diag},
        "feature_importance": importance,
        "charts": charts,
        "notes": notes,
        "test_size": float(test_size),
        "random_state": int(random_state),
        "cleaning": cleaning,
        "algorithm_choice": choice,
        "forecasting": forecast_meta,
        "model_artifact": model_artifact,
        "model_metadata": model_metadata,
    })


def _prepare_extra_features(df: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    feature_columns = [str(c) for c in (metadata.get("feature_columns") or [])]
    if not feature_columns:
        raise ValueError("Metadata fitur model tidak lengkap; latih ulang model terlebih dahulu.")
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(
            "Data tambahan tidak memiliki kolom fitur yang dibutuhkan model: " + ", ".join(missing[:12])
        )
    X = df[feature_columns].copy()
    datetime_cols = set(metadata.get("datetime_columns") or [])
    categorical_cols = set(metadata.get("categorical_columns") or [])
    numeric_cols = set(metadata.get("numeric_columns") or [])
    for col in feature_columns:
        if col in datetime_cols:
            parsed = pd.to_datetime(X[col], errors="coerce", format="mixed")
            X[col] = (parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        elif col in categorical_cols:
            X[col] = X[col].astype(object).where(X[col].notna(), "Tidak diketahui").astype(str)
        elif col in numeric_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X.reset_index(drop=True)


def evaluate_additional_data(df_extra: pd.DataFrame, result: dict[str, Any]) -> dict[str, Any]:
    """Evaluasi model terbaik tersimpan pada data tambahan berlabel."""
    if df_extra is None or len(df_extra) == 0:
        raise ValueError("Data tambahan kosong.")
    metadata = result.get("model_metadata") or {}
    artifact = result.get("model_artifact")
    if not artifact:
        raise ValueError(
            "Model untuk hasil latih ini belum tersimpan. Latih ulang model Auto-ML sekali lagi, "
            "lalu jalankan evaluasi data tambahan."
        )
    model_path = config.abs_path(str(artifact))
    if not model_path.exists():
        raise ValueError("File model tersimpan tidak ditemukan. Latih ulang model Auto-ML.")
    try:
        pipe = joblib.load(model_path)
    except Exception as exc:
        raise ValueError(f"Gagal memuat model tersimpan: {type(exc).__name__}: {str(exc)[:160]}") from exc

    task = metrics_mod.normalize_task(str(metadata.get("task") or result.get("task") or "classification"))
    target = str(metadata.get("target") or result.get("target") or "")
    if not target:
        raise ValueError("Metadata target model tidak ditemukan; latih ulang model.")
    if target not in df_extra.columns:
        raise ValueError(
            f"Data tambahan wajib memiliki kolom target '{target}' agar akurasi dan metrik dapat dihitung."
        )

    n_uploaded = int(len(df_extra))
    notes: list[str] = []
    if task == "time_series_forecast":
        forecast_meta = metadata.get("forecast") or result.get("forecasting") or {}
        time_col = metadata.get("time_column") or forecast_meta.get("time_column")
        if not time_col:
            raise ValueError("Metadata kolom waktu model tidak ditemukan; latih ulang model.")
        horizon = int(forecast_meta.get("forecast_horizon") or 1)
        lags = forecast_meta.get("lags")
        X_extra, y_series, _times, extra_meta = forecasting.build_supervised(
            df_extra, target, str(time_col), horizon=horizon,
            lags=int(lags) if lags else None,
        )
        X_extra = _prepare_extra_features(pd.DataFrame(X_extra), metadata)
        y_eval: np.ndarray = y_series.to_numpy(dtype=float)
        notes.append(
            f"Peramalan dievaluasi pada {len(y_eval)} baris supervised dengan horizon {horizon} "
            f"dan {extra_meta.get('lags')} lag (baris awal dipakai sebagai histori)."
        )
    else:
        work = df_extra.copy()
        work = work.dropna(subset=[target])
        if task in ("classification", "ordinal_classification"):
            y_eval = work[target].astype(str).to_numpy()
        else:
            y_num = pd.to_numeric(work[target], errors="coerce")
            valid = y_num.notna().to_numpy()
            work = work.loc[valid].copy()
            y_eval = y_num.loc[valid].to_numpy(dtype=float)
        if len(work) == 0:
            raise ValueError("Tidak ada baris data tambahan dengan target valid untuk dievaluasi.")
        X_extra = _prepare_extra_features(work.reset_index(drop=True), metadata)

    y_eval = np.asarray(y_eval)
    pred, proba = _predict_with_proba(pipe, X_extra, task)
    pred_arr = np.asarray(pred)
    if task in ("classification", "ordinal_classification"):
        pred_arr = pred_arr.astype(str)
        y_eval = y_eval.astype(str)

    classes = [str(c) for c in (metadata.get("classes") or result.get("classes") or [])]
    metrics = metrics_mod.compute_metrics(
        task, y_eval, pred_arr, proba=proba, classes=classes or None,
        class_order=classes or None,
    )

    model_diag: dict[str, Any] | None = None
    if task in ("classification", "ordinal_classification"):
        observed = sorted(set(y_eval.tolist()) | set(pred_arr.tolist()))
        diag_classes = list(classes)
        for label in observed:
            if label not in diag_classes:
                diag_classes.append(label)
        unknown = [label for label in observed if label not in classes] if classes else []
        if unknown:
            notes.append("Kelas pada data tambahan belum pernah dilihat saat latih: " + ", ".join(unknown[:10]) + ".")
        model_diag = diagnostics.build_model_diagnostics(
            task=task, y_true=y_eval, y_pred=pred_arr, y_proba=proba,
            classes=diag_classes or None,
            class_order=diag_classes if task == "ordinal_classification" else None,
        )

    return _to_py({
        "target": target,
        "task": task,
        "task_label": problem_types.task_label(task),
        "model": str(metadata.get("best_model") or result.get("best_model") or ""),
        "n_rows_uploaded": n_uploaded,
        "n_rows_evaluated": int(len(y_eval)),
        "n_rows_dropped": int(max(0, n_uploaded - len(y_eval))),
        "metrics": metrics,
        "classes": classes,
        "per_class": model_diag.get("per_class") if model_diag else None,
        "confusion_matrix": model_diag.get("confusion_matrix") if model_diag else None,
        "adjacent_accuracy": model_diag.get("adjacent_accuracy") if model_diag else None,
        "probabilities": model_diag.get("probabilities") if model_diag else None,
        "warnings": model_diag.get("warnings", []) if model_diag else [],
        "notes": notes,
    })
