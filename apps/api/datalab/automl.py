from __future__ import annotations

import math
import uuid
import warnings
from typing import Any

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
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, root_mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from . import agent
from . import charts as charts_mod
from . import config
from .data_utils import is_id_like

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
    if pd.api.types.is_numeric_dtype(y):
        nunique = int(y.nunique())
        if nunique > 15:
            return "regression"
        if pd.api.types.is_float_dtype(y) and nunique > 10:
            return "regression"
    return "classification"


def _algorithm_registry(task: str) -> dict[str, Any]:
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
    names = ["Logistic Regression", "Random Forest"] if task == "classification" else ["Ridge", "Random Forest"]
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
    ]
    for col in list(df.columns)[:30]:
        s = df[col]
        lines.append(f"- {col}: {s.dtype}, unik={int(s.nunique(dropna=True))}, kosong={int(s.isna().sum())}")
    y = df[target]
    if task == "classification":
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
) -> dict[str, Any]:
    if target not in df.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")
    if task not in ("auto", "classification", "regression"):
        raise ValueError("Jenis tugas tidak dikenal.")

    notes: list[str] = []
    if clean:
        data, cleaning, clean_notes = clean_data(df, target)
        notes.extend(clean_notes)
    else:
        data = df.dropna(subset=[target]).reset_index(drop=True)
        cleaning = {
            "rows_original": int(len(df)), "duplicates_removed": 0, "rows_target_missing_removed": int(len(df) - len(data)),
            "rows_missing_removed": 0, "rows_invalid_target_removed": 0, "rows_remaining": int(len(data)),
            "missing_strategy": "tanpa pembersihan otomatis (imputasi di pipeline)", "fallback_impute": True,
        }
        if len(data) < 20:
            raise ValueError("Butuh minimal 20 baris dengan target terisi untuk menjalankan Auto-ML.")

    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=random_state).reset_index(drop=True)
        cleaning["rows_sampled"] = int(MAX_ROWS)
        notes.append(f"Dataset besar: Auto-ML memakai sampel acak {MAX_ROWS:,} baris.")

    resolved_task = detect_task(data[target]) if task == "auto" else task

    y_raw = data[target]
    X = data.drop(columns=[target]).copy()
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

    for col in X.columns:
        if not (pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col])):
            X[col] = X[col].astype(object).where(X[col].notna(), "Tidak diketahui").astype(str)

    if resolved_task == "classification":
        y = y_raw.astype(str)
        counts = y.value_counts()
        small = counts[counts < 2].index.tolist()
        if small:
            mask = ~y.isin(small)
            X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
            notes.append(f"Kelas dengan <2 baris diabaikan: {', '.join(map(str, small[:8]))}.")
        if y.nunique() < 2:
            raise ValueError("Target klasifikasi hanya punya satu kelas yang valid.")
        if y.nunique() > 50:
            raise ValueError(f"Target punya {y.nunique()} kelas; terlalu banyak untuk Auto-ML baseline. Pilih target lain.")
        try:
            stratify = y if y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=stratify)
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state)
        classes = sorted(y.unique().tolist())
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        invalid = int((~mask).sum())
        if invalid:
            cleaning["rows_invalid_target_removed"] = invalid
            notes.append(f"{invalid} baris dengan target non-numerik diabaikan.")
            X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
        if len(y) < 20:
            raise ValueError("Baris valid terlalu sedikit untuk regresi.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state)
        classes = []

    registry = _algorithm_registry(resolved_task)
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
            summary=summary or _quick_summary(data), model=model or config.MODEL_NAME, data_context=ctx,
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

    preprocessor = _build_preprocessor(X_train)
    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    for name in choice["algorithms"]:
        estimator = registry[name]()
        try:
            fit_X, fit_y = X_train, y_train
            if name == "Support Vector Machine (RBF)" and len(X_train) > SVM_MAX_TRAIN:
                sampled = X_train.sample(SVM_MAX_TRAIN, random_state=random_state)
                fit_X, fit_y = sampled, y_train.loc[sampled.index]
                notes.append(f"SVM dilatih pada subsampel {SVM_MAX_TRAIN:,} baris agar tetap cepat.")
            pipe = Pipeline([("pre", clone(preprocessor)), ("model", estimator)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                warnings.simplefilter("ignore", category=UserWarning)
                pipe.fit(fit_X, fit_y)
            pred = pipe.predict(X_test)
            if resolved_task == "classification":
                metrics: dict[str, Any] = {
                    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                    "f1_macro": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
                    "f1_weighted": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
                    "precision_macro": round(float(precision_score(y_test, pred, average="macro", zero_division=0)), 4),
                    "recall_macro": round(float(recall_score(y_test, pred, average="macro", zero_division=0)), 4),
                }
                if len(classes) == 2:
                    try:
                        fitted_model = pipe.named_steps["model"]
                        score = None
                        if hasattr(fitted_model, "predict_proba"):
                            score = pipe.predict_proba(X_test)[:, 1]
                        elif hasattr(fitted_model, "decision_function"):
                            score = pipe.decision_function(X_test)
                        if score is not None:
                            metrics["roc_auc"] = round(
                                float(roc_auc_score((y_test == classes[1]).astype(int), score)), 4
                            )
                    except Exception:
                        pass
            else:
                pred_num = np.asarray(pred, dtype=float)
                y_true = np.asarray(y_test, dtype=float)
                mask_nz = y_true != 0
                metrics = {
                    "r2": round(float(r2_score(y_true, pred_num)), 4),
                    "rmse": round(float(root_mean_squared_error(y_true, pred_num)), 4),
                    "mae": round(float(mean_absolute_error(y_true, pred_num)), 4),
                }
                if mask_nz.sum() > 0:
                    metrics["mape_pct"] = round(float(np.mean(np.abs((y_true[mask_nz] - pred_num[mask_nz]) / y_true[mask_nz])) * 100), 2)
            results[name] = metrics
            fitted[name] = pipe
        except Exception as exc:
            notes.append(f"Model {name} gagal dijalankan: {type(exc).__name__}: {str(exc)[:160]}")

    if not results:
        raise ValueError("Semua model gagal dijalankan. " + " | ".join(notes[-3:]))

    primary = "f1_macro" if resolved_task == "classification" else "r2"
    best_name = max(results, key=lambda n: results[n].get(primary, -1e9))
    best_pipe = fitted[best_name]
    best_pred = best_pipe.predict(X_test)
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
            scoring = "f1_macro" if resolved_task == "classification" else "r2"
            X_imp, y_imp = X_test, y_test
            if len(X_imp) > 1000:
                sampled = X_imp.sample(1000, random_state=random_state)
                X_imp, y_imp = sampled, y_test.loc[sampled.index]
            perm = permutation_importance(
                best_pipe, X_imp, y_imp, scoring=scoring, n_repeats=3,
                random_state=random_state, n_jobs=1,
            )
            pairs = sorted(zip([str(c) for c in X_imp.columns], perm.importances_mean), key=lambda t: t[1], reverse=True)[:15]
            importance = [{"feature": n, "importance": round(float(v), 6)} for n, v in pairs]
        except Exception:
            importance = []

    charts_mod.apply_theme("light")
    charts: list[dict[str, Any]] = []
    out_dir = config.ARTIFACTS_DIR / "ml" / str(dataset_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]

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
        charts.append({"title": "Feature Importance", "caption": f"Kontribusi fitur teratas pada model terbaik ({best_name}).", "path": config.rel(p)})

    if resolved_task == "classification":
        labels = sorted(set(y_test.tolist()) | set(pd.Series(best_pred).astype(str).tolist()))
        if 2 <= len(labels) <= 12:
            cm = confusion_matrix(y_test, pd.Series(best_pred).astype(str), labels=labels)
            fig, ax = plt.subplots(figsize=(max(4.5, 0.7 * len(labels) + 2.5), max(4.0, 0.6 * len(labels) + 2.2)))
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
            charts.append({"title": "Confusion Matrix", "caption": f"Confusion matrix data uji untuk model terbaik ({best_name}).", "path": config.rel(p)})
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
        charts.append({"title": "Aktual vs Prediksi", "caption": f"Perbandingan nilai aktual dan prediksi pada data uji ({best_name}).", "path": config.rel(p)})

    cleaning["rows_used"] = int(len(X))
    return _to_py({
        "target": target,
        "task": resolved_task,
        "task_requested": task,
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(len(pre.get_feature_names_out())),
        "classes": classes[:50],
        "models": results,
        "best_model": best_name,
        "best_metrics": results[best_name],
        "feature_importance": importance,
        "charts": charts,
        "notes": notes,
        "test_size": float(test_size),
        "cleaning": cleaning,
        "algorithm_choice": choice,
    })
