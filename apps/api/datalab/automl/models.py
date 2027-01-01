"""Registry algoritma, default/validasi pilihan, fitting pipeline, prediksi proba."""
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

from .. import agent
from .. import charts as charts_mod
from .. import config
from .. import diagnostics
from .. import forecasting
from .. import metrics as metrics_mod
from .. import problem_types
from .. import validation
from ..data_utils import detect_column_types, is_id_like
from ..ordinal import OrdinalCumulativeClassifier

COLORS = ["#2563eb", "#f97316", "#10b981", "#ef4444", "#8b5cf6"]


SVM_MAX_TRAIN = 5000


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
