"""Klasifikasi ordinal via dekomposisi kumulatif biner (tanpa dependensi baru)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier


class OrdinalCumulativeClassifier(ClassifierMixin, BaseEstimator):
    """Model ordinal P(y > k) untuk setiap threshold k.

    Prediksi kelas dipilih dari probabilitas kelas yang diturunkan dari
    probabilitas kumulatif yang dipaksa monoton.
    """

    def __init__(self, estimator: Any = None, class_order: list[str] | None = None):
        self.estimator = estimator
        self.class_order = class_order

    def fit(self, X: Any, y: Any) -> "OrdinalCumulativeClassifier":
        classes = [str(c) for c in (self.class_order or sorted({str(v) for v in y}))]
        if len(classes) < 2:
            raise ValueError("Klasifikasi ordinal membutuhkan minimal 2 kelas terurut.")
        index = {c: i for i, c in enumerate(classes)}
        y_str = np.asarray([str(v) for v in y])
        missing = [v for v in set(y_str.tolist()) if v not in index]
        if missing:
            raise ValueError(f"Kelas target tidak ada di urutan kelas: {missing[:5]}")
        y_idx = np.asarray([index[v] for v in y_str], dtype=int)
        self.classes_ = np.asarray(classes, dtype=object)
        self.estimators_: list[Any] = []
        for k in range(len(classes) - 1):
            binary = (y_idx > k).astype(int)
            est = clone(self.estimator)
            if len(np.unique(binary)) < 2:
                est = DummyClassifier(strategy="constant", constant=int(binary[0]))
            est.fit(X, binary)
            self.estimators_.append(est)
        self.n_features_in_ = getattr(X, "shape", (0, 0))[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if not getattr(self, "estimators_", None):
            raise RuntimeError("Model ordinal belum dilatih.")
        n = len(X)
        k_count = len(self.classes_)
        cumulative = np.zeros((n, k_count - 1), dtype=float)
        for k, est in enumerate(self.estimators_):
            if hasattr(est, "predict_proba"):
                proba = np.asarray(est.predict_proba(X), dtype=float)
                classes = list(getattr(est, "classes_", [0, 1]))
                pos_col = classes.index(1) if 1 in classes else proba.shape[1] - 1
                cumulative[:, k] = proba[:, pos_col]
            else:
                pred = np.asarray(est.predict(X), dtype=float)
                cumulative[:, k] = np.clip(pred, 0.0, 1.0)
        # P(y > k) harus menurun seiring k.
        cumulative = np.minimum.accumulate(cumulative, axis=1)
        probs = np.zeros((n, k_count), dtype=float)
        probs[:, 0] = 1.0 - cumulative[:, 0]
        for j in range(1, k_count - 1):
            probs[:, j] = cumulative[:, j - 1] - cumulative[:, j]
        probs[:, -1] = cumulative[:, -1]
        probs = np.clip(probs, 0.0, 1.0)
        row_sum = probs.sum(axis=1, keepdims=True)
        row_sum[row_sum <= 0] = 1.0
        return probs / row_sum

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]
