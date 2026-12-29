"""Pemisahan data dan strategi validasi untuk Auto-ML.

Prinsip utama: test set diisolasi sejak awal dan tidak pernah dipakai untuk
memilih model. Pemilihan model memakai fold validasi (repeated K-Fold) atau
validation holdout; test hanya dievaluasi sekali untuk model terpilih.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold, train_test_split


def _stratify_arg(y: np.ndarray, task: str) -> np.ndarray | None:
    if task not in ("classification", "ordinal_classification"):
        return None
    values, counts = np.unique(y, return_counts=True)
    if len(values) < 2 or counts.min() < 2:
        return None
    return y


def _safe_split_indices(y: np.ndarray, task: str, test_size: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    if n < 4:
        raise ValueError("Butuh minimal 4 baris untuk membagi data latih dan uji.")
    idx = np.arange(n)
    n_test = max(1, int(round(n * test_size)))
    if n - n_test < 2:
        n_test = max(1, n - 2)
    strat = _stratify_arg(y, task)
    try:
        dev_idx, test_idx = train_test_split(
            idx, test_size=n_test, random_state=random_state, stratify=strat,
        )
    except ValueError:
        dev_idx, test_idx = train_test_split(idx, test_size=n_test, random_state=random_state)
    return np.sort(dev_idx), np.sort(test_idx)


def _temporal_cv_folds(
    dev_idx: np.ndarray,
    y_dev: np.ndarray,
    *,
    n_splits: int,
    purge_gap: int = 0,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    n_dev = len(dev_idx)
    if n_dev < 4:
        raise ValueError("Data non-test terlalu sedikit untuk validasi temporal.")
    # Minimal 2 observasi per fold validasi dan minimal 2 observasi latih awal.
    max_splits = min(n_splits, max(1, (n_dev - 2) // 2))
    if max_splits < 2:
        raise ValueError(
            f"Data non-test ({n_dev} baris) terlalu sedikit untuk {n_splits} fold validasi temporal."
        )
    fold_size = n_dev // (max_splits + 1)
    if fold_size < 1:
        raise ValueError("Data terlalu sedikit untuk validasi temporal.")
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    # Expanding window: setiap fold menambah data latih dan memvalidasi blok waktu berikutnya.
    for i in range(max_splits):
        val_start = n_dev - (max_splits - i) * fold_size
        val_end = n_dev - (max_splits - i - 1) * fold_size if i < max_splits - 1 else n_dev
        if val_start < 2:
            continue
        val_rel = np.arange(val_start, val_end)
        train_rel = np.arange(0, val_start)
        if purge_gap > 0:
            train_rel = train_rel[train_rel < val_start - purge_gap]
        if len(train_rel) < 2 or len(val_rel) < 1:
            continue
        folds.append((dev_idx[train_rel], dev_idx[val_rel]))
    if len(folds) < 2:
        raise ValueError(
            "Tidak cukup observasi untuk membentuk minimal 2 fold validasi temporal setelah memperhitungkan horizon."
        )
    return folds, len(folds)


def _cv_folds(
    dev_idx: np.ndarray,
    y_dev: np.ndarray,
    task: str,
    *,
    cv_folds: int,
    cv_repeats: int,
    random_state: int,
    temporal: bool,
    purge_gap: int,
) -> tuple[list[dict[str, Any]], int, int]:
    if temporal:
        raw_folds, used = _temporal_cv_folds(dev_idx, y_dev, n_splits=cv_folds, purge_gap=purge_gap)
        folds = [
            {"repeat": 0, "fold": i, "train_idx": tr, "val_idx": va}
            for i, (tr, va) in enumerate(raw_folds)
        ]
        return folds, used, 1

    n_dev = len(dev_idx)
    if n_dev < 4:
        raise ValueError("Data non-test terlalu sedikit untuk cross-validation.")
    used_folds = min(int(cv_folds), n_dev)
    if task in ("classification", "ordinal_classification"):
        values, counts = np.unique(y_dev, return_counts=True)
        if len(values) >= 2 and counts.min() >= 2:
            used_folds = min(used_folds, int(counts.min()))
        else:
            used_folds = min(used_folds, n_dev)
    if used_folds < 2:
        raise ValueError("Jumlah fold cross-validation minimal 2 dan harus didukung jumlah data/kelas.")

    folds: list[dict[str, Any]] = []
    if task in ("classification", "ordinal_classification") and len(np.unique(y_dev)) >= 2 and int(np.min(np.unique(y_dev, return_counts=True)[1])) >= 2:
        splitter = RepeatedStratifiedKFold(n_splits=used_folds, n_repeats=max(1, cv_repeats), random_state=random_state)
        for k, (tr_rel, va_rel) in enumerate(splitter.split(np.zeros(n_dev), y_dev)):
            folds.append({
                "repeat": k // used_folds,
                "fold": k % used_folds,
                "train_idx": dev_idx[tr_rel],
                "val_idx": dev_idx[va_rel],
            })
    else:
        splitter = RepeatedKFold(n_splits=used_folds, n_repeats=max(1, cv_repeats), random_state=random_state)
        for k, (tr_rel, va_rel) in enumerate(splitter.split(np.zeros(n_dev))):
            folds.append({
                "repeat": k // used_folds,
                "fold": k % used_folds,
                "train_idx": dev_idx[tr_rel],
                "val_idx": dev_idx[va_rel],
            })
    return folds, used_folds, max(1, cv_repeats)


def make_splits(
    y: Any,
    task: str,
    *,
    validation_strategy: str = "cv",
    test_size: float = 0.2,
    cv_folds: int = 5,
    cv_repeats: int = 1,
    random_state: int = 42,
    time_order: Any | None = None,
    purge_gap: int = 0,
    val_size: float = 0.2,
) -> dict[str, Any]:
    y_arr = np.asarray(y)
    n = len(y_arr)
    if n < 20:
        raise ValueError("Butuh minimal 20 baris valid untuk Auto-ML.")

    strategy = str(validation_strategy or "cv").strip().lower()
    if strategy not in ("cv", "holdout", "temporal", "temporal_holdout"):
        raise ValueError("validation_strategy harus 'cv', 'holdout', 'temporal', atau 'temporal_holdout'.")
    temporal = strategy in ("temporal", "temporal_holdout")
    if temporal:
        if time_order is None:
            raise ValueError("Kolom waktu wajib untuk validasi temporal.")
        order_arr = np.asarray(time_order)
        if len(order_arr) != n:
            raise ValueError("Panjang kolom waktu tidak sesuai dengan jumlah data.")
        order = np.argsort(order_arr, kind="stable")
        sorted_y = y_arr[order]
        n_test = max(1, int(round(n * test_size)))
        if n - n_test - purge_gap < 4:
            raise ValueError("Data terlalu sedikit setelah memisahkan test temporal.")
        dev_pos = np.arange(0, n - n_test - purge_gap)
        test_pos = np.arange(n - n_test, n)
        dev_idx = order[dev_pos]
        test_idx = order[test_pos]
        purged = int(purge_gap)
    else:
        dev_idx, test_idx = _safe_split_indices(y_arr, task, test_size, random_state)
        purged = 0

    y_dev = y_arr[dev_idx]
    folds: list[dict[str, Any]]
    used_folds: int
    used_repeats: int

    if strategy in ("holdout", "temporal_holdout"):
        n_dev = len(dev_idx)
        if n_dev < 4:
            raise ValueError("Data non-test terlalu sedikit untuk holdout validation.")
        if temporal:
            val_n = max(1, int(round(n_dev * val_size)))
            val_n = min(val_n, n_dev - 2)
            val_rel = np.arange(n_dev - val_n, n_dev)
            train_rel = np.arange(0, n_dev - val_n)
            if purge_gap > 0:
                train_rel = train_rel[train_rel < val_rel[0] - purge_gap]
            if len(train_rel) < 2 or len(val_rel) < 1:
                raise ValueError("Tidak cukup data untuk holdout temporal setelah purge gap.")
            train_idx = dev_idx[train_rel]
            val_idx = dev_idx[val_rel]
        else:
            strat = _stratify_arg(y_dev, task)
            val_n = max(1, int(round(n_dev * val_size)))
            if n_dev - val_n < 2:
                val_n = max(1, n_dev - 2)
            try:
                tr_rel, va_rel = train_test_split(
                    np.arange(n_dev), test_size=val_n, random_state=random_state, stratify=strat,
                )
            except ValueError:
                tr_rel, va_rel = train_test_split(
                    np.arange(n_dev), test_size=val_n, random_state=random_state,
                )
            train_idx = dev_idx[np.sort(tr_rel)]
            val_idx = dev_idx[np.sort(va_rel)]
        folds = [{"repeat": 0, "fold": 0, "train_idx": train_idx, "val_idx": val_idx}]
        used_folds = 1
        used_repeats = 1
        strategy_label = "temporal_holdout" if temporal else "holdout_train_val_test"
        refit_idx = dev_idx
    else:
        folds, used_folds, used_repeats = _cv_folds(
            dev_idx, y_dev, task,
            cv_folds=cv_folds, cv_repeats=cv_repeats, random_state=random_state,
            temporal=temporal, purge_gap=purge_gap,
        )
        refit_idx = dev_idx
        if temporal:
            strategy_label = "temporal_rolling_origin"
        elif task in ("classification", "ordinal_classification"):
            strategy_label = "repeated_stratified_kfold" if used_repeats > 1 else "stratified_kfold"
        else:
            strategy_label = "repeated_kfold" if used_repeats > 1 else "kfold"

    train_sizes = [len(f["train_idx"]) for f in folds]
    val_sizes = [len(f["val_idx"]) for f in folds]
    if strategy == "temporal_holdout":
        strategy_label = "temporal_holdout"
    return {
        "strategy": strategy_label,
        "validation_strategy": strategy,
        "folds": folds,
        "dev_idx": refit_idx,
        "refit_idx": refit_idx,
        "test_idx": test_idx,
        "n_dev": int(len(dev_idx)),
        "n_train": int(round(float(np.mean(train_sizes)))) if train_sizes else 0,
        "n_val": int(round(float(np.mean(val_sizes)))) if val_sizes else 0,
        "n_test": int(len(test_idx)),
        "cv_folds_requested": int(cv_folds),
        "cv_folds_used": int(used_folds),
        "cv_repeats": int(used_repeats),
        "random_state": int(random_state),
        "test_size": float(test_size),
        "time_ordered": bool(temporal),
        "purged_rows": int(purged),
    }
