"""Paket Auto-ML (dipecah dari datalab/automl.py).

Facade ini menjaga impor lama ``from datalab import automl`` tetap stabil.
"""
from __future__ import annotations

from .. import agent
from .core import run_automl
from .data import (
    MAX_ROWS,
    _context_for_ai,
    _ordered_classes,
    _prepare_extra_features,
    _quick_summary,
    _to_py,
    clean_data,
    detect_task,
)
from .evaluation import evaluate_additional_data
from .models import (
    COLORS,
    SVM_MAX_TRAIN,
    _algorithm_registry,
    _default_algorithms,
    _fit_pipeline,
    _predict_with_proba,
    _validate_algorithms,
    available_algorithms,
)
from .validation import _aggregate_folds

__all__ = [
    "agent", "run_automl", "evaluate_additional_data", "available_algorithms",
    "detect_task", "clean_data", "MAX_ROWS", "COLORS", "SVM_MAX_TRAIN",
]
