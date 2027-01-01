"""Validasi ilmiah Auto-ML: agregasi fold CV dan pemilihan model berdasarkan CV."""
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
