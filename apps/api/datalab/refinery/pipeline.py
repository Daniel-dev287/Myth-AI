"""Pipeline Olah Data: run_refinery dan konteks AI."""
from __future__ import annotations

import json
import re
import uuid
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import agent
from .. import automl
from .. import charts
from .. import config
from .. import data_utils
from .. import problem_types

from .transforms import _save_cleaned_csv, clean_and_enrich
from .features import _fallback_target, analyze_text_columns, compute_feature_importance, target_candidates

def _context_for_ai(result: dict[str, Any]) -> str:
    importance = result.get("importance") or {}
    info: dict[str, Any] = {
        "pembersihan": {
            "baris_awal": result["cleaning"].get("rows_original"),
            "baris_setelah_bersih": result["cleaning"].get("rows_after"),
            "kolom_setelah_bersih": result["cleaning"].get("cols_after"),
            "duplikat_dihapus": result["cleaning"].get("duplicates_removed"),
            "baris_kosong_penuh_dihapus": result["cleaning"].get("empty_rows_removed"),
            "kolom_kosong_penuh_dihapus": result["cleaning"].get("empty_columns_removed"),
            "sel_kosong_tersisa": result["cleaning"].get("missing_cells"),
            "fitur_turunan_dibuat": result["cleaning"].get("derived_features"),
            "kolom_dengan_nilai_kosong": result["cleaning"].get("missing_columns"),
        },
        "target": result.get("target"),
        "alasan_target": result.get("target_reason"),
        "tokenisasi": [
            {
                "kolom": t["column"],
                "jumlah_dokumen": t["n_docs"],
                "kosakata": t["vocab_size"],
                "total_token": t["total_tokens"],
                "token_teratas": t["top_tokens"][:12],
                "tfidf_teratas": t["tfidf_top"][:10],
            }
            for t in result.get("tokenization", [])
        ],
    }
    if importance.get("ok"):
        info["feature_importance"] = {
            "target": importance.get("target"),
            "tugas": importance.get("task"),
            "metrik_model": importance.get("metrics"),
            "metode": importance.get("method"),
            "fitur_teratas": (importance.get("features") or [])[:12],
            "catatan": importance.get("notes"),
        }
    else:
        info["feature_importance"] = {"gagal": importance.get("error")}
    return json.dumps(info, ensure_ascii=False, indent=2)


def run_refinery(
    *,
    dataset: dict[str, Any],
    df: pd.DataFrame,
    summary: str = "",
    target: str | None = None,
    model: str | None = None,
    use_ai: bool = True,
    dataset_id: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if df is None or df.empty:
        raise ValueError("Dataset kosong; tidak ada yang bisa diolah.")
    config.ensure_dirs()
    ds_id = str(dataset_id or dataset.get("id") or "ds")
    run_id = uuid.uuid4().hex[:8]
    notes: list[str] = []

    enriched, cleaning = clean_and_enrich(df)
    if cleaning["rows_after"] < 5:
        raise ValueError("Terlalu sedikit baris tersisa setelah pembersihan.")

    if target and str(target) in enriched.columns:
        target_info = {"target": str(target), "reason": "Dipilih manual oleh pengguna.", "source": "manual"}
    else:
        candidates = target_candidates(enriched, exclude=cleaning.get("derived_features", []))
        if not candidates:
            raise ValueError("Tidak ada kolom yang layak dijadikan target analisis.")
        target_info = None
        if use_ai:
            target_info = agent.suggest_target(candidates=candidates, summary=summary or "", model=model or config.AI_MODEL)
        if not target_info or target_info.get("target") not in {c["name"] for c in candidates}:
            target_info = _fallback_target(candidates)
        target_info["candidates"] = [c["name"] for c in candidates]
    chosen_target = str(target_info["target"])

    original_cols = [c for c in df.columns if c in enriched.columns]
    tokenization = analyze_text_columns(enriched[original_cols], ds_id, run_id)

    try:
        importance = compute_feature_importance(enriched, chosen_target, ds_id, run_id)
    except Exception as exc:
        importance = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "features": [], "target": chosen_target, "chart": ""}
        notes.append(f"Feature importance dilewati: {exc}")

    cleaned_csv = _save_cleaned_csv(enriched, ds_id, run_id)
    result: dict[str, Any] = {
        "run_id": run_id,
        "dataset_id": ds_id,
        "target": chosen_target,
        "target_reason": target_info.get("reason", ""),
        "target_source": target_info.get("source", "fallback"),
        "task": importance.get("task") if importance.get("ok") else "",
        "cleaning": cleaning,
        "cleaned_csv": cleaned_csv,
        "tokenization": tokenization,
        "importance": importance,
        "insight": {"content": "", "steps": [], "figures": [], "model": model or config.AI_MODEL, "error": None},
        "notes": notes,
    }

    if use_ai:
        context = _context_for_ai(result)
        result["context_preview"] = context
        try:
            ai_res = agent.generate_refinery_insights(
                dataset=dataset, summary=summary or "", target=chosen_target, context=context,
                model=model, df=df, on_event=on_event,
            )
            result["insight"] = {
                "content": ai_res.get("content", ""),
                "steps": ai_res.get("steps", []),
                "figures": ai_res.get("figures", []),
                "model": ai_res.get("model") or model or config.AI_MODEL,
                "error": None,
            }
            if not ai_res.get("content"):
                result["insight"]["error"] = "AI tidak mengembalikan teks insight."
        except Exception as exc:
            message = str(exc) if isinstance(exc, agent.AgentError) else f"{type(exc).__name__}: {exc}"
            result["insight"]["error"] = message
            notes.append(f"Insight AI gagal dibuat: {message}")
    else:
        result["insight"]["error"] = "Insight AI dinonaktifkan."

    return automl._to_py(result)
