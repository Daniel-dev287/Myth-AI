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

from . import agent
from . import automl
from . import charts
from . import config
from . import data_utils
from . import problem_types

MAX_IMPORTANCE_ROWS = 5000
_TO_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ]{3,}")
_TFIDF_TOKEN_PATTERN = r"(?u)\b[a-zA-ZÀ-ÿ]{3,}\b"

STOPWORDS: set[str] = set("""
ada adalah adanya adapun agak agar akan akhir akhirnya aku akupun alangkah amat amatlah anda andi
apa apabila apakah atas ataupun atau bagai bagi bahkan bahwa bahwasanya baik bakal banyak baru
beberapa begitu belum benar berapa bila bilamana bisa boleh bukan bukanlah buat cuma dahulu dalam
dan dapat dari daripada demikian dengan depan di dia diapun dong dua dulu engkau engkaulah entah
gini hal hampir hanya hanyalah harus hendak hingga ini itu ialah jangan jauh juga kah kalau kala
kalau kami kamu kan kapan karena kata ke kecil kemudian kenapa kepada kepadanya kerja kesini kesitu
ketika kini kira kita lagi lah lain lalu lama lebih lekas lewat mana manakah masih maka makanya
makin malah mampu mau maximal melainkan melalui memang mengapa menjadi menurut mereka merupakan
meski meskipun mulai namun nanti nya oleh pada padahal pait paling panjang pantas para pasti
patut per perlu pernah pula pun sampai sana sangat saya se sebagai sebuah secara sedang sehingga
sejak sekali selalu selama selanjutnya seluruh semakin sementara semua sendiri seperti sering serta
sesuatu setiap sini situ sudah supaya tanpa tapi telah tentang tentu terhadap termasuk tersebut
tetapi tidak tinggal toh untuk walaupun walau waktu atau ya yaitu yakni yang
the a an and or but of to in on for with is are was were be been this that these those it its as
at by from i you he she we they my our your their not no so if then than too very can will just
do does did have has had
""".split())

LIGHT_RC = charts.theme_rc("light")


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()
    return s[:36] or "kolom"


def _out_dir(dataset_id: str) -> Path:
    d = config.ARTIFACTS_DIR / "refinery" / str(dataset_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def clean_and_enrich(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if df is None or len(df) == 0:
        raise ValueError("Dataset kosong.")
    work = df.copy()
    orig_types = data_utils.detect_column_types(work)
    info: dict[str, Any] = {
        "rows_original": int(len(df)),
        "cols_original": int(df.shape[1]),
        "duplicates_removed": 0,
        "empty_rows_removed": 0,
        "empty_columns_removed": [],
        "missing_cells": 0,
        "missing_columns": {},
        "derived_features": [],
        "column_types": {k: [str(c) for c in v] for k, v in orig_types.items()},
    }

    for col in work.columns:
        if pd.api.types.is_object_dtype(work[col]) or pd.api.types.is_string_dtype(work[col]):
            work[col] = work[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            work[col] = work[col].replace("", np.nan)

    before = len(work)
    work = work.drop_duplicates()
    info["duplicates_removed"] = int(before - len(work))

    empty_cols = [str(c) for c in work.columns if work[c].isna().all()]
    if empty_cols:
        work = work.drop(columns=empty_cols)
        info["empty_columns_removed"] = empty_cols

    before = len(work)
    work = work.dropna(how="all")
    info["empty_rows_removed"] = int(before - len(work))
    work = work.reset_index(drop=True)

    info["missing_cells"] = int(work.isna().sum().sum())
    info["missing_columns"] = {
        str(c): {"count": int(work[c].isna().sum()), "pct": round(float(work[c].isna().mean()) * 100, 1)}
        for c in work.columns if work[c].isna().any()
    }

    for dt_col in orig_types.get("datetime", [])[:3]:
        if dt_col not in work.columns:
            continue
        parsed = pd.to_datetime(work[dt_col], errors="coerce", format="mixed")
        if parsed.notna().sum() < max(3, int(0.5 * len(work))):
            continue
        for suffix, series in (
            ("tahun", parsed.dt.year),
            ("bulan", parsed.dt.month),
            ("hari", parsed.dt.day),
            ("hari_minggu", parsed.dt.day_of_week),
        ):
            name = f"{dt_col}_{suffix}"
            if name not in work.columns:
                work[name] = series
                info["derived_features"].append(name)

    for text_col in detect_text_columns(work)[:3]:
        if text_col not in work.columns:
            continue
        s = work[text_col].fillna("").astype(str)
        for name, series in (
            (f"panjang_{text_col}", s.str.len()),
            (f"jumlah_kata_{text_col}", s.str.split().str.len()),
        ):
            if name not in work.columns:
                work[name] = series
                info["derived_features"].append(name)

    info["rows_after"] = int(len(work))
    info["cols_after"] = int(work.shape[1])
    info["missing_cells_after"] = int(work.isna().sum().sum())
    return work, info


def _save_cleaned_csv(enriched: pd.DataFrame, dataset_id: str, run_id: str) -> str:
    path = _out_dir(dataset_id) / f"{run_id}_data_bersih.csv"
    enriched.to_csv(path, index=False)
    return config.rel(path)


def detect_text_columns(df: pd.DataFrame) -> list[str]:
    if df is None or df.empty:
        return []
    cols: list[str] = []
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        if data_utils.is_id_like(str(c), s):
            continue
        non_null = s.dropna().astype(str)
        non_null = non_null[non_null.str.strip() != ""]
        if len(non_null) < 3:
            continue
        avg_words = float(non_null.str.split().str.len().mean())
        avg_len = float(non_null.str.len().mean())
        if avg_words >= 3.0 and avg_len >= 15.0:
            cols.append(str(c))
    if not cols:
        try:
            types = data_utils.detect_column_types(df)
            for c in types.get("text", []):
                s = df[c]
                non_null = s.dropna().astype(str)
                if len(non_null) < 3 or data_utils.is_id_like(str(c), s):
                    continue
                if float(non_null.str.split().str.len().mean()) >= 2.0:
                    cols.append(str(c))
        except Exception:
            pass
    return cols[:3]


def tokenize_document(text: str) -> list[str]:
    tokens = _TO_TOKEN_RE.findall(str(text).lower())
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


def _token_chart(top: list[dict[str, Any]], column: str, out_dir: Path, run_id: str) -> str:
    if not top:
        return ""
    items = list(reversed(top))
    with plt.rc_context(LIGHT_RC):
        fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.36 * len(items) + 1.2)))
        ax.barh([t["token"][:28] for t in items], [t["count"] for t in items], color="#2563eb")
        ax.set_title(f"Kata Kunci Teratas: {str(column)[:40]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frekuensi kemunculan")
        ax.grid(True, axis="x", alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        path = out_dir / f"{run_id}_token_{_slug(column)}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return config.rel(path)


def analyze_text_columns(df: pd.DataFrame, dataset_id: str, run_id: str,
                         columns: list[str] | None = None) -> list[dict[str, Any]]:
    cols = columns if columns is not None else detect_text_columns(df)
    out_dir = _out_dir(dataset_id)
    results: list[dict[str, Any]] = []
    for col in cols[:2]:
        if col not in df.columns:
            continue
        s = df[col].dropna().astype(str)
        s = s[s.str.strip() != ""]
        if len(s) < 3:
            continue
        docs = [tokenize_document(x) for x in s]
        counter: Counter[str] = Counter()
        doc_freq: Counter[str] = Counter()
        for toks in docs:
            counter.update(toks)
            doc_freq.update(set(toks))
        if not counter:
            continue
        n_docs = len(docs)
        top = [
            {"token": w, "count": int(counter[w]), "doc_pct": round(doc_freq[w] / n_docs * 100, 1)}
            for w in sorted(counter, key=lambda w: (-counter[w], w))[:20]
        ]
        tfidf_top: list[dict[str, Any]] = []
        try:
            vec = TfidfVectorizer(
                lowercase=True, stop_words=list(STOPWORDS), ngram_range=(1, 2),
                max_features=600, min_df=2 if n_docs >= 10 else 1, sublinear_tf=True,
                token_pattern=_TFIDF_TOKEN_PATTERN,
            )
            mat = vec.fit_transform(s.tolist())
            terms = np.asarray(vec.get_feature_names_out())
            mean_weight = np.asarray(mat.mean(axis=0)).ravel()
            order = np.argsort(mean_weight)[::-1][:15]
            tfidf_top = [{"term": str(terms[i]), "weight": round(float(mean_weight[i]), 4)} for i in order]
        except Exception:
            tfidf_top = []
        results.append({
            "column": str(col),
            "n_docs": int(n_docs),
            "vocab_size": int(len(counter)),
            "total_tokens": int(sum(counter.values())),
            "top_tokens": top,
            "tfidf_top": tfidf_top,
            "chart": _token_chart(top[:15], col, out_dir, run_id),
        })
    return results


def target_candidates(df: pd.DataFrame, exclude: list[str] | None = None) -> list[dict[str, Any]]:
    types = data_utils.detect_column_types(df)
    blocked = (
        set(map(str, exclude or [])) | set(types.get("text", [])) | set(types.get("datetime", []))
        | set(detect_text_columns(df))
    )
    candidates: list[dict[str, Any]] = []
    for col in df.columns:
        if str(col) in blocked:
            continue
        s = df[col]
        if s.isna().all() or data_utils.is_id_like(str(col), s):
            continue
        nunique = int(s.nunique(dropna=True))
        if nunique < 2:
            continue
        null_pct = round(float(s.isna().mean()) * 100, 1)
        if null_pct > 60:
            continue
        if col in types.get("numeric", []):
            kind = "numeric"
        elif col in types.get("boolean", []):
            kind = "boolean"
        else:
            if nunique > 15:
                continue
            kind = "categorical"
        candidates.append({
            "name": str(col), "kind": kind, "unique": nunique, "null_pct": null_pct,
            "dtype": str(s.dtype),
        })
    return candidates[:12]


def _fallback_target(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    pool = [c for c in candidates if c["kind"] in ("numeric", "boolean")] or candidates
    pick = pool[-1]
    return {
        "target": pick["name"],
        "reason": (
            f"Dipilih otomatis oleh sistem (heuristik) karena '{pick['name']}' adalah kolom "
            f"{pick['kind']} terakhir yang layak dianalisis."
        ),
        "source": "fallback",
    }


class _TextTfidf(BaseEstimator, TransformerMixin):

    def __init__(self, ngram_range: tuple[int, int] = (1, 2), max_features: int = 250,
                 min_df: int = 1, sublinear_tf: bool = True):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf

    @staticmethod
    def _texts(X: Any) -> list[str]:
        if isinstance(X, pd.DataFrame):
            values = X.fillna("").astype(str).agg(" ".join, axis=1).tolist()
        else:
            arr = np.asarray(X, dtype=object)
            if arr.ndim == 2:
                values = [" ".join("" if v is None else str(v) for v in row) for row in arr]
            else:
                values = ["" if v is None else str(v) for v in arr]
        return [v if isinstance(v, str) else str(v) for v in values]

    def fit(self, X: Any, y=None):
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True, stop_words=list(STOPWORDS), ngram_range=self.ngram_range,
            max_features=self.max_features, min_df=self.min_df, sublinear_tf=self.sublinear_tf,
            token_pattern=_TFIDF_TOKEN_PATTERN,
        )
        self.vectorizer_.fit(self._texts(X))
        return self

    def transform(self, X: Any):
        return self.vectorizer_.transform(self._texts(X))

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()


def _split_feature_groups(X: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    types = data_utils.detect_column_types(X)
    text: set[str] = set()
    for c in X.columns:
        s = X[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        if data_utils.is_id_like(str(c), s):
            continue
        non_null = s.dropna().astype(str)
        non_null = non_null[non_null.str.strip() != ""]
        if len(non_null) >= 3 and float(non_null.str.split().str.len().mean()) >= 3.0 and float(non_null.str.len().mean()) >= 15.0:
            text.add(str(c))
    numeric: list[str] = []
    categorical: list[str] = []
    datetime_cols: list[str] = []
    for c in X.columns:
        name = str(c)
        if name in text:
            continue
        s = X[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(name)
            continue
        if name in set(map(str, types.get("datetime", []))):
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.6:
                datetime_cols.append(name)
                continue
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            numeric.append(name)
        else:
            categorical.append(name)
    return numeric, categorical, datetime_cols, sorted(text)


def compute_feature_importance(enriched: pd.DataFrame, target: str, dataset_id: str,
                               run_id: str) -> dict[str, Any]:
    if target not in enriched.columns:
        raise ValueError(f"Kolom target '{target}' tidak ditemukan.")
    notes: list[str] = []
    data = enriched.dropna(subset=[target]).copy()
    if len(data) > MAX_IMPORTANCE_ROWS:
        data = data.sample(MAX_IMPORTANCE_ROWS, random_state=42).reset_index(drop=True)
        notes.append(f"Feature importance memakai sampel acak {MAX_IMPORTANCE_ROWS:,} baris agar cepat.")
    if len(data) < 20:
        raise ValueError("Butuh minimal 20 baris dengan target terisi untuk menghitung feature importance.")

    y_raw = data[target]
    X = data.drop(columns=[target]).copy()
    empty_cols = [str(c) for c in X.columns if X[c].notna().sum() == 0]
    if empty_cols:
        X = X.drop(columns=empty_cols)
        notes.append(f"Kolom kosong seluruhnya diabaikan: {', '.join(empty_cols[:8])}.")
    id_cols = [str(c) for c in X.columns if data_utils.is_id_like(str(c), X[c])]
    if id_cols:
        X = X.drop(columns=id_cols)
        notes.append(f"Kolom ID diabaikan agar tidak mendominasi: {', '.join(id_cols[:8])}.")
    if X.shape[1] == 0:
        raise ValueError("Tidak ada kolom fitur yang tersisa setelah target dan kolom ID diabaikan.")

    numeric, categorical, datetime_cols, text_cols = _split_feature_groups(X)
    for c in datetime_cols:
        parsed = pd.to_datetime(X[c], errors="coerce", format="mixed")
        X[c] = (parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        numeric.append(c)
    for c in numeric:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in categorical:
        X[c] = X[c].astype(object).where(X[c].notna(), "Tidak diketahui").astype(str)
    for c in text_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), "").astype(str)

    recommendation = problem_types.recommend_problem_type(data, target)
    recommended = recommendation["recommended"]
    task = "classification" if recommended in ("classification", "ordinal_classification") else "regression"
    if recommended != task:
        notes.append(
            f"Jenis target direkomendasikan: {problem_types.task_label(recommended)}; "
            f"feature importance memakai pendekatan {task}."
        )
    if task == "classification":
        y = y_raw.astype(str).reset_index(drop=True)
        X = X.reset_index(drop=True)
        counts = y.value_counts()
        rare = counts[counts < 2].index.tolist()
        if rare:
            mask = ~y.isin(rare)
            X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
            notes.append(f"Kelas dengan <2 baris diabaikan: {', '.join(map(str, rare[:6]))}.")
        if y.nunique() < 2:
            raise ValueError("Target klasifikasi hanya punya satu kelas yang valid.")
        if y.nunique() > 30:
            raise ValueError(f"Target punya {y.nunique()} kelas; terlalu banyak untuk feature importance.")
        try:
            stratify = y if y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=stratify)
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        estimator = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2)
        scoring = "f1_macro"
    else:
        y_num = pd.to_numeric(y_raw, errors="coerce")
        mask = y_num.notna()
        if (~mask).any():
            notes.append(f"{int((~mask).sum())} baris dengan target non-numerik diabaikan.")
            X = X[mask].reset_index(drop=True)
            y_num = y_num[mask].reset_index(drop=True)
        if len(y_num) < 20:
            raise ValueError("Baris valid terlalu sedikit untuk menghitung feature importance.")
        X_train, X_test, y_train, y_test = train_test_split(X, y_num, test_size=0.2, random_state=42)
        estimator = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=2)
        scoring = "r2"

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Tidak diketahui")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=25, sparse_output=False)),
        ]), categorical))
    if text_cols:
        transformers.append(("text", _TextTfidf(
            ngram_range=(1, 2), max_features=250, min_df=2 if len(X) >= 20 else 1, sublinear_tf=True,
        ), text_cols))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    pipe = Pipeline([("pre", pre), ("model", estimator)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

    if task == "classification":
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
        }
    else:
        pred_num = np.asarray(pred, dtype=float)
        y_true = np.asarray(y_test, dtype=float)
        metrics = {
            "r2": round(float(r2_score(y_true, pred_num)), 4),
            "rmse": round(float(root_mean_squared_error(y_true, pred_num)), 4),
            "mae": round(float(mean_absolute_error(y_true, pred_num)), 4),
        }

    X_imp, y_imp = X_test, y_test
    if len(X_imp) > 800:
        sampled = X_imp.sample(800, random_state=42)
        X_imp, y_imp = sampled, y_test.loc[sampled.index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        perm = permutation_importance(
            pipe, X_imp, y_imp, scoring=scoring, n_repeats=5 if len(X_imp) <= 500 else 3,
            random_state=42, n_jobs=1,
        )
    names = [str(c) for c in X_imp.columns]
    means = [float(v) for v in perm.importances_mean]
    stds = [float(v) for v in perm.importances_std]
    order = sorted(range(len(names)), key=lambda i: means[i], reverse=True)[:20]
    positive_total = sum(max(means[i], 0.0) for i in order)
    features = [
        {
            "feature": names[i],
            "importance": round(means[i], 5),
            "std": round(stds[i], 5),
            "share_pct": round(max(means[i], 0.0) / positive_total * 100, 1) if positive_total > 0 else 0.0,
        }
        for i in order
    ]

    chart_path = ""
    if features:
        plot_items = list(reversed(features[:12]))
        with plt.rc_context(LIGHT_RC):
            fig, ax = plt.subplots(figsize=(8.0, max(2.8, 0.4 * len(plot_items) + 1.3)))
            ax.barh([f["feature"][:32] for f in plot_items], [f["importance"] for f in plot_items],
                    xerr=[f["std"] for f in plot_items], color="#2563eb", ecolor="#64748b", capsize=2)
            metric_label = "f1_macro" if task == "classification" else "R²"
            ax.set_title(f"Feature Importance (Permutation) — target: {target} · {metric_label}", fontsize=11, fontweight="bold")
            ax.set_xlabel(f"Penurunan {metric_label} saat kolom diacak")
            ax.grid(True, axis="x", alpha=0.3)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            fig.tight_layout()
            chart_path = config.rel(_out_dir(dataset_id) / f"{run_id}_feature_importance.png")
            fig.savefig(config.abs_path(chart_path), dpi=110, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    return automl._to_py({
        "ok": True,
        "target": target,
        "task": task,
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model": "Random Forest",
        "metrics": metrics,
        "metric_scoring": scoring,
        "method": (
            "Permutation importance pada data uji: setiap kolom asli diacak lalu diukur penurunan metrik "
            f"({scoring}); semakin besar semakin penting. Kolom teks diwakili fitur TF-IDF-nya."
        ),
        "features": features,
        "text_columns": text_cols,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetime_cols,
        "excluded_columns": id_cols + empty_cols,
        "chart": chart_path,
        "notes": notes,
    })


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
