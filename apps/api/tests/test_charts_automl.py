from __future__ import annotations

import json

import pandas as pd
import pytest

from datalab import automl
from datalab import charts
from datalab import config
from datalab import data_utils


def _mixed_df(n: int = 80) -> pd.DataFrame:
    rng = range(n)
    df = pd.DataFrame({
        "id": [f"ID-{i}" for i in rng],
        "tanggal": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
        "kategori": ["A", "B", "C", "A", "B"] * (n // 5),
        "x": [i % 17 for i in rng],
        "y": [float(i % 17) * 2.0 + (i % 5) for i in rng],
        "teks": [f"ulasan nomor {i} dengan kata unik {i % 7}" for i in rng],
    })
    df.loc[1, "x"] = None
    df.loc[2, "kategori"] = None
    return df


def test_auto_charts(tmp_env):
    df = _mixed_df()
    out = charts.generate_auto_charts(df, "ds-chart")
    assert 3 <= len(out) <= 6
    titles = " ".join(c["title"] for c in out)
    assert "Nilai Kosong" in titles
    assert "Distribusi" in titles
    assert "Korelasi" in titles
    for item in out:
        p = config.abs_path(item["path"])
        assert p.exists() and p.stat().st_size > 1000
        assert item["caption"]
    assert all("id" not in c["title"].lower() or "kosong" in c["title"].lower() for c in out)


def test_auto_charts_empty(tmp_env):
    assert charts.generate_auto_charts(pd.DataFrame(), "ds") == []


def test_auto_charts_theme_paths(tmp_env):
    dark = charts.generate_auto_charts(_mixed_df(), "ds-theme", theme="dark")
    light = charts.generate_auto_charts(_mixed_df(), "ds-theme", theme="light")
    assert dark and all("/dark/" in c["path"] for c in dark)
    assert light and all("/light/" in c["path"] for c in light)
    for item in dark + light:
        assert config.abs_path(item["path"]).exists()


def test_automl_cleaning_duplicates_and_missing(tmp_env):
    df = _mixed_df(60)
    df = pd.concat([df, df.iloc[[3, 4]]], ignore_index=True)
    res = automl.run_automl(df, "kategori", task="classification", dataset_id="ds-clean")
    c = res["cleaning"]
    assert c["rows_original"] == 62
    assert c["duplicates_removed"] == 2
    assert c["rows_target_missing_removed"] == 1
    assert c["rows_missing_removed"] == 1
    assert c["rows_remaining"] == 58
    assert res["n_rows"] == 58
    assert res["algorithm_choice"]["source"] == "default"
    assert any("duplikat" in n for n in res["notes"])
    assert any("nilai kosong" in n for n in res["notes"])


def test_automl_missing_fallback_when_too_few_rows(tmp_env):
    df = _mixed_df(30)
    for i in range(20):
        df.loc[i, "x"] = None
    res = automl.run_automl(
        df, "kategori", task="classification", dataset_id="ds-fallback",
        algorithms=["Logistic Regression"],
    )
    c = res["cleaning"]
    assert c["fallback_impute"] is True
    assert c["rows_missing_removed"] == 0
    assert any("diimputasi" in n for n in res["notes"])
    assert res["models"]


def test_automl_manual_algorithm_selection(tmp_env):
    df = _mixed_df(100)
    res = automl.run_automl(
        df, "kategori", task="classification", dataset_id="ds-manual",
        algorithms=["Extra Trees", "Random Forest"],
    )
    assert res["algorithm_choice"]["source"] == "manual"
    assert res["algorithm_choice"]["algorithms"] == ["Extra Trees", "Random Forest"]
    assert set(res["models"]) == {"Extra Trees", "Random Forest"}
    with pytest.raises(ValueError):
        automl.run_automl(df, "kategori", task="classification", algorithms=["Tidak Ada"])


def test_automl_ai_algorithm_choice(monkeypatch, tmp_env):
    captured = {}

    def fake_choose(**kwargs):
        captured.update(kwargs)
        return {
            "algorithms": ["Extra Trees", "Logistic Regression"], "reason": "Alasan dari AI.",
            "per_algoritma": {"Extra Trees": "Cocok."}, "source": "ai",
        }

    monkeypatch.setattr(automl.agent, "choose_algorithms", fake_choose)
    df = _mixed_df(100)
    res = automl.run_automl(
        df, "kategori", task="auto", use_ai=True, model="model-ai", summary="ringkas",
        dataset_id="ds-ai",
    )
    assert captured["task"] == "classification" and captured["target"] == "kategori"
    assert captured["available"] == automl.available_algorithms("classification")
    assert res["algorithm_choice"]["source"] == "ai"
    assert res["algorithm_choice"]["reason"] == "Alasan dari AI."
    assert set(res["models"]) == {"Extra Trees", "Logistic Regression"}


def test_automl_classification(tmp_env):
    df = _mixed_df(120)
    res = automl.run_automl(df, "kategori", task="auto", dataset_id="ds-ml")
    assert res["task"] == "classification"
    assert res["best_model"] in ("Logistic Regression", "Random Forest")
    assert "accuracy" in res["best_metrics"] and "f1_macro" in res["best_metrics"]
    assert 0.0 <= res["best_metrics"]["accuracy"] <= 1.0
    assert res["charts"] and all(config.abs_path(c["path"]).exists() for c in res["charts"])
    assert res["feature_importance"]
    assert any("ID diabaikan" in n for n in res["notes"])
    json.dumps(res)
    assert all(not f.startswith("id") for f in (i["feature"] for i in res["feature_importance"]))


def test_automl_regression(tmp_env):
    df = _mixed_df(100)
    res = automl.run_automl(df, "y", task="regression", dataset_id="ds-ml")
    assert res["task"] == "regression"
    assert res["best_model"] in ("Ridge", "Random Forest")
    assert {"r2", "rmse", "mae"} <= set(res["best_metrics"])
    assert res["charts"] and all(config.abs_path(c["path"]).exists() for c in res["charts"])
    json.dumps(res)


def test_automl_auto_detect_regression(tmp_env):
    df = _mixed_df(60)
    res = automl.run_automl(df, "y", task="auto", dataset_id="ds-ml")
    assert res["task"] == "regression"


def test_automl_validation(tmp_env):
    df = _mixed_df(40)
    with pytest.raises(ValueError):
        automl.run_automl(df, "tidak_ada")
    with pytest.raises(ValueError):
        automl.run_automl(df.head(5), "kategori")
    only_one = df.copy()
    only_one["konstan"] = "A"
    with pytest.raises(ValueError):
        automl.run_automl(only_one, "konstan")
    with pytest.raises(ValueError):
        automl.run_automl(df[["kategori"]], "kategori")
