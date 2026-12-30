from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from datalab import automl, config, diagnostics, problem_types, validation
import main
import model_card


def _classification_df(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = np.where(x1 + 0.3 * x2 > 0.0, "Ya", "Tidak")
    return pd.DataFrame({"x1": x1, "x2": x2, "kota": rng.choice(["A", "B", "C"], size=n), "puas": y})


def _regression_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 10.0 + 3.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.2, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "harga": y})


def _ordinal_df(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(13)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    score = x1 + 0.4 * x2
    rating = pd.cut(score, bins=[-99, -0.7, -0.2, 0.2, 0.7, 99], labels=[1, 2, 3, 4, 5]).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "rating": rating})


def _count_df(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    lam = np.exp(0.8 + 0.4 * x1 + 0.2 * x2)
    count = rng.poisson(lam)
    return pd.DataFrame({"x1": x1, "x2": x2, "jumlah_kejadian": count})


def _forecast_df(n: int = 110) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    idx = np.arange(n)
    sales = 20.0 + 0.5 * idx + 4.0 * np.sin(idx / 5.0) + rng.normal(0.0, 0.5, size=n)
    return pd.DataFrame({
        "tanggal": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "promo": rng.integers(0, 2, size=n),
        "penjualan": sales,
    })


def test_problem_type_recommendations_are_explicit_suggestions():
    cls = _classification_df()
    rec = problem_types.recommend_problem_type(cls, "puas")
    assert rec["recommended"] == "classification"
    assert rec["reason"] and rec["recommended_label"]

    reg = _regression_df()
    assert problem_types.recommend_problem_type(reg, "harga")["recommended"] == "regression"

    ordinal = _ordinal_df()
    rec_ord = problem_types.recommend_problem_type(ordinal, "rating")
    assert rec_ord["recommended"] == "ordinal_classification"
    assert any(a["value"] == "regression" for a in rec_ord["alternatives"])

    count = _count_df()
    assert problem_types.recommend_problem_type(count, "jumlah_kejadian")["recommended"] == "count_prediction"

    ts = _forecast_df()
    rec_ts = problem_types.recommend_problem_type(ts, "penjualan")
    assert "tanggal" in rec_ts["time_columns"]
    assert any(a["value"] == "time_series_forecast" for a in rec_ts["alternatives"])


def test_stratified_and_repeated_cv_preserve_classes_and_report_std():
    rng = np.random.default_rng(3)
    y = np.array(["A"] * 60 + ["B"] * 30)
    rng.shuffle(y)
    split = validation.make_splits(
        y, "classification", validation_strategy="cv", test_size=0.2,
        cv_folds=5, cv_repeats=2, random_state=42,
    )
    assert split["cv_folds_used"] == 5
    assert split["cv_repeats"] == 2
    assert len(split["folds"]) == 10
    overall_b = float((y == "B").mean())
    for fold in split["folds"]:
        val = y[fold["val_idx"]]
        assert len(val) > 0
        assert abs(float((val == "B").mean()) - overall_b) < 0.15
        assert set(fold["train_idx"]).isdisjoint(set(fold["val_idx"]))
    assert {f["repeat"] for f in split["folds"]} == {0, 1}

    df = _classification_df(100)
    res = automl.run_automl(
        df, "puas", task="classification", dataset_id="ds-cv",
        cv_folds=3, cv_repeats=2, bootstrap_iterations=20,
    )
    assert res["schema_version"] == 2
    best = res["best_model"]
    assert res["validation"]["test_locked"] is True
    assert len(res["models"][best]["cv"]["folds"]) == 6
    assert res["best_cv_metrics"]["std"] >= 0.0
    assert "test" in res["models"][best]
    assert all("test" not in data for name, data in res["models"].items() if name != best)


def test_model_selection_uses_cv_not_test_metrics(tmp_env):
    df = _classification_df(120)
    res = automl.run_automl(
        df, "puas", task="classification", dataset_id="ds-select",
        algorithms=["Logistic Regression", "Random Forest"], cv_folds=4,
        bootstrap_iterations=20,
    )
    primary = res["validation"]["primary_metric"]
    higher = res["validation"]["higher_is_better"]
    cv_scores = {name: m["cv"]["primary_mean"] for name, m in res["models"].items()}
    expected = max(cv_scores, key=cv_scores.get) if higher else min(cv_scores, key=cv_scores.get)
    assert res["best_model"] == expected
    assert res["models"][res["best_model"]]["test"]["metrics"] == res["best_metrics"]
    assert primary in res["best_metrics"]
    card = model_card.build_model_card(res)
    assert card["validation"]["test_locked"] is True
    assert card["ranking"][0]["model"] == res["best_model"]
    assert "CV" in card["narrative"] or "cv" in card["narrative"].lower()
    assert "split train/test tunggal" not in " ".join(card["limitations"])


def test_temporal_split_and_rolling_origin_never_leak_future():
    times = pd.date_range("2024-01-01", periods=80, freq="D").to_numpy()
    y = np.arange(80, dtype=float)
    split = validation.make_splits(
        y, "regression", validation_strategy="temporal", test_size=0.2,
        cv_folds=4, random_state=42, time_order=times, purge_gap=2,
    )
    assert split["time_ordered"] is True
    assert split["strategy"] == "temporal_rolling_origin"
    test_idx = split["test_idx"]
    assert np.all(np.diff(test_idx) > 0)
    dev_idx = split["dev_idx"]
    assert times[test_idx].min() > times[dev_idx].max()
    for fold in split["folds"]:
        train_t = times[fold["train_idx"]]
        val_t = times[fold["val_idx"]]
        assert train_t.max() < val_t.min()
        assert len(fold["val_idx"]) > 0
    # Rolling origin: blok validasi bergeser ke depan dan data latih bertambah.
    first, last = split["folds"][0], split["folds"][-1]
    assert len(last["train_idx"]) > len(first["train_idx"])
    assert times[first["val_idx"]].min() < times[last["val_idx"]].min()


def test_forecasting_rolling_origin_and_purge_gap(tmp_env):
    df = _forecast_df(120)
    res = automl.run_automl(
        df, "penjualan", task="time_series_forecast", dataset_id="ds-forecast",
        time_column="tanggal", forecast_horizon=7, algorithms=["Ridge"],
        cv_folds=3, bootstrap_iterations=20,
    )
    assert res["task"] == "time_series_forecast"
    assert res["validation"]["strategy"] == "temporal_rolling_origin"
    assert res["validation"]["time_ordered"] is True
    assert res["validation"]["purge_gap"] >= 7
    assert res["forecasting"]["forecast_horizon"] == 7
    assert res["best_metrics"]["rmse"] < 10.0
    assert res["uncertainty"]["bootstrap"]["metrics"]
    assert res["diagnostics"]["model"]["residual_autocorrelation"]["values"]
    assert all(config.abs_path(c["path"]).exists() for c in res["charts"])
    json.dumps(res)


def test_all_problem_types_run_with_diagnostics_and_ci(tmp_env):
    cases = [
        ("classification", _classification_df(), "puas", ["Logistic Regression"]),
        ("regression", _regression_df(), "harga", ["Ridge"]),
        ("ordinal_classification", _ordinal_df(), "rating", ["Logistic Regression"]),
        ("count_prediction", _count_df(), "jumlah_kejadian", ["Poisson Gradient Boosting"]),
    ]
    for task, df, target, algos in cases:
        res = automl.run_automl(
            df, target, task=task, dataset_id=f"ds-{task}", algorithms=algos,
            cv_folds=3, bootstrap_iterations=25,
        )
        assert res["task"] == task
        assert res["best_model"] == algos[0]
        assert res["models"][algos[0]]["test"]["confidence_interval"]
        assert res["diagnostics"]["data"]["target"]
        assert res["diagnostics"]["model"]["warnings"] is not None
        assert res["uncertainty"]["confidence_level"] == 0.95
        json.dumps(res)

    ordinal_res = automl.run_automl(
        _ordinal_df(), "rating", task="ordinal_classification",
        algorithms=["Logistic Regression"], cv_folds=3, bootstrap_iterations=10,
        class_order=["1", "2", "3", "4", "5"],
    )
    assert ordinal_res["classes"] == ["1", "2", "3", "4", "5"]
    assert "qwk" in ordinal_res["best_metrics"]
    assert "adjacent_accuracy" in ordinal_res["diagnostics"]["model"]
    assert ordinal_res["diagnostics"]["model"]["confusion_matrix"]["labels"] == ["1", "2", "3", "4", "5"]


def test_scientific_regression_recovery_and_diagnostics(tmp_env):
    rng = np.random.default_rng(23)
    n = 150
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 4.0 + 2.5 * x1 + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "nilai": y})
    res = automl.run_automl(
        df, "nilai", task="regression", dataset_id="ds-sci",
        algorithms=["Ridge"], cv_folds=5, bootstrap_iterations=40,
    )
    assert res["best_metrics"]["r2"] > 0.8
    assert res["feature_importance"][0]["feature"] == "x1"
    model_diag = res["diagnostics"]["model"]
    assert "normality_residuals" in model_diag["assumptions"]
    assert "homoscedasticity_breusch_pagan" in model_diag["assumptions"]
    assert model_diag["prediction_interval"]["residual_lower"] < 0
    assert model_diag["prediction_interval"]["residual_upper"] > 0
    ci = res["models"]["Ridge"]["test"]["confidence_interval"]["r2"]
    assert ci["lower"] <= ci["upper"]
    assert ci["lower"] <= res["best_metrics"]["r2"] <= ci["upper"]

    # Determinisme bootstrap dan seed.
    pred = y[:40] + rng.normal(0, 0.5, 40)
    a = diagnostics.bootstrap_intervals("regression", y[:40], pred, iterations=30, random_state=9)
    b = diagnostics.bootstrap_intervals("regression", y[:40], pred, iterations=30, random_state=9)
    assert a == b


def test_collinearity_and_outlier_diagnostics(tmp_env):
    rng = np.random.default_rng(29)
    n = 120
    x1 = rng.normal(size=n)
    df = pd.DataFrame({
        "x1": x1,
        "x1_copy": x1 * 2.0 + 0.001 * rng.normal(size=n),
        "x3": rng.normal(size=n),
        "target": 2 * x1 + rng.normal(size=n),
    })
    df.loc[0, "x3"] = 50.0
    res = automl.run_automl(
        df, "target", task="regression", dataset_id="ds-diag",
        algorithms=["Ridge"], cv_folds=3, bootstrap_iterations=10,
    )
    data_diag = res["diagnostics"]["data"]
    vif = {row["feature"]: row["vif"] for row in data_diag["multicollinearity"]["vif"]}
    assert vif["x1"] >= 10.0 and vif["x1_copy"] >= 10.0
    assert any(w.startswith("Multikolinearitas") for w in data_diag["warnings"])
    assert any(row["feature"] == "x3" for row in data_diag["outliers"])


def test_validation_errors_for_task_and_target(tmp_env):
    ordinal = _ordinal_df()
    with pytest.raises(ValueError):
        automl.run_automl(ordinal, "rating", task="ordinal_classification", class_order=["1", "2"])
    with pytest.raises(ValueError):
        automl.run_automl(ordinal, "rating", task="tidak_dikenal")

    count = _count_df()
    negative = count.copy()
    negative.loc[0, "jumlah_kejadian"] = -1
    with pytest.raises(ValueError):
        automl.run_automl(negative, "jumlah_kejadian", task="count_prediction")
    continuous = count.copy()
    continuous["jumlah_kejadian"] = continuous["jumlah_kejadian"].astype(float) + 0.5
    with pytest.raises(ValueError):
        automl.run_automl(continuous, "jumlah_kejadian", task="count_prediction")

    numeric_only = pd.DataFrame({"x": np.arange(40, dtype=float), "y": np.arange(40, dtype=float) * 2})
    with pytest.raises(ValueError):
        automl.run_automl(numeric_only, "y", task="time_series_forecast")

    dup = _forecast_df(60)
    dup.loc[1, "tanggal"] = dup.loc[0, "tanggal"]
    with pytest.raises(ValueError):
        automl.run_automl(dup, "penjualan", task="time_series_forecast", time_column="tanggal")

    with pytest.raises(ValueError):
        automl.run_automl(_regression_df(), "harga", task="regression", validation_strategy="acak")
    with pytest.raises(ValueError):
        automl.run_automl(_regression_df(), "harga", task="regression", validation_strategy="temporal")


def test_api_recommendation_and_new_automl_payload(tmp_env):
    client = TestClient(main.app)
    df = _classification_df(70)
    csv = df.to_csv(index=False).encode("utf-8")
    up = client.post("/datasets", files={"file": ("uji_tahap2.csv", io.BytesIO(csv), "text/csv")})
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]
    try:
        rec = client.get(f"/datasets/{ds_id}/automl/recommendation", params={"target": "puas"})
        assert rec.status_code == 200, rec.text
        body = rec.json()
        assert body["recommended"] == "classification"
        assert body["reason"]
        assert "classification" in body["available_algorithms"]

        ml = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "puas", "task": "classification", "validation_strategy": "cv",
            "cv_folds": 3, "cv_repeats": 2, "bootstrap_iterations": 20,
            "algorithms": ["Logistic Regression"],
        })
        assert ml.status_code == 200, ml.text
        payload = ml.json()
        assert payload["schema_version"] == 2
        assert payload["validation"]["cv_folds_used"] == 3
        assert payload["validation"]["cv_repeats"] == 2
        assert payload["uncertainty"]["bootstrap"]["metrics"]
        assert payload["model_card"]["validation"]["test_locked"] is True

        bad = client.post(f"/datasets/{ds_id}/automl", json={"target": "puas", "cv_folds": 1})
        assert bad.status_code == 400
        bad_task = client.get(f"/datasets/{ds_id}/automl/recommendation", params={"target": "tidak_ada"})
        assert bad_task.status_code == 400
    finally:
        client.delete(f"/datasets/{ds_id}")


def test_evaluate_additional_data_with_saved_model(tmp_env):
    df = _classification_df(100)
    res = automl.run_automl(
        df, "puas", task="classification", dataset_id="ds-eval",
        cv_folds=3, bootstrap_iterations=20, algorithms=["Logistic Regression"],
    )
    assert res["model_artifact"]
    assert config.abs_path(res["model_artifact"]).exists()
    assert res["model_metadata"]["feature_columns"] == ["x1", "x2", "kota"]

    extra = _classification_df(40)
    evaluation = automl.evaluate_additional_data(extra, res)
    assert evaluation["n_rows_uploaded"] == 40
    assert evaluation["n_rows_evaluated"] == 40
    assert evaluation["metrics"]["accuracy"] is not None
    assert evaluation["metrics"]["recall_macro"] is not None
    assert evaluation["metrics"]["f1_macro"] is not None
    cm = evaluation["confusion_matrix"]
    assert cm["labels"]
    assert sum(sum(row) for row in cm["matrix"]) == 40
    assert {row["class"] for row in evaluation["per_class"]} >= {"Ya", "Tidak"}

    with pytest.raises(ValueError, match="target"):
        automl.evaluate_additional_data(extra.drop(columns=["puas"]), res)
    with pytest.raises(ValueError, match="fitur"):
        automl.evaluate_additional_data(extra.drop(columns=["x2"]), res)

    reg = automl.run_automl(
        _regression_df(60), "harga", task="regression", dataset_id="ds-eval-reg",
        cv_folds=3, bootstrap_iterations=0, algorithms=["Ridge"],
    )
    reg_eval = automl.evaluate_additional_data(_regression_df(20), reg)
    assert reg_eval["metrics"]["r2"] is not None
    assert reg_eval["confusion_matrix"] is None

    ts = automl.run_automl(
        _forecast_df(60), "penjualan", task="time_series_forecast", dataset_id="ds-eval-ts",
        time_column="tanggal", forecast_horizon=7, cv_folds=3, bootstrap_iterations=0,
        algorithms=["Ridge"],
    )
    ts_eval = automl.evaluate_additional_data(_forecast_df(45), ts)
    assert ts_eval["n_rows_evaluated"] > 0
    assert ts_eval["metrics"]["rmse"] is not None


def test_api_evaluate_additional_data(tmp_env):
    client = TestClient(main.app)
    df = _classification_df(80)
    csv = df.to_csv(index=False).encode("utf-8")
    up = client.post("/datasets", files={"file": ("uji_eval.csv", io.BytesIO(csv), "text/csv")})
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]
    try:
        ml = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "puas", "task": "classification", "validation_strategy": "cv",
            "cv_folds": 3, "bootstrap_iterations": 20, "algorithms": ["Logistic Regression"],
        })
        assert ml.status_code == 200, ml.text
        assert ml.json().get("model_artifact")

        extra = _classification_df(30)
        res = client.post(
            f"/datasets/{ds_id}/automl/evaluate",
            files={"file": ("data_tambahan.csv", io.BytesIO(extra.to_csv(index=False).encode("utf-8")), "text/csv")},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["n_rows_evaluated"] == 30
        assert body["metrics"]["accuracy"] is not None
        assert body["metrics"]["recall_macro"] is not None
        assert body["confusion_matrix"]["labels"]
        assert body["per_class"]

        no_target = extra.drop(columns=["puas"])
        bad = client.post(
            f"/datasets/{ds_id}/automl/evaluate",
            files={"file": ("tanpa_target.csv", io.BytesIO(no_target.to_csv(index=False).encode("utf-8")), "text/csv")},
        )
        assert bad.status_code == 400
        assert "target" in bad.json()["detail"].lower()
    finally:
        client.delete(f"/datasets/{ds_id}")
