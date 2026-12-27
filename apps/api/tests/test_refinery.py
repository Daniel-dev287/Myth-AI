from __future__ import annotations

import json

import pandas as pd
import pytest

from datalab import agent
from datalab import config
from datalab import data_utils
from datalab import refinery
from datalab import storage


def _raw_df(n: int = 60) -> pd.DataFrame:
    reviews = [
        "Barang bagus dan pengiriman cepat",
        "Pelayanan ramah sekali dan cepat",
        "Barang rusak pengiriman lama",
    ]
    return pd.DataFrame({
        "id": [f"ID-{i}" for i in range(n)],
        "tanggal": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
        "kategori": ["A", "B", "C"] * (n // 3),
        "x": [float(i % 10) for i in range(n)],
        "y": [float((i % 10) * 2 + (i % 3)) for i in range(n)],
        "ulasan": [f"{reviews[i % 3]} nomor {i % 5}" for i in range(n)],
    })


def test_clean_and_enrich_and_target_candidates(tmp_env):
    df = _raw_df()
    df.loc[0, "x"] = None
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    enriched, info = refinery.clean_and_enrich(df)
    assert info["rows_original"] == 61
    assert info["duplicates_removed"] == 1
    assert info["rows_after"] == 60
    assert "tanggal_tahun" in info["derived_features"]
    assert "panjang_ulasan" in info["derived_features"]
    assert "tanggal_bulan" in enriched.columns and "jumlah_kata_ulasan" in enriched.columns
    assert "panjang_id" not in info["derived_features"]
    assert info["missing_columns"]["x"]["count"] == 1
    assert refinery.detect_text_columns(df) == ["ulasan"]
    cands = [c["name"] for c in refinery.target_candidates(enriched, exclude=info["derived_features"])]
    assert "y" in cands and "kategori" in cands
    assert "id" not in cands and "ulasan" not in cands and "tanggal" not in cands


def test_tokenization_and_tfidf(tmp_env):
    df = _raw_df()
    out = refinery.analyze_text_columns(df, "ds-tok", "run1")
    assert len(out) == 1 and out[0]["column"] == "ulasan"
    tokens = [t["token"] for t in out[0]["top_tokens"]]
    assert "barang" in tokens or "cepat" in tokens
    assert "dan" not in tokens
    assert out[0]["tfidf_top"] and out[0]["vocab_size"] > 5
    assert config.abs_path(out[0]["chart"]).exists()


def test_feature_importance_regression_and_classification(tmp_env):
    df = _raw_df(90)
    enriched, _ = refinery.clean_and_enrich(df)
    res = refinery.compute_feature_importance(enriched, "y", "ds-ref", "run1")
    assert res["ok"] and res["task"] == "regression"
    assert {"r2", "rmse", "mae"} <= set(res["metrics"])
    top_names = [f["feature"] for f in res["features"][:2]]
    assert "x" in top_names
    assert res["features"][0]["importance"] > 0
    assert config.abs_path(res["chart"]).exists()
    json.dumps(res)

    res2 = refinery.compute_feature_importance(enriched, "kategori", "ds-ref", "run2")
    assert res2["ok"] and res2["task"] == "classification"
    assert "f1_macro" in res2["metrics"]


def test_run_refinery_with_mocked_ai(monkeypatch, tmp_env):
    df = _raw_df(60)
    ds = data_utils.ingest_bytes("mentah.csv", df.to_csv(index=False).encode())
    seen = {}

    def fake_target(**kwargs):
        assert any(c["name"] == "y" for c in kwargs["candidates"])
        return {"target": "kategori", "reason": "Kategori paling bermakna.", "source": "ai"}

    def fake_insight(**kwargs):
        seen.update(kwargs)
        return {
            "content": "## Insight Utama\n- Temuan terverifikasi.",
            "steps": [{"index": 1, "code": "print(1)", "ok": True, "stdout": "1"}],
            "figures": [], "model": "mock",
        }

    monkeypatch.setattr(agent, "suggest_target", fake_target)
    monkeypatch.setattr(agent, "generate_refinery_insights", fake_insight)
    res = refinery.run_refinery(
        dataset=ds, df=df, summary="ringkasan", model="mock", dataset_id=ds["id"],
    )
    assert res["target"] == "kategori" and res["target_source"] == "ai"
    assert res["target_reason"] == "Kategori paling bermakna."
    assert res["cleaning"]["derived_features"]
    assert res["tokenization"] and res["importance"]["ok"]
    assert config.abs_path(res["cleaned_csv"]).exists()
    assert "token_teratas" in seen["context"] and "feature_importance" in seen["context"]
    assert res["insight"]["content"].startswith("## Insight Utama")
    json.dumps(res)

    storage.save_refinery_run(dataset_id=ds["id"], target=res["target"], results=res)
    latest = storage.latest_refinery_run(ds["id"])
    assert latest["results"]["target"] == "kategori"


def test_run_refinery_target_fallback_and_ai_failure(monkeypatch, tmp_env):
    df = _raw_df(48)
    ds = data_utils.ingest_bytes("mentah2.csv", df.to_csv(index=False).encode())
    monkeypatch.setattr(agent, "suggest_target", lambda **kw: {"target": "tidak_ada", "reason": "x", "source": "ai"})

    def failing_insight(**kwargs):
        raise agent.AgentError("LLM mati")

    monkeypatch.setattr(agent, "generate_refinery_insights", failing_insight)
    res = refinery.run_refinery(dataset=ds, df=df, summary="s", model="m", dataset_id=ds["id"])
    assert res["target_source"] == "fallback"
    assert res["target"] in df.columns
    assert res["insight"]["error"] == "LLM mati"
    assert any("Insight AI gagal" in n for n in res["notes"])
    assert res["importance"]["ok"]


def test_run_refinery_manual_target(tmp_env):
    df = _raw_df(48)
    ds = data_utils.ingest_bytes("mentah3.csv", df.to_csv(index=False).encode())
    res = refinery.run_refinery(
        dataset=ds, df=df, summary="s", target="y", model="m", use_ai=False, dataset_id=ds["id"],
    )
    assert res["target"] == "y" and res["target_source"] == "manual"
    assert res["insight"]["error"] == "Insight AI dinonaktifkan."
    assert res["importance"]["ok"]
