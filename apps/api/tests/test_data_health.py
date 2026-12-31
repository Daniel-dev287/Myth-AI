from __future__ import annotations

import io
import random

import pandas as pd
from fastapi.testclient import TestClient

import main
import myth_store
from datalab import data_health


def _synthetic_df() -> pd.DataFrame:
    rnd = random.Random(7)
    rows = []
    year = 2020
    month = 1
    for i in range(60):
        rows.append({
            "tahun": year,
            "bulan": month,
            "curah_hujan": round(100 + rnd.random() * 200, 1),
            "catatan": "hujan" if i % 2 == 0 else None,
            "status": "aktif",
        })
        month += 1
        if month > 12:
            month = 1
            year += 1
    return pd.DataFrame(rows)


def test_inspect_detects_common_issues():
    df = _synthetic_df()
    report = data_health.inspect_dataset(df, "ds-uji")
    ids = {i["id"] for i in report["issues"]}
    assert "missing_values" in ids
    assert "multiple_time_columns" in ids
    assert "constant_columns" in ids
    assert report["dataset_id"] == "ds-uji"
    assert report["rows"] == 60
    assert report["suggested_target"] == "curah_hujan"
    assert report["suggested_time_column"] == "DATE"
    assert report["summary"]


def test_inspect_finds_duplicate_timestamps_and_rows():
    df = _synthetic_df()
    df["tanggal"] = pd.date_range("2020-01-01", periods=len(df), freq="MS").strftime("%Y-%m")
    df = pd.concat([df, df.head(3)], ignore_index=True)  # 3 baris duplikat
    report = data_health.inspect_dataset(df)
    ids = {i["id"] for i in report["issues"]}
    assert "duplicate_rows" in ids
    # kolom 'tanggal' format YYYY-MM punya nilai berulang tiap tahun -> duplikat timestamp
    assert "duplicate_timestamps" in ids


def test_apply_fixes_expected_results():
    df = _synthetic_df()
    # 1) gabungkan tahun+bulan jadi DATE
    fixed, desc = data_health.apply_fix(df, "multiple_time_columns", "merge_to_date")
    assert "DATE" in fixed.columns
    assert fixed["DATE"].iloc[0] == "2020-01-01"
    assert fixed["DATE"].iloc[-1] == "2024-12-01"
    assert "DATE" in desc
    # 2) isi nilai kosong
    fixed2, desc2 = data_health.apply_fix(fixed, "missing_values", "fill")
    assert int(fixed2.isna().sum().sum()) == 0
    assert "nilai kosong" in desc2
    # 3) hapus baris duplikat
    dup = pd.concat([fixed2, fixed2.head(2)], ignore_index=True)
    fixed3, desc3 = data_health.apply_fix(dup, "duplicate_rows", "drop_duplicates")
    assert len(fixed3) == len(fixed2)
    assert "duplikat" in desc3
    # 4) konversi angka dari teks
    txt = fixed3.copy()
    txt["curah_hujan"] = txt["curah_hujan"].astype(str)
    fixed4, desc4 = data_health.apply_fix(txt, "numeric_as_text", "convert_numeric")
    assert pd.api.types.is_numeric_dtype(fixed4["curah_hujan"])
    assert "angka" in desc4
    # 5) hapus kolom konstan
    fixed5, desc5 = data_health.apply_fix(fixed4, "constant_columns", "drop_constant_columns")
    assert "status" not in fixed5.columns
    assert "konstan" in desc5
    # 6) agregasi per waktu
    agg = _synthetic_df()
    agg["tanggal"] = "2020-01"
    fixed6, desc6 = data_health.apply_fix(agg, "duplicate_timestamps", "aggregate_mean")
    assert len(fixed6) < len(agg)
    assert "diratakan" in desc6


def test_apply_fix_unknown_raises():
    df = _synthetic_df()
    try:
        data_health.apply_fix(df, "tidak_ada", "juga_tidak_ada")
        assert False, "harus melempar ValueError"
    except ValueError as exc:
        assert "tidak dikenali" in str(exc)


def test_friendly_error_mapping():
    fe = data_health.friendly_error(
        "Kolom waktu memiliki timestamp duplikat; agregasi/ratakan data per waktu sebelum forecasting."
    )
    assert fe is not None
    assert fe["message"].startswith("Kolom waktu")
    assert fe["suggestion"]
    assert {f["fix_id"] for f in fe["fixes"]} == {"merge_to_date", "aggregate_mean"}
    assert data_health.friendly_error("error sama sekali lain") is None


def _upload(client: TestClient, filename: str = "hujan.csv") -> str:
    df = _synthetic_df()
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    res = client.post("/datasets", files={"file": (filename, buf, "text/csv")})
    assert res.status_code == 200, res.text
    return res.json()["id"]


def test_health_endpoints_fix_and_automl(tmp_env):
    myth_store.ensure_myth_schema()
    client = TestClient(main.app)
    ds_id = _upload(client)
    try:
        # 1) laporan kesehatan
        health = client.get(f"/datasets/{ds_id}/health")
        assert health.status_code == 200, health.text
        body = health.json()
        assert body["rows"] == 60
        ids = {i["id"] for i in body["issues"]}
        assert "multiple_time_columns" in ids
        assert body["suggested_target"] == "curah_hujan"
        assert body["suggested_time_column"] == "DATE"

        # 2) error Auto-ML tanpa time_column jadi struktur ramah (sebelum perbaikan)
        bad = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "curah_hujan", "task": "time_series_forecast",
        })
        assert bad.status_code == 400, bad.text
        bad_detail = bad.json()["detail"]
        assert isinstance(bad_detail, dict)
        assert bad_detail["message"]
        assert bad_detail["suggestion"]
        assert any(f["fix_id"] == "merge_to_date" for f in bad_detail["fixes"])

        # 3) terapkan perbaikan merge_to_date
        fix = client.post(f"/datasets/{ds_id}/health/fix", json={
            "fixes": [{"issue_id": "multiple_time_columns", "fix_id": "merge_to_date"}],
        })
        assert fix.status_code == 200, fix.text
        fix_body = fix.json()
        assert len(fix_body["applied"]) == 1
        assert "DATE" in fix_body["applied"][0]["description"]
        assert fix_body["dataset_version"] and fix_body["dataset_version"]["version_number"] >= 2
        assert fix_body["dataset_version"]["change_type"] == "data_health_fix"

        # 4) detail dataset memuat kolom DATE
        detail = client.get(f"/datasets/{ds_id}")
        assert detail.status_code == 200
        assert "DATE" in detail.json()["columns"]

        # 5) lineage mencatat perbaikan
        lineage = client.get(f"/datasets/{ds_id}/lineage")
        assert lineage.status_code == 200
        events = [e["event_type"] for e in lineage.json()["events"]]
        assert "data_health_fix" in events

        # 6) Auto-ML forecasting dengan DATE berhasil + manifest reproducibility
        ml = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "curah_hujan", "task": "time_series_forecast",
            "time_column": "DATE", "forecast_horizon": 3,
        })
        assert ml.status_code == 200, ml.text
        ml_body = ml.json()
        assert ml_body["task"] == "time_series_forecast"
        assert ml_body["reproducibility"]["manifest_id"]
    finally:
        deleted = client.delete(f"/datasets/{ds_id}")
        assert deleted.status_code == 200

def test_inspect_no_false_positive_split_time_when_date_exists():
    """Kolom turunan angka YEAR/MONTH/DATE_* tidak boleh dianggap timestamp."""
    rows = []
    for y in (2022, 2023):
        for m in range(1, 13):
            rows.append({
                "YEAR": y, "MONTH": m, "DATE": f"{y}-{m:02d}-01",
                "DATE_tahun": y, "DATE_bulan": m, "DATE_hari": 1,
                "T2M": 24.0 + m * 0.1,
            })
    rep = data_health.inspect_dataset(pd.DataFrame(rows))
    ids = {i["id"] for i in rep["issues"]}
    assert "duplicate_timestamps" not in ids
    assert "multiple_time_columns" not in ids
    assert "constant_columns" in ids  # DATE_hari memang konstan


def test_inspect_still_flags_split_time_without_date():
    rows = [{"YEAR": y, "MONTH": m, "T2M": 24.0 + m * 0.1}
            for y in (2022, 2023) for m in range(1, 13)]
    rep = data_health.inspect_dataset(pd.DataFrame(rows))
    ids = {i["id"] for i in rep["issues"]}
    assert "multiple_time_columns" in ids
    assert "duplicate_timestamps" not in ids
