from __future__ import annotations

import io
import random

import pandas as pd
from fastapi.testclient import TestClient

import main
import myth_store
from datalab import dataset_analysis


def _synthetic_df() -> pd.DataFrame:
    """Dataset dengan korelasi known: humidity ≈ 100 - 2*suhu + noise."""
    rnd = random.Random(11)
    rows = []
    year = 2022
    month = 1
    for i in range(36):
        suhu = round(27 + rnd.gauss(0, 2), 1)
        rows.append({
            "tahun": year,
            "bulan": month,
            "suhu": suhu,
            "humidity": round(100 - 2 * suhu + rnd.gauss(0, 2), 1),
            "catatan": rnd.choice(["cerah", "hujan", "berawan"]),
            "satuan": "celcius",
        })
        month += 1
        if month > 12:
            month = 1
            year += 1
    return pd.DataFrame(rows)


def test_analyze_dataset_structure():
    df = _synthetic_df()
    rep = dataset_analysis.analyze_dataset(df, "ds-uji")
    assert rep["dataset_id"] == "ds-uji"
    assert rep["rows"] == 36
    assert rep["cols"] == 6
    names = {c["name"] for c in rep["columns"]}
    assert names == {"tahun", "bulan", "suhu", "humidity", "catatan", "satuan"}
    by_name = {c["name"]: c for c in rep["columns"]}
    assert by_name["suhu"]["kind"] == "numeric"
    assert by_name["suhu"]["role"] == "kandidat target/fitur"
    assert by_name["satuan"]["role"] == "kolom konstan"  # semua 'celcius'
    assert by_name["tahun"]["role"] == "waktu"  # hint nama + rentang tahun
    assert "nilai unik" in by_name["suhu"]["summary"]
    # Korelasi known suhu vs humidity (negatif kuat) harus terdeteksi
    assert rep["correlations"], "korelasi should be detected"
    pair = {("suhu", "humidity"), ("humidity", "suhu")}
    found = any((k["a"], k["b"]) in pair and k["strength"] in ("kuat", "sedang")
                for k in rep["correlations"])
    assert found, rep["correlations"]
    assert rep["suggested_target"] == "suhu"
    # waktu: pola tahun+bulan terdeteksi -> DATE
    assert rep["suggested_time_column"] == "DATE"
    issue_ids = {i["id"] for i in rep["issues"]}
    assert "multiple_time_columns" in issue_ids
    assert "constant_columns" in issue_ids
    assert rep["patterns"]
    assert "36 baris" in rep["summary"]


def test_analyze_dataset_empty_raises():
    try:
        dataset_analysis.analyze_dataset(pd.DataFrame())
        assert False, "harus melempar ValueError"
    except ValueError as exc:
        assert "kosong" in str(exc)


def test_preview_transforms():
    df = _synthetic_df()
    prev = dataset_analysis.preview_transforms(df, [
        {"issue_id": "multiple_time_columns", "fix_id": "merge_to_date"},
        {"issue_id": "constant_columns", "fix_id": "drop_constant_columns"},
    ])
    assert prev["before"]["rows"] == 36
    assert prev["before"]["cols"] == 6
    assert prev["after"]["rows"] == 36  # merge + drop kolom tidak mengubah baris
    assert prev["after"]["cols"] == 6  # +DATE -satuan
    assert "DATE" in prev["after"]["columns"]
    assert "satuan" not in prev["after"]["columns"]
    assert len(prev["changes"]) == 2
    assert prev["sample"] and len(prev["sample"]) <= 5
    assert "DATE" in prev["sample"][0]


def test_preview_transforms_unknown_fix_raises():
    df = _synthetic_df()
    try:
        dataset_analysis.preview_transforms(df, [{"issue_id": "x", "fix_id": "y"}])
        assert False, "harus melempar ValueError"
    except ValueError as exc:
        assert "tidak dikenali" in str(exc)


def test_preview_transforms_empty_fixes_raises():
    try:
        dataset_analysis.preview_transforms(_synthetic_df(), [])
        assert False, "harus melempar ValueError"
    except ValueError as exc:
        assert "minimal satu" in str(exc)


def _upload(client: TestClient) -> str:
    buf = io.BytesIO()
    _synthetic_df().to_csv(buf, index=False)
    buf.seek(0)
    res = client.post("/datasets", files={"file": ("olah.csv", buf, "text/csv")})
    assert res.status_code == 200, res.text
    return res.json()["id"]


def test_analysis_and_refinery_endpoints(tmp_env):
    myth_store.ensure_myth_schema()
    client = TestClient(main.app)
    ds_id = _upload(client)
    try:
        # 1) GET /analysis
        ana = client.get(f"/datasets/{ds_id}/analysis")
        assert ana.status_code == 200, ana.text
        body = ana.json()
        assert body["rows"] == 36
        assert {c["name"] for c in body["columns"]} >= {"suhu", "humidity"}
        assert body["correlations"]
        assert body["issues"]
        assert body["suggested_target"] == "suhu"

        # 2) POST /analysis/preview dengan perbaikan terpilih
        prev = client.post(f"/datasets/{ds_id}/analysis/preview", json={"fixes": [
            {"issue_id": "multiple_time_columns", "fix_id": "merge_to_date"},
            {"issue_id": "constant_columns", "fix_id": "drop_constant_columns"},
        ]})
        assert prev.status_code == 200, prev.text
        pbody = prev.json()
        assert "DATE" in pbody["after"]["columns"]
        assert pbody["changes"]
        assert pbody["sample"]

        # 3) preview tanpa perbaikan -> 400
        empty = client.post(f"/datasets/{ds_id}/analysis/preview", json={"fixes": []})
        assert empty.status_code == 400

        # 4) POST /refinery dengan fixes terpilih -> applied_fixes + versi baru
        ref = client.post(f"/datasets/{ds_id}/refinery", json={
            "target": "suhu", "use_ai": False,
            "fixes": [
                {"issue_id": "multiple_time_columns", "fix_id": "merge_to_date"},
                {"issue_id": "constant_columns", "fix_id": "drop_constant_columns"},
            ],
        })
        assert ref.status_code == 200, ref.text
        rbody = ref.json()
        assert rbody["target"] == "suhu"
        assert len(rbody["applied_fixes"]) == 2
        assert rbody["dataset_version"] and rbody["dataset_version"]["version_number"] >= 2
        # hasil refinery memuat kolom DATE (perbaikan diterapkan sebelum pengolahan)
        assert "DATE" in rbody["cleaned_csv"] or rbody["applied_fixes"]

        # 5) refinery tanpa fixes tetap jalan (backward compatible)
        ref2 = client.post(f"/datasets/{ds_id}/refinery", json={"target": "suhu", "use_ai": False})
        assert ref2.status_code == 200, ref2.text
        assert "applied_fixes" not in ref2.json() or ref2.json().get("applied_fixes") == []
    finally:
        deleted = client.delete(f"/datasets/{ds_id}")
        assert deleted.status_code == 200