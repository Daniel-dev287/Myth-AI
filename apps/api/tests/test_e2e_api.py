"""Tes integrasi end-to-end API: alur lengkap satu dataset via HTTP.

Alur: upload -> analisis & pratinjau perbaikan -> Olah Data (refinery) dengan
perbaikan -> Auto-ML -> laporan + unduh -> riwayat/versi -> restore.
Semua lewat TestClient tanpa server eksternal dan tanpa panggilan AI.
"""
from __future__ import annotations

import io
import random

import pandas as pd
from fastapi.testclient import TestClient

import main
import myth_store


def _synthetic_csv() -> bytes:
    """Dataset 36 baris dengan masalah waktu ganda + kolom konstan."""
    rnd = random.Random(11)
    rows = []
    year, month = 2022, 1
    for _ in range(36):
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
    buf = io.BytesIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


def test_e2e_alur_dataset_lengkap(tmp_env):
    myth_store.ensure_myth_schema()
    client = TestClient(main.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    uploaded = client.post(
        "/datasets",
        files={"file": ("e2e.csv", io.BytesIO(_synthetic_csv()), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    ds_id = uploaded.json()["id"]
    report_id = None
    try:
        # 1) Analisis otomatis: pola, masalah, target & kolom waktu.
        analysis = client.get(f"/datasets/{ds_id}/analysis")
        assert analysis.status_code == 200, analysis.text
        ana = analysis.json()
        assert ana["rows"] == 36
        assert ana["suggested_target"] == "suhu"
        assert ana["suggested_time_column"] == "DATE"
        issue_ids = {issue["id"] for issue in ana["issues"]}
        assert {"multiple_time_columns", "constant_columns"} <= issue_ids

        # 2) Pratinjau perbaikan (non-mutating).
        fixes = [
            {"issue_id": "multiple_time_columns", "fix_id": "merge_to_date"},
            {"issue_id": "constant_columns", "fix_id": "drop_constant_columns"},
        ]
        preview = client.post(f"/datasets/{ds_id}/analysis/preview", json={"fixes": fixes})
        assert preview.status_code == 200, preview.text
        prev = preview.json()
        assert "DATE" in prev["after"]["columns"]
        assert "satuan" not in prev["after"]["columns"]
        assert len(prev["changes"]) == 2
        assert prev["sample"]
        empty_preview = client.post(f"/datasets/{ds_id}/analysis/preview", json={"fixes": []})
        assert empty_preview.status_code == 400

        # 3) Olah Data dengan perbaikan terpilih -> versi dataset baru.
        refinery = client.post(f"/datasets/{ds_id}/refinery", json={
            "target": "suhu", "use_ai": False, "fixes": fixes,
        })
        assert refinery.status_code == 200, refinery.text
        ref = refinery.json()
        assert ref["target"] == "suhu"
        assert len(ref["applied_fixes"]) == 2
        assert ref["cleaned_csv"]
        assert ref["reproducibility"]["manifest_id"]
        assert ref["dataset_version"]["version_number"] >= 2
        ref_latest = client.get(f"/datasets/{ds_id}/refinery/latest")
        assert ref_latest.status_code == 200
        assert ref_latest.json()["result"]["target"] == "suhu"

        # 4) Auto-ML regresi tanpa AI.
        automl = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "suhu", "task": "regression", "test_size": 0.25,
            "random_state": 42, "use_ai": False,
        })
        assert automl.status_code == 200, automl.text
        ml = automl.json()
        assert ml["task"] == "regression"
        assert ml["best_model"]
        assert ml["model_card"]["best_model"] == ml["best_model"]
        assert ml["reproducibility"]["manifest_id"]
        ml_latest = client.get(f"/datasets/{ds_id}/automl/latest")
        assert ml_latest.status_code == 200
        assert ml_latest.json()["result"]["best_model"] == ml["best_model"]

        # 5) Laporan: buat, daftar, detail, unduh semua format.
        report = client.post(f"/datasets/{ds_id}/reports", json={
            "title": "Laporan E2E",
            "markdown": (
                "## Ringkasan Eksekutif\n\nDataset berisi 36 baris dan 6 kolom.\n\n"
                "## Temuan Utama\n\n- Kolom suhu dan humidity memiliki hubungan negatif.\n"
            ),
        })
        assert report.status_code == 200, report.text
        rep = report.json()
        report_id = rep["id"]
        assert rep["title"] == "Laporan E2E"
        assert rep["docx_path"] and rep["pdf_path"] and rep["md_path"]
        assert rep["verification"]["total"] >= 1

        listing = client.get(f"/reports?dataset_id={ds_id}")
        assert listing.status_code == 200
        assert any(item["id"] == report_id for item in listing.json()["reports"])
        assert client.get(f"/datasets/{ds_id}/reports").status_code == 200
        detail = client.get(f"/reports/{report_id}")
        assert detail.status_code == 200
        assert detail.json()["dataset_name"]
        for fmt in ("pdf", "docx", "md"):
            download = client.get(f"/reports/{report_id}/download?fmt={fmt}")
            assert download.status_code == 200, (fmt, download.text)
            assert len(download.content) > 100
        md_download = client.get(f"/reports/{report_id}/download?fmt=md")
        assert "Laporan E2E" in md_download.content.decode("utf-8")

        # 6) Riwayat & versi dataset, lalu restore versi awal.
        versions = client.get(f"/datasets/{ds_id}/versions")
        assert versions.status_code == 200, versions.text
        version_list = versions.json()["versions"]
        assert len(version_list) >= 2
        first = next(v for v in version_list if v["version_number"] == 1)
        lineage = client.get(f"/datasets/{ds_id}/lineage")
        assert lineage.status_code == 200, lineage.text
        event_types = {event["event_type"] for event in lineage.json()["events"]}
        assert {"upload", "refinery", "automl", "report"} <= event_types

        restored = client.post(f"/datasets/{ds_id}/versions/{first['id']}/restore")
        assert restored.status_code == 200, restored.text
        assert restored.json()["restored"] is True
        assert restored.json()["current_version"]["sha256"] == first["sha256"]
        final_lineage = client.get(f"/datasets/{ds_id}/lineage").json()
        assert "restore" in {event["event_type"] for event in final_lineage["events"]}
    finally:
        if report_id is not None:
            client.delete(f"/reports/{report_id}")
        deleted = client.delete(f"/datasets/{ds_id}")
        assert deleted.status_code == 200
