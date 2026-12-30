from __future__ import annotations

import hashlib
import io
import random

from fastapi.testclient import TestClient

import journal_rag
import main
import myth_store
from journal_rag import JournalStore
from research import claims as research_claims
from research import reproducibility as research_repro
from verification import build_verification


def _fake_embed(texts):
    out = []
    for text in texts:
        vec = [0.0] * 16
        for token in text.lower().split():
            vec[hash(token) % 16] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        out.append([v / norm for v in vec])
    return out


def _csv_bytes(rows: int = 60) -> bytes:
    rnd = random.Random(11)
    lines = ["kota,umur,belanja,puas"]
    cities = ["Bandung", "Jakarta", "Surabaya"]
    for i in range(rows):
        age = 20 + rnd.randint(0, 40)
        spend = 50000 + age * 2500 + rnd.randint(-10000, 10000)
        label = "Ya" if spend > 140000 else "Tidak"
        lines.append(f"{cities[i % 3]},{age},{spend},{label}")
    lines.append(lines[1])
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_journal_metadata_versions_dedup_search_and_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_rag, "embed_texts", _fake_embed)
    base = tmp_path / "journals"
    store = JournalStore(base_dir=base, collection_name="test_phase3_journal")
    first = tmp_path / "v1.txt"
    first.write_text(
        "Abstract\nPenelitian ini menganalisis korelasi kualitas layanan dan kepuasan pelanggan.\n"
        "Metode\nRegresi linear digunakan untuk menguji pengaruh kualitas layanan.\n",
        encoding="utf-8",
    )
    rec1 = store.index_file(
        first, title="Analisis Korelasi Layanan", authors="Budi", year="2025",
        doi="10.1234/abc.1", journal="Jurnal Riset", volume="1", issue="2", page_range="10-20",
    )
    assert rec1["version"] == 1
    assert rec1["is_current"] is True
    assert rec1["doi"] == "10.1234/abc.1"
    assert rec1["file_sha256"]
    assert any(chunk.get("section") for chunk in store.research_snapshot()["chunks"])

    duplicate = store.index_file(first, title="Judul Lain")
    assert duplicate.get("duplicate") is True
    assert duplicate["doc_id"] == rec1["doc_id"]

    second = tmp_path / "v2.txt"
    second.write_text(
        "Abstract\nVersi kedua menambah analisis kepuasan pelanggan dan loyalitas pelanggan.\n",
        encoding="utf-8",
    )
    rec2 = store.index_file(
        second, title="Analisis Korelasi Layanan Edisi 2", authors="Budi", year="2026",
        doi="https://doi.org/10.1234/ABC.1",
    )
    assert rec2["version"] == 2
    assert rec2["previous_doc_id"] == rec1["doc_id"]
    current_ids = {d["doc_id"] for d in store.list_documents()}
    assert current_ids == {rec2["doc_id"]}
    all_ids = {d["doc_id"] for d in store.list_documents(include_versions=True)}
    assert all_ids == {rec1["doc_id"], rec2["doc_id"]}

    results = store.search("kepuasan pelanggan loyalitas", top_k=5)
    assert results
    assert results[0]["doc_id"] == rec2["doc_id"]
    assert results[0]["version"] == 2
    assert results[0]["doi"] == "10.1234/abc.1"

    detail = store.get_document(rec2["doc_id"])
    assert len(detail["versions"]) == 2
    assert detail["chunks"]

    updated = store.update_metadata(rec2["doc_id"], {"journal": "Jurnal Riset Revisi", "doi": "10.1234/abc.1"})
    assert updated["journal"] == "Jurnal Riset Revisi"
    detail = store.get_document(rec2["doc_id"])
    assert detail["document"]["journal"] == "Jurnal Riset Revisi"
    assert any(c.get("doc_id") == rec2["doc_id"] for c in store.research_snapshot()["chunks"])

    # Hapus versi terbaru -> versi sebelumnya dipromosikan sebagai current.
    assert store.delete_document(rec2["doc_id"]) is True
    remaining = store.list_documents()
    assert [d["doc_id"] for d in remaining] == [rec1["doc_id"]]
    assert remaining[0]["is_current"] is True
    assert store.delete_document(rec1["doc_id"], all_versions=True) is True
    assert store.list_documents(include_versions=True) == []


def test_claims_verification_and_backward_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_rag, "embed_texts", _fake_embed)
    store = JournalStore(base_dir=tmp_path / "journals", collection_name="test_phase3_claims")
    source = tmp_path / "jurnal.txt"
    source.write_text(
        "Penelitian ini menemukan bahwa kualitas layanan meningkatkan kepuasan pelanggan sebesar 35 persen. "
        "Regresi linear digunakan untuk menguji pengaruh kualitas layanan terhadap kepuasan pelanggan.",
        encoding="utf-8",
    )
    rec = store.index_file(source, title="Analisis Korelasi Layanan", authors="Budi", year="2025",
                           doi="10.1234/layanan.2025")

    parsed = research_claims.extract_citations(
        "Kualitas layanan meningkatkan kepuasan pelanggan [Analisis Korelasi Layanan, 2025, hlm. 1]."
    )
    assert len(parsed) == 1
    assert parsed[0]["page"] == 1
    assert parsed[0]["year"] == "2025"

    text = (
        "Kualitas layanan meningkatkan kepuasan pelanggan sebesar 35 persen "
        "[Analisis Korelasi Layanan, 2025, hlm. 1]. "
        "Model ini diprediksi mencapai akurasi 99 persen [Sumber Tidak Dikenal, hlm. 3]."
    )
    result = research_claims.verify_text_claims(
        text, evidence={"nilai": 35, "metrics": {"akurasi": 0.9}}, store=store,
    )
    assert result["claim_summary"]["total"] == len(result["claims"])
    statuses = [c["status"] for c in result["claims"]]
    assert "didukung" in statuses
    assert any(s in ("tidak_didukung", "sebagian", "perlu_ditinjau") for s in statuses)
    assert result["citation_checks"]
    assert result["citation_checks"][0]["doc_id"] == rec["doc_id"]
    assert result["uncertainty_level"] in ("bukti_kuat", "ketidakpastian", "belum_cukup_bukti")

    legacy = build_verification(
        "Kualitas layanan meningkatkan kepuasan pelanggan [Analisis Korelasi Layanan, hlm. 1].",
        {"nilai": 35, "metrics": {}}, [], store=store, snippets=[],
    )
    assert {"total", "supported", "ratio", "unsupported", "level"} <= set(legacy)
    assert "claims" in legacy and "claim_summary" in legacy
    assert "citation_checks" in legacy and "uncertainty_level" in legacy
    assert legacy["claims"][0]["status"] == "didukung"


def test_manifest_schema_verify_detects_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(research_repro, "git_info", lambda: {"commit": "abc", "dirty": False, "source": "test"})
    manifest, canonical = research_repro.build_manifest(
        run_type="automl", run_id="1", dataset_id="ds", dataset_version={"id": 1, "version_number": 1, "sha256": "x"},
        config={"target": "y", "api_key": "rahasia"}, metrics={"accuracy": 0.9}, artifacts=[],
    )
    assert manifest["config"]["api_key"] == "[disembunyikan]"
    record = {
        "id": 1, "run_type": "automl", "run_id": "1", "dataset_id": "ds",
        "dataset_version_id": None, "manifest": manifest, "manifest_sha256": canonical,
    }
    verified = research_repro.verify_manifest(record)
    assert verified["checks"][0]["ok"] is True
    assert verified["ok"] is False  # versi dataset tidak ada, artefak tidak bisa diverifikasi
    manifest["metrics"]["accuracy"] = 0.5
    tampered = research_repro.verify_manifest(record)
    assert tampered["checks"][0]["ok"] is False
    comparison = research_repro.compare_metrics({"accuracy": 0.9, "label": "x"}, {"accuracy": 0.91})
    assert comparison == [{"metric": "accuracy", "original": 0.9, "replay": 0.91, "delta": 0.01}]


def _upload(client: TestClient) -> str:
    res = client.post("/datasets", files={"file": ("uji_fase3.csv", io.BytesIO(_csv_bytes()), "text/csv")})
    assert res.status_code == 200, res.text
    return res.json()["id"]


def test_api_lineage_versions_reproducibility_and_claims(tmp_env):
    myth_store.ensure_myth_schema()
    client = TestClient(main.app)
    ds_id = _upload(client)
    try:
        detail = client.get(f"/datasets/{ds_id}")
        assert detail.status_code == 200
        assert detail.json()["dataset_version"]["version_number"] == 1

        lineage = client.get(f"/datasets/{ds_id}/lineage")
        assert lineage.status_code == 200, lineage.text
        body = lineage.json()
        assert body["current_version"]["version_number"] == 1
        assert any(e["event_type"] == "upload" for e in body["events"])

        ml = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "puas", "task": "classification", "test_size": 0.25, "random_state": 42,
        })
        assert ml.status_code == 200, ml.text
        ml_body = ml.json()
        repro = ml_body["reproducibility"]
        assert repro["manifest_id"]
        assert repro["manifest_sha256"]
        assert ml_body["dataset_version"]["version_number"] == 1

        latest = client.get(f"/datasets/{ds_id}/automl/latest").json()
        assert latest["reproducibility"]["manifest_id"] == repro["manifest_id"]

        manifest_id = repro["manifest_id"]
        listed = client.get(f"/research/manifests?dataset_id={ds_id}&run_type=automl")
        assert listed.status_code == 200
        assert any(m["id"] == manifest_id for m in listed.json()["manifests"])
        detail_m = client.get(f"/research/manifests/{manifest_id}")
        assert detail_m.status_code == 200
        assert "Manifest Reproduksibilitas" in detail_m.json()["markdown"]
        assert detail_m.json()["manifest"]["config"]["api_key"] if "api_key" in detail_m.json()["manifest"]["config"] else True

        verify = client.post(f"/research/manifests/{manifest_id}/verify")
        assert verify.status_code == 200, verify.text
        v_body = verify.json()
        assert v_body["ok"] is True, v_body
        assert all(c["ok"] for c in v_body["checks"])

        replay = client.post(f"/research/manifests/{manifest_id}/replay")
        assert replay.status_code == 200, replay.text
        r_body = replay.json()
        assert r_body["all_metrics_match"] is True, r_body
        assert r_body["comparison"]
        assert r_body["replay_manifest"]["manifest_id"]

        ref = client.post(f"/datasets/{ds_id}/refinery", json={"use_ai": False})
        assert ref.status_code == 200, ref.text
        ref_body = ref.json()
        assert ref_body["reproducibility"]["manifest_id"]
        ref_manifest_id = ref_body["reproducibility"]["manifest_id"]
        assert ref_body["dataset_version"]["version_number"] >= 2

        ref_verify = client.post(f"/research/manifests/{ref_manifest_id}/verify").json()
        assert ref_verify["ok"] is True, ref_verify
        ref_replay = client.post(f"/research/manifests/{ref_manifest_id}/replay")
        assert ref_replay.status_code == 200, ref_replay.text
        assert ref_replay.json()["all_metrics_match"] is True, ref_replay.json()

        report = client.post(f"/datasets/{ds_id}/reports", json={
            "title": "Laporan Fase 3",
            "markdown": "## Ringkasan\n\nDataset memiliki 60 baris dan 4 kolom dengan kualitas layanan yang baik.\n",
        })
        assert report.status_code == 200, report.text
        report_id = report.json()["id"]
        claim_res = client.post("/research/verify", json={
            "text": "Kualitas layanan meningkatkan kepuasan pelanggan [Analisis Korelasi Layanan, hlm. 1].",
        })
        assert claim_res.status_code == 200, claim_res.text
        assert "claims" in claim_res.json()
        assert "claim_summary" in claim_res.json()

        stored_claims = client.get("/research/claims?source_type=report&source_id=" + str(report_id))
        assert stored_claims.status_code == 200
        assert any(c["source_type"] == "report" for c in stored_claims.json()["claims"])

        versions = client.get(f"/datasets/{ds_id}/versions").json()["versions"]
        first_version = next(v for v in versions if v["version_number"] == 1)
        restored = client.post(f"/datasets/{ds_id}/versions/{first_version['id']}/restore")
        assert restored.status_code == 200, restored.text
        restore_body = restored.json()
        assert restore_body["restored"] is True
        assert restore_body["current_version"]["sha256"] == first_version["sha256"]

        final_lineage = client.get(f"/datasets/{ds_id}/lineage").json()
        event_types = [e["event_type"] for e in final_lineage["events"]]
        assert "automl" in event_types
        assert "refinery" in event_types
        assert "report" in event_types
        assert "restore" in event_types
        assert len(final_lineage["versions"]) >= 3

        client.delete(f"/reports/{report_id}")
    finally:
        deleted = client.delete(f"/datasets/{ds_id}")
        assert deleted.status_code == 200
