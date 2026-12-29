from __future__ import annotations

import io
import random
from types import SimpleNamespace

from fastapi.testclient import TestClient

import main
import myth_store


def _csv_bytes(rows: int = 60) -> bytes:
    rnd = random.Random(7)
    lines = ["kota,umur,belanja,puas"]
    cities = ["Bandung", "Jakarta", "Surabaya"]
    for i in range(rows):
        age = 20 + rnd.randint(0, 40)
        spend = 50000 + age * 2500 + rnd.randint(-10000, 10000)
        line = f"{cities[i % 3]},{age},{spend},Ya" if spend > 140000 else f"{cities[i % 3]},{age},{spend},Tidak"
        lines.append(line)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _upload(client: TestClient, name: str = "uji_fase2.csv") -> str:
    res = client.post("/datasets", files={"file": (name, io.BytesIO(_csv_bytes()), "text/csv")})
    assert res.status_code == 200, res.text
    return res.json()["id"]


def test_charts_automl_refinery_report_flow(tmp_env):
    client = TestClient(main.app)
    ds_id = _upload(client)
    try:
        charts = client.post(f"/datasets/{ds_id}/charts", json={"theme": "light"})
        assert charts.status_code == 200, charts.text
        body = charts.json()
        assert body["theme"] == "light"
        assert body["charts"], "harus ada minimal satu grafik otomatis"
        assert body["charts"][0]["title"] and body["charts"][0]["caption"]

        ml = client.post(f"/datasets/{ds_id}/automl", json={
            "target": "puas", "task": "classification", "test_size": 0.25, "random_state": 42,
        })
        assert ml.status_code == 200, ml.text
        ml_body = ml.json()
        assert ml_body["task"] == "classification"
        assert ml_body["target"] == "puas"
        assert ml_body["best_model"]
        card = ml_body["model_card"]
        assert card["best_model"] == ml_body["best_model"]
        assert card["narrative"]
        assert "metrics" in card and card["metrics"]
        latest = client.get(f"/datasets/{ds_id}/automl/latest")
        assert latest.status_code == 200
        assert latest.json()["result"]["best_model"] == ml_body["best_model"]

        bad = client.post(f"/datasets/{ds_id}/automl", json={"target": "tidak_ada"})
        assert bad.status_code == 400

        ref = client.post(f"/datasets/{ds_id}/refinery", json={"use_ai": False})
        assert ref.status_code == 200, ref.text
        ref_body = ref.json()
        assert ref_body["target"]
        assert ref_body["cleaning"]["rows_original"] >= 60
        assert ref_body["importance"]["features"]
        assert ref_body["cleaned_csv"]
        assert client.get(f"/datasets/{ds_id}/refinery/latest").status_code == 200

        report = client.post(f"/datasets/{ds_id}/reports", json={
            "title": "Laporan Uji Fase 2",
            "markdown": "## Ringkasan Eksekutif\n\nDataset memiliki 60 baris dan 4 kolom. Nilai rata-rata umur adalah 1000.\n\n"
                        "## Temuan Utama\n\n- Kota Bandung, Jakarta, dan Surabaya tercatat pada data.\n",
        })
        assert report.status_code == 200, report.text
        rep = report.json()
        assert rep["id"]
        assert rep["docx_path"] and rep["pdf_path"] and rep["md_path"]
        assert rep["figures"], "figurasi otomatis dari refinery/automl harus dilampirkan"
        assert rep["verification"]["total"] >= 1
        assert "1000" in rep["verification"]["unsupported"]

        listing = client.get(f"/reports?dataset_id={ds_id}")
        assert listing.status_code == 200
        assert any(item["id"] == rep["id"] for item in listing.json()["reports"])
        detail = client.get(f"/reports/{rep['id']}")
        assert detail.status_code == 200
        assert detail.json()["verification"]["level"] in ("tinggi", "sedang", "perlu ditinjau")
        for fmt in ("pdf", "docx", "md"):
            dl = client.get(f"/reports/{rep['id']}/download?fmt={fmt}")
            assert dl.status_code == 200, dl.text
            assert len(dl.content) > 200

        empty = client.post(f"/datasets/{ds_id}/reports", json={"title": "x", "markdown": "pendek"})
        assert empty.status_code == 400

        deleted = client.delete(f"/reports/{rep['id']}")
        assert deleted.status_code == 200
        assert client.get(f"/reports/{rep['id']}").status_code == 404
    finally:
        client.delete(f"/datasets/{ds_id}")


def test_sandbox_endpoint(tmp_env):
    client = TestClient(main.app)
    ds_id = _upload(client)
    try:
        res = client.post(f"/datasets/{ds_id}/sandbox", json={
            "code": "print('baris', len(df))\nprint(df['umur'].mean().round(2))",
        })
        if res.status_code == 503:
            return
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert "baris 60" in body["stdout"]
    finally:
        client.delete(f"/datasets/{ds_id}")


def test_conversations_crud_and_persistence(monkeypatch):
    client = TestClient(main.app)
    created = client.post("/conversations", json={"title": "Uji percakapan"})
    assert created.status_code == 200, created.text
    cid = created.json()["id"]
    try:
        renamed = client.patch(f"/conversations/{cid}", json={"title": "Judul baru"})
        assert renamed.status_code == 200, renamed.text
        assert renamed.json()["title"] == "Judul baru"
        assert client.patch(f"/conversations/{cid}", json={"title": "   "}).status_code == 400
        assert client.patch("/conversations/99999999", json={"title": "X"}).status_code == 404

        monkeypatch.setattr(main, "get_provider", lambda name, settings=None: SimpleNamespace(name=name))

        def fake_run_turn(messages, user_input, **kwargs):
            messages.append({"role": "user", "content": user_input})
            messages.append({"role": "assistant", "content": "Balasan tersimpan"})
            task = SimpleNamespace(status="succeeded", tool_calls=[], artifacts=[], sources=[], errors=[], warnings=[])
            return SimpleNamespace(final_content="Balasan tersimpan", events=[], task=task)

        monkeypatch.setattr(main, "run_turn", fake_run_turn)
        res = client.post("/chat", json={
            "message": "Halo dengan riwayat", "provider": "9router", "model": "oc/deepseek-v4.1-flash-free", "conversation_id": cid,
        })
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["conversation_id"] == cid
        assert body["verification"]["level"] in ("tinggi", "sedang", "perlu ditinjau")
        detail = client.get(f"/conversations/{cid}/messages")
        assert detail.status_code == 200
        msgs = detail.json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[0]["content"] == "Halo dengan riwayat"
        assert msgs[1]["content"] == "Balasan tersimpan"
        assert msgs[1]["metadata"]["verification"]["level"]
        listed = client.get("/conversations").json()["conversations"]
        assert any(c["id"] == cid for c in listed)
    finally:
        client.delete(f"/conversations/{cid}")
    assert myth_store.get_conversation(cid) is None


def test_artifact_endpoint_blocks_traversal(tmp_env):
    client = TestClient(main.app)
    res = client.get("/artifacts/../main.py")
    assert res.status_code == 404
