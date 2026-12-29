from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import journal_rag
import main
import providers
from journal_rag import JournalStore


def _fake_embed(texts):
    dim = 16
    out = []
    for text in texts:
        vec = [0.0] * dim
        for token in text.lower().split():
            vec[hash(token) % dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        out.append([v / norm for v in vec])
    return out


def test_provider_registry_and_normalization():
    assert providers.get_provider("9router").name == "9router"
    assert providers.get_provider("openrouter").name == "openrouter"
    assert providers.get_provider("").name == "9router"
    with pytest.raises(ValueError):
        providers.get_provider("ollama")
    with pytest.raises(ValueError):
        providers.get_provider("unknown")
    calls = providers._normalize_tool_calls([
        {"id": "1", "function": {"name": "plot_data", "arguments": '{"x": 1}'}},
        SimpleNamespace(id="2", function=SimpleNamespace(name="analyze_data", arguments={"path": "a.csv"})),
    ])
    assert calls[0]["function"]["arguments"] == {"x": 1}
    assert calls[1]["function"]["name"] == "analyze_data"
    messages = providers.OpenAICompatProvider._to_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "list_files", "arguments": {"subdir": "."}}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "tool_name": "list_files", "content": "ok"},
    ])
    assert isinstance(messages[0]["tool_calls"][0]["function"]["arguments"], str)
    assert "tool_name" not in messages[1]


def test_journal_rag_index_search_citation_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_rag, "embed_texts", _fake_embed)
    source = tmp_path / "jurnal_korelasi.txt"
    source.write_text(
        "Penelitian ini menganalisis korelasi antara kualitas layanan dan kepuasan pelanggan. "
        "Metode regresi linear digunakan untuk menguji pengaruh variabel bebas terhadap variabel terikat.",
        encoding="utf-8",
    )
    store = JournalStore(base_dir=tmp_path / "journals", collection_name="test_journal_chunks")
    record = store.index_file(source, title="Analisis Korelasi Layanan", authors="Budi Santoso", year="2025")
    assert record["pages"] == 1
    assert record["chunks"] >= 1
    assert len(store.list_documents()) == 1

    results = store.search("korelasi kualitas layanan kepuasan pelanggan", top_k=3)
    assert results
    top = results[0]
    assert top["title"] == "Analisis Korelasi Layanan"
    assert top["authors"] == "Budi Santoso"
    assert top["year"] == "2025"
    assert top["page"] == 1
    assert "hlm. 1" in top["citation"]
    assert "korelasi" in top["snippet"].lower()

    assert store.delete_document(record["doc_id"]) is True
    assert store.list_documents() == []
    assert store.search("korelasi", top_k=3) == []


def test_api_health_and_models(monkeypatch):
    monkeypatch.setattr(main, "list_all_models", lambda: [{"provider": "9router", "id": "oc/deepseek-v4.1-flash-free"}])
    client = TestClient(main.app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "9router" in body["providers"]
    assert "ollama" not in body["providers"]
    assert "ollama_host" not in body
    res = client.get("/models")
    assert res.status_code == 200
    assert res.json()["models"][0]["id"] == "oc/deepseek-v4.1-flash-free"


def test_api_dataset_upload_profile_and_delete(monkeypatch):
    client = TestClient(main.app)
    csv = b"kota,penjualan\nBandung,100\nJakarta,200\nBandung,150\n"
    res = client.post("/datasets", files={"file": ("uji_myth.csv", io.BytesIO(csv), "text/csv")})
    assert res.status_code == 200, res.text
    ds = res.json()
    ds_id = ds["id"]
    assert ds["rows"] == 3
    assert ds["cols"] == 2
    try:
        detail = client.get(f"/datasets/{ds_id}")
        assert detail.status_code == 200
        assert detail.json()["columns"] == ["kota", "penjualan"]
        assert len(detail.json()["preview"]) == 3
        listed = client.get("/datasets").json()["datasets"]
        assert any(d["id"] == ds_id for d in listed)
    finally:
        deleted = client.delete(f"/datasets/{ds_id}")
        assert deleted.status_code == 200


def test_api_chat_rejects_removed_ollama_provider():
    client = TestClient(main.app)
    res = client.post("/chat", json={"message": "Halo", "provider": "ollama", "model": "qwen3.5:4b"})
    assert res.status_code == 400
    assert "Provider tidak dikenal" in res.json()["detail"]


def test_api_chat_delegates_to_orchestrator(monkeypatch):
    captured = {}

    class FakeProvider:
        name = "9router"

    def fake_get_provider(name, settings=None):
        captured["provider"] = name
        return FakeProvider()

    def fake_run_turn(messages, user_input, **kwargs):
        captured["user_input"] = user_input
        captured["client"] = kwargs.get("client")
        task = SimpleNamespace(
            status="succeeded", tool_calls=[], artifacts=[], sources=[], errors=[], warnings=[]
        )
        return SimpleNamespace(final_content="Jawaban uji", events=[{"type": "done"}], task=task)

    monkeypatch.setattr(main, "get_provider", fake_get_provider)
    monkeypatch.setattr(main, "run_turn", fake_run_turn)
    client = TestClient(main.app)
    res = client.post("/chat", json={"message": "Halo Myth", "provider": "9router", "model": "oc/deepseek-v4.1-flash-free"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["content"] == "Jawaban uji"
    assert body["provider"] == "9router"
    assert captured["provider"] == "9router"
    assert captured["user_input"] == "Halo Myth"
    assert captured["client"].name == "9router"
