from __future__ import annotations

import io
import multiprocessing
import time

from fastapi.testclient import TestClient

import main
import myth_store
from config import get_settings
from schemas import ToolResult
from tool_executor import ToolRegistry


def _clear_settings_cache() -> None:
    get_settings.cache_clear()


def test_internal_token_protects_api_but_not_health(monkeypatch):
    monkeypatch.setenv("INTERNAL_API_TOKEN", "token-uji-phase1")
    _clear_settings_cache()
    monkeypatch.setattr(main, "list_all_models", lambda: [{"provider": "9router", "id": "oc/deepseek-v4.1-flash-free"}])
    client = TestClient(main.app)
    try:
        assert client.get("/models").status_code == 401
        assert client.get("/models", headers={"X-Internal-Token": "salah"}).status_code == 401
        assert client.get("/models", headers={"X-Internal-Token": "token-uji-phase1"}).status_code == 200
        assert client.get("/health").status_code == 200
        # OPTIONS tidak ditolak karena token internal (405 berarti sampai ke routing).
        assert client.options("/models").status_code in (200, 204, 405)
    finally:
        _clear_settings_cache()


def test_upload_streams_and_enforces_size_limit(tmp_env, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    _clear_settings_cache()
    monkeypatch.setattr(myth_store, "DATA_DIR", tmp_env / "datasets")
    client = TestClient(main.app)

    large = io.BytesIO(b"a" * (1024 * 1024 + 1))
    res = client.post("/datasets", files={"file": ("besar.csv", large, "text/csv")})
    assert res.status_code == 413, res.text

    small = io.BytesIO(b"kolom,nilai\na,1\nb,2\n")
    res = client.post("/datasets", files={"file": ("kecil.csv", small, "text/csv")})
    assert res.status_code == 200, res.text
    assert res.json()["rows"] == 2
    dataset_dir = tmp_env / "datasets"
    assert not any(path.name.startswith(".upload-") for path in dataset_dir.iterdir())
    _clear_settings_cache()


def test_upload_validates_magic_not_only_extension(tmp_env, monkeypatch):
    monkeypatch.setattr(myth_store, "DATA_DIR", tmp_env / "datasets")
    client = TestClient(main.app)

    res = client.post("/datasets", files={"file": ("biner.txt", io.BytesIO(b"teks\x00lain"), "text/plain")})
    assert res.status_code == 400, res.text
    assert "byte biner" in res.json()["detail"]

    res = client.post("/datasets", files={"file": ("palsu.xlsx", io.BytesIO(b"bukan-xlsx"), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert res.status_code == 400, res.text
    assert "ZIP/Office" in res.json()["detail"]
    _clear_settings_cache()


def test_json_body_size_limit(tmp_env):
    client = TestClient(main.app)
    res = client.post("/chat", json={"message": "x" * (3 * 1024 * 1024), "provider": "9router", "model": "oc/deepseek-v4.1-flash-free"})
    assert res.status_code == 413, res.text
    _clear_settings_cache()


def test_fork_tool_timeout_kills_worker():
    registry = ToolRegistry(get_settings())
    active_before = set(multiprocessing.active_children())

    def hang(**kwargs):
        while True:
            pass

    registry.register("read_file", hang, isolation="fork")
    started = time.monotonic()
    res = registry.execute("read_file", {"path": "a.txt"}, timeout=0.2)
    elapsed = time.monotonic() - started

    assert not res.ok
    assert res.error_type == "timeout"
    assert elapsed < 1.0, f"Worker timeout harus cepat, tetapi butuh {elapsed:.2f}s"
    assert set(multiprocessing.active_children()) <= active_before


def test_fork_tool_success_and_failure_types():
    registry = ToolRegistry(get_settings())

    def success_tool(**kwargs):
        return ToolResult.success({"received": kwargs}, metadata={"uji": True})

    registry.register("list_files", success_tool, isolation="fork")
    res = registry.execute("list_files", {"subdir": "."}, timeout=5)
    assert res.ok
    assert res.data["received"]["subdir"] == "."
    assert res.metadata["uji"] is True

    registry.register("read_file", lambda **kwargs: "bukan ToolResult", isolation="fork")
    res = registry.execute("read_file", {"path": "a.txt"}, timeout=5)
    assert not res.ok
    assert res.error_type == "internal_error"
