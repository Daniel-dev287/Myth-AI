from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings
from datalab import config
from datalab import storage


@pytest.fixture(autouse=True)
def default_api_env(monkeypatch):
    """Nilai default yang stabil untuk test; token internal diuji terpisah."""
    monkeypatch.setenv("INTERNAL_API_TOKEN", "")
    monkeypatch.setenv("MAX_UPLOAD_MB", "100")
    monkeypatch.setenv("MAX_JSON_BODY_BYTES", str(2 * 1024 * 1024))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "SANDBOX_TIMEOUT", 30)
    monkeypatch.setattr(config, "SANDBOX_MEMORY_MB", 2048)
    monkeypatch.setattr(config, "MAX_ANALYSIS_STEPS", 3)
    config.ensure_dirs()
    storage.init_db()
    yield tmp_path


@pytest.fixture
def small_dataset(tmp_env):
    from datalab import data_utils

    csv = (
        "order_id,tanggal,kategori,jumlah,harga,total,rating,ulasan\n"
        "A1,2025-01-05,Elektronik,2,100000,200000,5,Barang bagus dan cepat sampai\n"
        "A2,2025-01-12,Fashion,1,80000,80000,4,Sesuai deskripsi packing rapi\n"
        "A3,2025-02-03,Elektronik,3,100000,300000,5,Pelayanan ramah dan respon cepat\n"
        "A4,2025-02-10,Makanan,5,20000,100000,3,Pengiriman agak lama\n"
        "A5,2025-03-01,Fashion,2,80000,160000,,Barang rusak saat diterima\n"
        "A6,2025-03-15,Makanan,4,20000,80000,4,Harga worth it akan beli lagi\n"
        "A7,2025-03-20,Elektronik,1,100000,100000,4,Produk original dan berfungsi baik\n"
        "A8,2025-04-02,Fashion,3,80000,240000,5,Kualitas bagus dan pengiriman cepat\n"
    )
    return data_utils.ingest_bytes("contoh.csv", csv.encode("utf-8"))
