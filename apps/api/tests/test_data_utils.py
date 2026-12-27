from __future__ import annotations

import io

import pandas as pd
import pytest

from datalab import config
from datalab import data_utils
from datalab import storage


def test_read_csv_semicolon_and_latin1(tmp_env):
    raw = "nama;nilai;catatan\nAndi;10;café\nBudi;20;baik\n".encode("latin-1")
    df = data_utils._read_csv_bytes(raw)
    assert list(df.columns) == ["nama", "nilai", "catatan"]
    assert df.shape == (2, 3)
    assert df.loc[0, "nilai"] == 10


def test_read_csv_tab(tmp_env):
    df = data_utils._read_csv_bytes(b"a\tb\n1\t2\n3\t4\n")
    assert list(df.columns) == ["a", "b"]
    assert df["b"].sum() == 6


def test_ingest_bytes_idempotent_and_storage(tmp_env):
    raw = "x,y\n1,2\n3,4\n".encode()
    ds1 = data_utils.ingest_bytes("data.csv", raw)
    ds2 = data_utils.ingest_bytes("data.csv", raw)
    assert ds1["id"] == ds2["id"]
    assert len(storage.list_datasets()) == 1
    assert ds1["rows"] == 2 and ds1["cols"] == 2
    assert config.abs_path(ds1["path"]).exists()
    assert ds1["profile"]["n_rows"] == 2


def test_ingest_excel(tmp_env):
    buf = io.BytesIO()
    pd.DataFrame({"kota": ["Jakarta", "Bandung"], "omzet": [100, 200]}).to_excel(buf, index=False, engine="openpyxl")
    ds = data_utils.ingest_bytes("penjualan.xlsx", buf.getvalue())
    df = data_utils.load_dataset_frame(ds)
    assert list(df.columns) == ["kota", "omzet"]
    assert df["omzet"].sum() == 300


def test_ingest_rejects_unknown_format(tmp_env):
    with pytest.raises(ValueError):
        data_utils.ingest_bytes("data.pdf", b"%PDF-1.4")
    with pytest.raises(ValueError):
        data_utils.ingest_bytes("kosong.csv", b"")


def test_summary_and_profile(tmp_env):
    df = pd.DataFrame({
        "tanggal": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
        "kategori": ["A", "A", "B", "B"],
        "harga": [100.0, 200.0, None, 400.0],
        "tetap": [1, 1, 1, 1],
        "ulasan": ["barang bagus dan cepat sampai", "pengiriman lama sekali", "sesuai deskripsi", "harga worth it"],
    })
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    summary = data_utils.summarize_dataframe(df)
    assert "Jumlah baris: 5" in summary
    assert "harga" in summary
    assert "Korelasi" in summary or "kualitas" in summary.lower()
    profile = data_utils.profile_dataframe(df)
    assert profile["n_rows"] == 5 and profile["n_cols"] == 5
    assert profile["duplicate_rows"] == 1
    assert profile["types"]["datetime"] == ["tanggal"]
    assert "kategori" in profile["types"]["categorical"]
    kinds = {c["name"]: c["kind"] for c in profile["columns"]}
    assert kinds["harga"] == "numeric"
    issues = " ".join(profile["quality_issues"])
    assert "duplikat" in issues
    assert "konstan" in issues


def test_summarize_truncates_large(tmp_env):
    df = pd.DataFrame({f"kolom_{i}": range(50) for i in range(80)})
    summary = data_utils.summarize_dataframe(df, max_cols=20, max_chars=2500)
    assert len(summary) <= 2700
    assert "kolom lain tidak ditampilkan" in summary


def test_detect_column_types():
    df = pd.DataFrame({
        "a": [1, 2, 3], "b": ["x", "y", "x"], "c": ["2025-01-01", "2025-01-02", "2025-01-03"],
        "d": ["teks panjang sekali " * 5, "teks lain yang juga panjang " * 5, "kalimat berbeda lagi " * 5],
        "e": [True, False, True],
    })
    types = data_utils.detect_column_types(df)
    assert types["numeric"] == ["a"]
    assert "b" in types["categorical"]
    assert types["datetime"] == ["c"]
    assert "d" in types["text"]
    assert types["boolean"] == ["e"]
