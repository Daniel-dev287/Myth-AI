from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from docx import Document

from datalab import config
from datalab import report


SAMPLE_MD = """# Judul yang Tidak Perlu

## Ringkasan Eksekutif
Dataset berisi **8 transaksi** dengan total `Rp 1.080.000`. Poin penting:
- Kategori **Elektronik** terbesar.
- Korelasi x dan y kuat.

## Temuan Utama
| Kategori | Total | Jumlah |
|---|---:|---:|
| Elektronik | 600.000 | 3 |
| Fashion | 480.000 | 3 |

1. Temuan pertama.
2. Temuan kedua dengan *penekanan* dan [tautan](https://example.com).

> Catatan: angka dalam rupiah.

```python
total = df["total"].sum()
print(total)
```

### Sub-bagian
Paragraf penutup.
"""


def _make_fig(tmp_path):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([1, 2, 3], [1, 4, 9])
    ax.set_title("Uji Grafik")
    path = tmp_path / "fig.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def test_prepare_markdown():
    raw = "# Judul\n\n```analysis\nprint(1)\n```\nTeks ![](a.png) dan ![alt](b.png)."
    out = report.prepare_markdown(raw)
    assert "Judul" not in out.split("\n")[0]
    assert "```analysis" not in out
    assert "![" not in out
    assert "*[alt]*" in out


def test_build_report_docx_pdf(tmp_env):
    fig_path = _make_fig(tmp_env)
    result = report.build_report(
        markdown_text=SAMPLE_MD, title="Laporan Uji", dataset_name="contoh.csv",
        figures=[{"path": str(fig_path), "caption": "Grafik uji"}], dataset_id="ds-rep", model="model-uji",
    )
    assert result["warnings"] == []
    docx_path = config.abs_path(result["docx_path"])
    pdf_path = config.abs_path(result["pdf_path"])
    md_path = config.abs_path(result["md_path"])
    assert docx_path.exists() and docx_path.stat().st_size > 5000
    assert pdf_path.exists() and pdf_path.read_bytes()[:5] == b"%PDF-"
    assert pdf_path.stat().st_size > 2000
    assert "Laporan Uji" in md_path.read_text(encoding="utf-8")

    doc = Document(str(docx_path))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Laporan Uji" in text
    assert "Ringkasan Eksekutif" in text
    assert "Temuan Utama" in text
    assert "Dataset berisi 8 transaksi" in text
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert [c.text for c in table.rows[0].cells] == ["Kategori", "Total", "Jumlah"]
    assert table.rows[1].cells[1].text == "600.000"
    assert len(doc.inline_shapes) == 1
    assert "Gambar 1. Grafik uji" in text


def test_render_html_contains_sections(tmp_env):
    fig_path = _make_fig(tmp_env)
    html = report.render_html("## Bagian\nIsi **tebal**.\n\n| a | b |\n|---|---|\n| 1 | 2 |",
                              "Judul <Aman>", ["Dataset: x"], [{"path": str(fig_path), "caption": "Cap"}])
    assert "<h2>Bagian</h2>" in html
    assert "Judul &lt;Aman&gt;" in html
    assert "<table>" in html and "<strong>tebal</strong>" in html
    assert fig_path.as_uri() in html
    assert "Lampiran Grafik" in html


def test_build_report_rejects_short_text(tmp_env):
    with pytest.raises(ValueError):
        report.build_report(markdown_text="pendek", title="X", dataset_name="x", figures=[])
