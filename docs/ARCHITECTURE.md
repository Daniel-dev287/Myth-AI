# Arsitektur Myth AI

Dokumen ini menjelaskan pembagian lapisan, modul utama, dan alur data Myth AI agar perubahan berikutnya tetap terarah. Cara memasang dan menjalankan ada di [INSTALL.md](INSTALL.md).

## Gambaran Besar

```text
Browser (LAN)
   │  HTTP /api/...  (cookie sesi myth_session)
   ▼
Next.js web (apps/web) ── BFF proxy + auth + rate limit
   │  HTTP 127.0.0.1:8000  (header X-Internal-Token)
   ▼
FastAPI api (apps/api)
   ├── main.py            app factory: lifespan, CORS, middleware token & batas body, include_router
   ├── routers/           lapisan HTTP per domain (validasi request, status code, bentuk respons)
   ├── orchestrator/      orkestrasi chat/tool (dipanggil facade run_turn.py)
   ├── datalab/           analisis data, Auto-ML, Olah Data, grafik, laporan, sandbox
   ├── research/          lineage, verifikasi klaim, reproducibility
   ├── tool_executor.py   registry tool + validasi JSON Schema + timeout proses
   ├── providers.py       9Router (default UI), OpenRouter (opsional)
   └── myth_store.py / db_tools.py   persistensi MySQL
   │
   ├── MySQL (127.0.0.1:3307)      data aplikasi & metadata
   ├── Chroma lokal + journals/    indeks RAG jurnal
   ├── data/, artifacts/, reports/ file runtime
   └── 9Router (127.0.0.1:20128)   LLM untuk chat & fitur AI opsional
```

Semua fitur AI hanya memakai **9Router**. Embedding RAG memakai hashing/leksikal lokal (`embeddings.py`) sehingga tidak butuh Ollama atau service vector DB terpisah — sesuai batasan laptop 8 GB RAM. Verifikasi memakai pytest/TestClient, E2E browser Playwright dengan Chrome sistem, dan smoke test Chrome opsional.

## Lapisan Web (`apps/web`)

- **UI** (`src/app`, `src/components`): halaman utama dengan tab Myth Chat, Data Lab, Second Brain/Jurnal, Laporan, dan Pengaturan. Bahasa Indonesia, dark mode, responsif.
- **Data Lab** (`src/components/DataLab.tsx` + `src/components/datalab/`): `DataLab.tsx` adalah container tipis untuk pilih/unggah/hapus dataset, deep link `?sub=`, dan koordinasi lineage. State + aksi ada di `useDataLab.ts`; helper murni di `helpers.ts`/`reportDraft.ts`; tampilan per tab di `RingkasanTab`, `GrafikTab`, `AutoMlTab`, `RefineryTab`, `SandboxTab`, `ReportTab`, serta `ConfusionMatrixTable`. `SettingsPanel` memuat `/health`, `/models`, `/settings` secara terpisah sehingga preferensi tetap bisa disimpan saat 9Router mati.
- **BFF / API proxy** (`src/app/api/[...path]/route.ts`): satu-satunya jalur browser ke FastAPI.
  - Memeriksa cookie sesi `myth_session` (HMAC-SHA256, `src/lib/auth.ts`) kecuali `/api/health`.
  - Memeriksa `Origin`/`Referer` untuk request mutasi.
  - Menerapkan rate limit per IP (`src/lib/rate-limit.ts`) untuk login, chat, upload, aksi, dan global.
  - Membatasi ukuran body (JSON 2 MB; upload mengikuti `MAX_UPLOAD_MB` + margin) sebelum meneruskan ke API.
  - Menambahkan `X-Internal-Token` dari env; browser tidak pernah tahu token internal.
- **Route auth** (`src/app/api/auth/{login,logout,me}`): login password admin tunggal, set/hapus cookie, cek sesi.

## Lapisan API (`apps/api`)

### App factory & middleware

`main.py` hanya menyusun aplikasi:

1. `lifespan` menyiapkan direktori runtime, schema MySQL (`db_tools`), dan schema Myth (`myth_store`).
2. CORS untuk origin lokal pengembangan.
3. Middleware HTTP:
   - menolak body terlalu besar (413) dengan pengecualian batas upload untuk `POST /datasets`, `POST /rag/journals`, dan `POST */automl/evaluate`;
   - mewajibkan `X-Internal-Token` (401) untuk semua endpoint kecuali `/health`;
   - meloloskan preflight `OPTIONS`.
4. `include_router` untuk seluruh router domain.

`main.py` juga mengimpor ulang `PROVIDERS`, `get_provider`, `list_all_models`, dan `run_turn` agar wiring provider tunggal tetap kompatibel dengan pemanggil lama dan target monkeypatch di tes.

### Router per domain (`routers/`)

Router hanya menangani hal HTTP: parsing request (model di `routers/models.py`), pemanggilan logika bisnis, pemetaan error ke status code, dan bentuk respons. Logika berat tidak ditaruh di router.

| Router | Tanggung jawab |
|---|---|
| `settings.py` | `/health`, `/models`, `/settings`, `/artifacts/{path}` (aman dari path traversal) |
| `datasets.py` | Upload/list/detail/hapus dataset, `/datasets/{id}/charts` |
| `analysis.py` | `/datasets/{id}/health`, `/analysis`, `/analysis/preview`, `/health/fix` |
| `automl.py` | Rekomendasi, pelatihan Auto-ML, hasil terakhir, evaluasi data tambahan |
| `refinery.py` | Olah Data (`/refinery`) + hasil terakhir |
| `reports.py` | Buat/daftar/detail/hapus laporan + unduh PDF/DOCX/MD |
| `lineage.py` | Versi dataset, restore, lineage |
| `research.py` | Verifikasi klaim, klaim-bukti, manifest reproducibility + replay |
| `rag.py` | Jurnal, bukti (evidence), pencarian |
| `second_brain.py` | `/chat`, CRUD percakapan & riwayat pesan |
| `sandbox.py` | Eksekusi Python sandbox per dataset |

Helper lintas router ada di `routers/common.py`: upload streaming aman + validasi magic number, pemuatan dataset, konversi error ramah, pencatatan lineage, manifest reproducibility, dan pemilihan figur laporan. Akses ke simbol runtime di `main.py` memakai `common.runtime_main()` (impor lambat) agar monkeypatch tes tetap bekerja.

### Orkestrasi chat (`run_turn.py` → `orchestrator/`)

`run_turn.py` adalah facade publik. Implementasinya dipecah ke paket `orchestrator/`:

- `tools.py` — kata kunci intent, normalisasi tool call, pemilihan tool dinamis (`_select_tool_names`).
- `context.py` — konversi pesan, kompaksi dan pembatasan konten tool, pemotongan konteks.
- `pipeline.py` — deteksi pipeline analisis sukses dan pencegah duplikasi.
- `core.py` — `run_turn`: loop LLM ↔ tool, guardrail, retry, pemakaian provider/registry.

`tool_executor.py` memvalidasi argumen tool terhadap `tools_schema.json`, mengeksekusi tool di worker proses terpisah lewat `tool_worker.py`, dan menghentikan worker beserta anak prosesnya saat melewati timeout. `agent.py` menyediakan entry point agent CLI; `main.py` memakainya lewat router.

### Data Lab (`datalab/`)

- `config.py` — direktori runtime (`DATA_DIR`, `ARTIFACTS_DIR`, `REPORTS_DIR`) dan pengaturan Data Lab.
- `data_utils.py` — ingest CSV/Excel, profil dataframe, pembacaan ulang.
- `data_health.py`, `dataset_analysis.py` — pemeriksaan kesehatan dan analisis pola ramah pemula (keunikan kolom, korelasi, masalah + saran, target/waktu, pratinjau transformasi).
- `analysis_tools.py` — facade publik untuk tool analisis; implementasi dipecah ke:
  - `profiling.py` (muat dataframe, profil kolom, `analyze_data`),
  - `querying.py` (filter/agregasi/ekspor, `query_data`),
  - `visualization.py` (`plot_data`, grafik matplotlib),
  - `statistics.py` (uji statistik inferensial),
  - `analysis_pipeline.py` (`analyze_pipeline`).
- `automl/` — paket Auto-ML dengan facade `datalab/automl/__init__.py`:
  - `data.py` (pembersihan, deteksi tugas, preprocessor, konteks AI),
  - `models.py` (registry algoritma, validasi pilihan, fit/predict),
  - `validation.py` (agregasi fold CV),
  - `evaluation.py` (evaluasi data tambahan),
  - `core.py` (`run_automl` dan inti pelatihan/pemilihan/evaluasi).
  - Pendukung: `problem_types.py`, `metrics.py`, `forecasting.py`, `diagnostics.py`, `ordinal.py`, `validation.py`.
- `refinery/` — paket Olah Data dengan facade `datalab/refinery/__init__.py`:
  - `transforms.py` (pembersihan, enrichment, deteksi teks),
  - `features.py` (tokenisasi/TF-IDF, target kandidat, feature importance),
  - `pipeline.py` (`run_refinery`, konteks AI).
- `charts.py`, `report.py` (DOCX/PDF/MD + verifikasi angka), `sandbox.py`/`sandbox_runner.py` (bubblewrap).

`analysis_tools.py`, `run_turn.py`, `datalab/automl`, dan `datalab/refinery` mempertahankan impor lama. Misalnya `from datalab import automl` dan `from analysis_tools import analyze_data` tetap valid. `get_settings` di-resolve lewat facade `analysis_tools` agar patch tes tetap berlaku.

### Research Intelligence (`research/`)

- `research/lineage.py` — versi dataset (upload, refinery, Auto-ML, perbaikan, laporan, restore) dan peristiwa lineage.
- `research/claims.py` + `verification.py` — verifikasi klaim/sitasi angka dan tautan bukti.
- `research/reproducibility.py` — manifest reproducible (hash, config tersanitasi, metrik), verifikasi integritas, dan replay deterministik Auto-ML/refinery.

### Infrastruktur data & file

- **MySQL** lewat `db_tools.py` (koneksi pool, schema percakapan/memori/pesan) dan `myth_store.py` (dataset, versi dataset, lineage, run ML/refinery, laporan, klaim, bukti, dokumen RAG, manifest, pengaturan). Tabel memakai prefix `myth_*` kecuali tabel percakapan lama.
- **Chroma/journal** lewat `journal_rag.py` + `embeddings.py`; file jurnal di `journals/`, indeks di `journals/.chroma`.
- **Tool & file**: `file_tools.py` (sandbox path), `document_tools.py`, `web_tools.py`, `memory_tools.py`, `rag_tools.py`, `myth_tools.py`.
- **Persistensi file runtime**: `data/` (dataset/CSV bersih/DB SQLite lama), `artifacts/` (grafik/model), `reports/` (PDF/DOCX/MD), `workspace/`, `journals/`.

### Alur request Data Lab (ringkas)

1. `POST /datasets` → streaming upload tervalidasi → `data_utils` ingest → simpan file + baris dataset + versi lineage awal.
2. `GET /datasets/{id}/analysis` → `dataset_analysis` (masalah, pola, target/waktu) → bisa dilanjutkan `POST /analysis/preview` (non-mutating) atau `POST /refinery` dengan `fixes`.
3. `POST /datasets/{id}/automl` → validasi parameter → `datalab.automl.run_automl` → simpan `myth_ml_runs` + artefak + manifest → catat lineage.
4. `POST /datasets/{id}/reports` → `datalab.report` → verifikasi klaim → simpan `myth_reports` + lineage; unduhan lewat `GET /reports/{id}/download`.
5. Replay: `POST /research/manifests/{id}/verify` memeriksa hash/integritas; `POST /research/manifests/{id}/replay` menjalankan ulang config tersimpan dan membandingkan metrik.

## Pengujian & CI

- **Backend**: pytest di `apps/api/tests/` (unit + integrasi API lewat `TestClient(main.app)`). Fixture `tmp_env` mengisolasi direktori data ke `tmp_path`; test tidak memanggil 9Router (provider di-monkeypatch).
- **E2E API**: `tests/test_e2e_api.py` menjalankan upload → analisis/pratinjau → refinery dengan fixes → Auto-ML → laporan + unduh → versi/lineage → restore.
- **Frontend**: TypeScript (`tsc --noEmit`), ESLint (`--max-warnings=0`), dan build produksi Next.js.
- **E2E browser**: Playwright di `apps/web/e2e/` memakai Chrome sistem terhadap stack berjalan: `auth.spec.ts` (login/logout/sesi), `datalab.spec.ts` (unggah → Olah Data + pratinjau → Auto-ML tanpa AI → laporan + unduh → lineage → hapus), `panels.spec.ts` (Laporan, Second Brain, mobile), dan `settings.spec.ts` (simpan/restore preferensi + simulasi `/models` gagal). Tes menandai artefak dengan prefix `e2e-myth-` dan membersihkannya; rate limit dipisahkan per spec lewat header `X-Forwarded-For` khusus tes.
- **CI lokal**: `scripts/ci.sh` menjalankan semua pemeriksaan di atas; `--e2e` menambahkan Playwright terhadap stack berjalan; `--docker` menambah build image. Smoke test UI opsional tetap tersedia via `scripts/smoke_ui.sh`.

## Menambah Endpoint Baru

1. Tambahkan model request Pydantic di `routers/models.py` bila perlu.
2. Tambahkan route ke router domain yang sesuai di `routers/` (atau router baru lalu daftarkan `include_router` di `main.py`). Jaga agar router hanya mengurus HTTP.
3. Taruh logika bisnis di modul domain (`datalab/`, `research/`, dll.) dan pakai helper `routers/common.py` untuk upload, load dataset, lineage, atau manifest.
4. Tambahkan tes (minimal satu tes integrasi API dengan `tmp_env`) dan jalankan `scripts/ci.sh`.
5. Bila bentuk kontrak API berubah, perbarui `packages/contracts/openapi.json` dengan `apps/api/.venv/bin/python scripts/export_openapi.py`.
