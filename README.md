# Myth AI

Gabungan **Second Brain** (AI agent lokal: RAG jurnal, memori, riwayat, web aman, tool deterministik) dan **Data Lab** (AI Data Analyst: profil data, grafik, Auto-ML, Olah Data, laporan DOCX/PDF) dalam satu web app lokal-first.

Stack: **Next.js (React + Node.js)** + **Python FastAPI** + **MySQL 8** + **ChromaDB**, dengan provider LLM **9Router** (default di UI). Provider OpenRouter masih ada di kode backend (opsional) tetapi tidak ditampilkan di UI. Ollama sudah dihapus seluruhnya; RAG jurnal memakai embedding leksikal lokal bawaan.

Panduan lengkap: [Instalasi & Deployment](docs/INSTALL.md) · [Arsitektur](docs/ARCHITECTURE.md).

## Struktur

```text
myth-ai/
├── apps/
│   ├── api/                 # Python FastAPI: engine AI gabungan
│   │   ├── main.py          # App factory: lifespan, CORS, middleware token & batas body, include_router
│   │   ├── routers/         # Endpoint HTTP per domain (datasets, analysis, automl, refinery, reports, ...)
│   │   ├── run_turn.py      # Facade orchestrator → orchestrator/ (core, context, tools, pipeline)
│   │   ├── analysis_tools.py# Facade tool analisis → datalab/ (profiling, querying, visualization, statistics, analysis_pipeline)
│   │   ├── tool_executor.py # ToolRegistry + validasi JSON Schema + timeout
│   │   ├── providers.py     # 9Router, OpenRouter
│   │   ├── journal_rag.py   # RAG jurnal per halaman + sitasi + hybrid retrieval
│   │   ├── myth_store.py    # Persistensi MySQL (datasets, ML, refinery, reports, jurnal)
│   │   ├── research/        # Lineage, verifikasi klaim, reproducibility
│   │   ├── datalab/         # Data Lab (data_utils, charts, automl/, refinery/, report, sandbox)
│   │   └── tests/           # Unit + integrasi/end-to-end API (TestClient)
│   └── web/                 # Next.js (React + Node.js) + BFF proxy /api/*
│       ├── src/components/datalab/ # Komponen tab Data Lab + hook controller (dipecah dari DataLab.tsx)
│       └── e2e/             # E2E browser Playwright (login, Data Lab, Laporan, Pengaturan)
├── scripts/                 # ci.sh, backup.sh, restore.sh, smoke_ui.sh, export_openapi.py
├── docs/                    # INSTALL.md, ARCHITECTURE.md
├── packages/contracts/      # Skema kontrak API bersama (openapi.json)
├── docker-compose.yml       # mysql, api, web
├── .env.example
└── README.md
```

## Status Fase

- **Fase 0 (selesai)**: monorepo, scaffold Next.js, Docker Compose, `.env.example`, provider layer.
- **Fase 1 (selesai)**: engine Python gabungan, orchestrator + tool registry, MySQL schema, RAG jurnal + sitasi, test port + test baru.
- **Fase 2 (selesai)**: layanan API lengkap — grafik otomatis, Auto-ML + model card, Olah Data/Refinery, sandbox Python, laporan DOCX/PDF/MD dengan verifikasi angka, CRUD percakapan + persistensi riwayat chat, penyajian artefak aman.
- **Fase 3 (selesai)**: UI React lengkap (Myth Chat, Data Lab, Second Brain/Jurnal, Laporan, Pengaturan) dengan proxy BFF `/api/*` → FastAPI, dark mode, dan layout responsif mobile.
- **Penyempurnaan (selesai)**: rename percakapan, pratinjau Markdown laporan, deep link tab/subtab Data Lab, kontrak OpenAPI, skrip backup/restore, smoke test UI, OpenRouter disembunyikan dari UI.
- **Docker full stack (selesai & terverifikasi)**: `mysql`, `api`, `web` berjalan end-to-end dengan 9Router di host; chat, sandbox Python, laporan PDF/DOCX, upload dataset, backup, dan smoke test UI lulus di Docker. Service Ollama dihapus untuk menghemat RAM/VRAM/disk.
- **Tahap 1 reliability & security (selesai)**: login password admin + session cookie, token internal web→API, rate limit per IP, upload streaming dengan batas ukuran, validasi magic number, dan timeout tool berbasis proses yang benar-benar menghentikan worker.
- **Tahap 2 scientific data analysis (selesai)**: test set terkunci sejak awal, repeated K-Fold/stratified CV dan temporal rolling-origin, lima jenis masalah eksplisit (klasifikasi, regresi, klasifikasi ordinal, prediksi count, peramalan time series), diagnostik statistik (distribusi, outlier, VIF/multikolinearitas, residual, asumsi model), confidence interval bootstrap, prediction interval, serta model card/laporan yang menyertakan protokol validasi dan ketidakpastian.
- **Tahap 3 research intelligence (selesai)**: evidence manager + versioning dokumen jurnal, verifikasi klaim/sitasi laporan, data lineage + versioning dataset, dan mesin reproducibility (manifest + integrity check + replay Auto-ML/refinery dari config tersimpan dengan perbandingan metrik).
- **Data Lab ramah pemula (selesai)**: Olah Data 3 langkah — **Temukan Pola** otomatis saat dataset dipilih (keunikan tiap kolom, korelasi/pola antar kolom, masalah data + penjelasan bahasa manusia), **Pilihanmu** (checkbox perbaikan + target rekomendasi + pratinjau before/after tanpa menyimpan), lalu **Olah Data** (perbaikan + pembersihan diterapkan bersama secara sadar) dan tombol "Lanjut ke Auto-ML" yang mengisi target otomatis; error teknis diubah menjadi pesan ramah berisi saran + tombol "Perbaiki otomatis"; form Auto-ML terisi otomatis (target, jenis masalah, kolom waktu).
- **Tahap 4 architecture & quality assurance (selesai)**: `main.py` dipecah menjadi app factory + router per domain, modul besar dipecah menjadi paket/facade (`analysis_tools.py` → `profiling/querying/visualization/statistics/analysis_pipeline`, `run_turn.py` → `orchestrator/`, `automl` dan `refinery` → paket), `DataLab.tsx` dipecah menjadi komponen per tab + hook controller di `src/components/datalab/`, tes integrasi end-to-end API, E2E browser Playwright untuk alur inti, CI lokal `scripts/ci.sh`, serta panduan [instalasi](docs/INSTALL.md) dan [arsitektur](docs/ARCHITECTURE.md).

## UI (Fase 3)

Buka `http://<IP-laptop>:3000`. Semua panggilan browser memakai `/api/...` yang diproksikan server Next.js ke FastAPI (`API_INTERNAL_URL`, default `http://127.0.0.1:8000`) sehingga API tidak perlu diekspos ke LAN.

- **Myth Chat** — pilih model 9Router, dataset aktif opsional, riwayat percakapan tersimpan di MySQL (bisa diganti judul & dihapus), tampilan tool call, artefak, sitasi jurnal, dan badge verifikasi angka.
- **Data Lab** — unggah/pilih dataset, **Olah Data 3 langkah** (Temukan Pola otomatis: keunikan per kolom + badge peran, korelasi & pola, masalah data; Pilihanmu: checkbox perbaikan + target rekomendasi + pratinjau before/after; Jalankan Olah Data dengan perbaikan terpilih → CSV bersih, tokenisasi/TF-IDF, feature importance, insight + tombol Lanjut ke Auto-ML), profil & kualitas data, grafik otomatis, Auto-ML (rekomendasi jenis masalah + pilihan eksplisit, CV mean±std vs test final + CI, diagnostik statistik, perbandingan model, feature importance, model card, confusion matrix + metrik per kelas/recall, serta **evaluasi data tambahan** pada model tersimpan untuk menghitung akurasi, recall, F1, confusion matrix, dan metrik lain tanpa melatih ulang), sandbox Python, pembuat laporan (draf otomatis, mode Tulis/Pratinjau Markdown, cek klaim laporan, unduh PDF/DOCX/MD), dan subtab **Lineage & Versi** (versi dataset + restore, manifest reproducibility, replay run, riwayat peristiwa lineage). Deep link: `?tab=datalab&sub=automl|refinery|grafik|sandbox|laporan|lineage|ringkasan`.

### Metodologi Auto-ML (Tahap 2)

- **Protokol default**: test set diisolasi sejak awal (acak/stratified atau periode terakhir untuk data temporal). Pemilihan model memakai repeated K-Fold CV (stratified untuk klasifikasi/ordinal) pada data non-test; test hanya dievaluasi sekali untuk model terpilih. Mode `holdout` train/validasi/test dan `temporal` rolling-origin tersedia.
- **Jenis masalah**: `classification`, `regression`, `ordinal_classification`, `count_prediction`, `time_series_forecast`. Rekomendasi heuristik (`GET /datasets/{id}/automl/recommendation?target=...`) hanya saran; pengguna memilih eksplisit di UI/API.
- **Forecasting**: fitur lag/rolling/kalender dibentuk dari masa lalu, tanpa shuffle; rolling-origin memakai purge gap mengikuti horizon.
- **Diagnostik & ketidakpastian**: outlier IQR, VIF/condition number, distribusi target, uji normalitas/heteroskedastisitas/Durbin-Watson, autokorelasi residual (Ljung-Box), metrik per kelas/kalibrasi, bootstrap CI 95% untuk metrik utama, prediction interval dari kuantil residual, dan grafik residual/Q-Q.
- **Kompatibilitas**: hasil run lama tetap dapat ditampilkan (skema v1 dibaca model card/UI); run baru menyimpan `schema_version: 2` di `results_json` tanpa migrasi tabel.
- **Second Brain** — unggah jurnal PDF/DOCX/TXT/MD dengan metadata (DOI, judul, penulis, tahun, kata kunci, abstrak), riwayat versi dokumen, pencarian semantik + kata kunci dengan sitasi halaman, manajer bukti (simpan/kutip/hapus bukti dari snippet RAG), hapus dokumen.
- **Laporan** — daftar semua laporan, filter dataset, pratinjau markdown + grafik, verifikasi angka, unduh, hapus.
- **Pengaturan** — status engine/MySQL/provider, default provider/model opsional, tema grafik, daftar model.

### Akses dari HP

HP hanya berperan sebagai browser; 9Router, API, MySQL, dan ChromaDB berjalan di laptop. **Jika laptop mati atau offline, Myth AI tidak dapat diakses dari HP.** Untuk akses 24 jam tanpa laptop menyala, aplikasi perlu dipindah ke server yang selalu menyala (VPS/mini PC) dan model memakai API cloud atau mesin GPU sendiri.

Jika laptop memakai UFW (default policy DROP), buka hanya port web untuk subnet WiFi lokal:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 3000 proto tcp comment 'Myth AI LAN'
sudo ufw status | grep 3000
```

Port API (8000), MySQL (3307), dan 9Router (20128) tetap hanya listen di `127.0.0.1`, jadi tidak ikut terekspos ke LAN. Jika HP dan laptop tidak berada di subnet yang sama, ganti `192.168.1.0/24` dengan IP HP (misal `192.168.1.25`), dan pastikan router tidak mengaktifkan AP/client isolation.

### Autentikasi & keamanan LAN

Myth AI memakai satu akun admin:

- Browser masuk melalui `POST /api/auth/login` pada Next.js BFF, lalu mendapat cookie `myth_session` (`httpOnly`, `sameSite=lax`, masa berlaku default 7 hari).
- Semua `/api/...` kecuali `/api/health` dan route auth membutuhkan sesi valid. Request mutasi juga memeriksa `Origin`/`Referer` yang sama.
- Next.js BFF mengirim header `X-Internal-Token` ke FastAPI. API menolak pemanggil lain yang tidak membawa token yang sama; `/health` tetap bebas untuk healthcheck Docker.
- Rate limit default per IP: login 5/5 menit, chat 10/menit, upload 10/menit, operasi analisis/laporan 10/menit, dan global API 240/menit.
- Upload dataset/jurnal dibaca streaming dengan batas default 100 MB (`MAX_UPLOAD_MB`), plus validasi ekstensi dan magic number.
- Tool dieksekusi di worker proses terpisah. Bila melewati `TOOL_TIMEOUT_SECONDS`, worker (`SIGTERM` lalu `SIGKILL`) dihentikan bersama anak prosesnya, bukan hanya melaporkan timeout.

Catatan: pada LAN saat ini koneksi masih `http://`, sehingga cookie tidak memakai flag `Secure`. Ini wajar untuk HTTP lokal, tetapi jika kelak dipakai di balik HTTPS/tunnel publik, set `SESSION_COOKIE_SECURE=true` dan pertimbangkan autentikasi tambahan.

## Konfigurasi

Salin `.env.example` menjadi `.env` di root (untuk Docker Compose) dan `apps/api/.env` (untuk pengembangan lokal). Nilai penting:

- `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASS`, `DB_NAME` — MySQL.
- `NINE_ROUTER_BASE_URL`, `NINE_ROUTER_API_KEY` — default `http://localhost:20128/v1`.
- `OPENROUTER_BASE_URL`, `OPENROUTER_API_KEY` — opsional, tidak dipakai UI saat ini (disembunyikan).
- `DEFAULT_PROVIDER`, `DEFAULT_MODEL` — default `9router`; `DEFAULT_MODEL` kosong = user memilih model di UI/request.
- `DATALAB_AI_MODEL` — model 9Router untuk fitur Data Lab yang memakai AI (opsional, default `oc/deepseek-v4.1-flash-free`).
- `API_INTERNAL_URL` — alamat FastAPI yang dipakai proxy BFF Next.js (default `http://127.0.0.1:8000`, juga dipakai container web saat host network).
- `APP_PASSWORD` — password login admin Myth AI.
- `SESSION_SECRET` — minimal 32 karakter; dipakai menandatangani cookie sesi HMAC-SHA256.
- `INTERNAL_API_TOKEN` — token antara BFF Next.js dan FastAPI; sama di `web` dan `api`.
- `SESSION_DAYS`, `SESSION_COOKIE_SECURE` — masa berlaku sesi dan flag cookie `Secure` (aktifkan saat HTTPS).
- `MAX_UPLOAD_MB` — batas upload dataset/jurnal (default `100`).
- `RATE_LIMIT_*` — batas permintaan login/chat/upload/aksi/global per menit; `RATE_LIMIT_ENABLED=false` hanya untuk debugging.
- `JOURNALS_DIR`, `WORKPLACE_DIR` — penyimpanan dokumen dan workplace.

## Menjalankan (pengembangan lokal)

```bash
cd ~/Project/project/myth-ai/apps/api
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000

cd ../web
npm run dev -- --hostname 0.0.0.0 --port 3000
```

Untuk pengembangan lokal, buat `apps/web/.env.local` berisi `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN`, dan `API_INTERNAL_URL=http://127.0.0.1:8000`; pastikan `apps/api/.env` memiliki `INTERNAL_API_TOKEN` yang sama. File `.env.local` sudah di-ignore git.

Akses dari perangkat lain di WiFi yang sama: `http://<IP-laptop>:3000`. Browser hanya memanggil `/api/...` (same-origin) yang diteruskan server Next.js ke FastAPI `127.0.0.1:8000`; API tidak diekspos langsung.

### Menjalankan 9Router (manual)

Myth AI memakai 9Router untuk chat dan fitur AI Data Lab. 9Router dijalankan **manual** dan tidak memakai systemd/autostart, jadi nyalakan 9Router terlebih dahulu sebelum Myth AI:

1. Jalankan di terminal terpisah: `9router`, lalu pilih **Web UI** atau **Terminal UI**. Biarkan terminal tetap terbuka (atau pilih **Hide to Tray** bila library tray tersedia).
2. Untuk menjalankan di background tanpa menu interaktif:
   ```bash
   setsid -f /usr/bin/node ~/.local/lib/node_modules/9router/cli.js --tray --skip-update --host 127.0.0.1 -p 20128 >/tmp/9router.log 2>&1 < /dev/null
   ```
3. Pastikan siap: `curl -sS http://127.0.0.1:20128/v1/models`.
4. Baru jalankan Myth AI (`docker compose up -d --build` atau mode pengembangan lokal di atas).
5. Hentikan 9Router dengan `Ctrl+C` di terminalnya, atau hentikan PID yang tercatat di `~/.9router/launcher.pid`.

Jangan menjalankan 9Router manual bersamaan dengan `9router.service` systemd: CLI 9Router menghentikan instance sebelumnya lewat `~/.9router/launcher.pid` (SIGKILL), sedangkan systemd akan me-restart service dan memicu perang kill berulang. Jika 9Router mati, fitur deterministik Myth AI (unggah data, grafik, Auto-ML tanpa AI, laporan) tetap berjalan, tetapi chat dan pemilihan algoritma berbasis AI akan gagal.

## Deployment Docker (full stack)

```bash
docker compose up -d --build
```

Service: `mysql` (127.0.0.1:3307), `api` (127.0.0.1:8000), `web` (0.0.0.0:3000). Semua service memakai `restart: unless-stopped` sehingga hidup lagi setelah reboot selama Docker daemon aktif. Compose mewajibkan `APP_PASSWORD`, `SESSION_SECRET`, dan `INTERNAL_API_TOKEN` di `.env` root; nilai ini diteruskan ke `web`, dan token internal juga ke `api`.

- **Embedding RAG**: tanpa Ollama, `apps/api/embeddings.py` memakai hashing/leksikal lokal (unigram + bigram, tanpa dependensi atau RAM tambahan).
- **Model & data**: database di volume `myth_mysql_data`; file runtime di bind mount `apps/api/{journals,data,artifacts,reports,workspace}`. API berjalan sebagai UID/GID host (`MYTH_UID`/`MYTH_GID`, default `1000:1000`) supaya folder bind mount bisa ditulis; sesuaikan di `.env` bila UID user berbeda.
- **9Router**: API memakai `network_mode: host` sehingga mengakses 9Router di `http://127.0.0.1:20128/v1` (default `.env`: `NINE_ROUTER_BASE_URL_DOCKER=http://127.0.0.1:20128/v1`). 9Router dijalankan manual di host (lihat bagian **Menjalankan 9Router (manual)**) sebelum stack Docker dinyalakan; tidak ada service systemd yang menyalakannya otomatis.
- **Sandbox Python**: tetap memakai bubblewrap (`bwrap`) di dalam container dengan `seccomp/apparmor: unconfined`; `/proc` di-bind read-only karena mounting procfs baru ditolak kernel di dalam Docker.
- **Backup/restore**: `scripts/backup.sh` mendeteksi container MySQL lewat `DB_PORT` di `.env` (Docker: `3307`) dan menyertakan dump MySQL + file runtime termasuk `data/app.db`.

Hentikan stack: `docker compose down` (data tetap aman di volume/bind mount).

## API Utama

- `GET /health` — status engine, MySQL, jurnal, provider, default model.
- `GET /models` — daftar model dari 9Router dan OpenRouter (OpenRouter disembunyikan di UI).
- `POST /chat` — `{message, provider, model, conversation_id?, dataset_id?}` → jawaban + event tool + sitasi/sumber + verifikasi angka; riwayat tersimpan di MySQL bila `conversation_id` dikirim.
- `GET /conversations`, `POST /conversations`, `GET /conversations/{id}/messages`, `PATCH /conversations/{id}`, `DELETE /conversations/{id}` — riwayat percakapan.
- `POST /datasets`, `GET /datasets`, `GET /datasets/{id}`, `DELETE /datasets/{id}` — upload/profil dataset CSV/Excel.
- `POST /datasets/{id}/charts` — grafik otomatis sesuai tema.
- `GET /datasets/{id}/automl/recommendation?target=...` — rekomendasi jenis masalah + kolom waktu + algoritma tersedia.
- `POST /datasets/{id}/automl`, `GET /datasets/{id}/automl/latest` — Auto-ML dengan parameter `task`, `validation_strategy`, `cv_folds`, `cv_repeats`, `time_column`, `forecast_horizon`, `class_order`, `confidence_level`, `bootstrap_iterations`, `purge_gap` + model card. Hasil menyimpan model terbaik (`model_artifact`) untuk evaluasi data tambahan dan manifest reproducibility untuk replay.
- `POST /datasets/{id}/automl/evaluate` — unggah file data tambahan berlabel (wajib memuat kolom target) → evaluasi model terbaik tersimpan tanpa melatih ulang: akurasi, recall/precision/F1 macro, metrik per kelas, confusion matrix, metrik regresi/count/ordinal/time series.
- `POST /datasets/{id}/refinery`, `GET /datasets/{id}/refinery/latest` — Olah Data (pembersihan, CSV bersih, tokenisasi, feature importance, insight) + manifest reproducibility untuk replay; menerima `fixes: [{issue_id, fix_id}]` terpilih dari analisis untuk diterapkan sebelum pengolahan.
- `POST /datasets/{id}/sandbox` — jalankan kode Python dalam bubblewrap tanpa jaringan.
- `POST /datasets/{id}/reports` — buat laporan `{title, markdown}` → DOCX/PDF/MD + verifikasi angka + cek klaim/sitasi + lampiran grafik.
- `GET /reports`, `GET /datasets/{id}/reports`, `GET /reports/{id}`, `DELETE /reports/{id}`, `GET /reports/{id}/download?fmt=pdf|docx|md`.
- `GET /artifacts/{path}` — sajikan grafik/CSV bersih (dengan penjagaan path traversal).
- `GET /settings`, `PUT /settings` — preferensi (`default_provider`, `default_model`, `chart_theme`).
- `POST /rag/journals` (PDF/DOCX/TXT/MD) — index jurnal per halaman + metadata (DOI, judul, penulis, tahun, kata kunci, abstrak).
- `GET /rag/journals`, `GET /rag/journals/{doc_id}`, `PATCH /rag/journals/{doc_id}`, `DELETE /rag/journals/{doc_id}`, `GET /rag/search?q=...` — kelola jurnal + cari dengan sitasi halaman.
- `GET /rag/evidence`, `POST /rag/evidence`, `DELETE /rag/evidence/{snippet_id}` — manajer bukti: simpan/kutip/hapus bukti dari snippet RAG.
- `POST /research/verify` — verifikasi klaim/sitasi `{text, dataset_id?}` → status per klaim (terverifikasi/sebagian/belum) + tingkat ketidakpastian.
- `GET /research/claims`, `POST /research/claims`, `POST /research/claims/{claim_id}/evidence`, `DELETE /research/claims/{claim_id}` — CRUD klaim + tautan bukti.
- `GET /datasets/{id}/versions`, `POST /datasets/{id}/versions/{version_id}/restore`, `GET /datasets/{id}/lineage` — versioning dataset, restore versi, dan riwayat peristiwa lineage.
- `GET /datasets/{id}/analysis` — analisis otomatis Olah Data: keunikan per kolom (tipe, peran, % unik/kosong, ringkasan), korelasi & pola antar kolom, masalah + saran perbaikan, rekomendasi target & kolom waktu.
- `POST /datasets/{id}/analysis/preview` — pratinjau before/after perbaikan terpilih `{fixes: [{issue_id, fix_id}]}` tanpa menyimpan apa pun.
- `GET /datasets/{id}/health` — pemeriksaan kesehatan dataset (data kosong, duplikat, timestamp berulang, angka sebagai teks, kolom konstan) dengan saran perbaikan bahasa manusia.
- `POST /datasets/{id}/health/fix` — terapkan perbaikan terpilih `{fixes: [{issue_id, fix_id}]}`; hasil disimpan sebagai versi lineage baru (`data_health_fix`).
- `GET /research/manifests`, `GET /research/manifests/{id}`, `POST /research/manifests/{id}/verify`, `POST /research/manifests/{id}/replay` — manifest reproducibility + replay run Auto-ML/refinery dari config tersimpan (`use_ai=false`, deterministik) dengan perbandingan metrik.

## Kontrak API

Skema OpenAPI di `packages/contracts/openapi.json` dihasilkan dari FastAPI:

```bash
apps/api/.venv/bin/python scripts/export_openapi.py
```

## Backup & Restore

```bash
scripts/backup.sh                    # simpan ke backups/myth-backup-YYYYMMDD-HHMMSS.tar.gz
scripts/restore.sh backups/<file>.tar.gz   # menimpa DB + file runtime (hentikan API dulu)
```

Backup mencakup dump MySQL `myth_ai` serta file runtime (`journals` + Chroma, `artifacts`, `reports`, `data`, `workspace`). Folder `backups/` di-ignore git.

## Testing

```bash
cd apps/api
.venv/bin/python -m pytest -q
```

Tes mencakup tool deterministik + skema ketat, orchestrator/guardrail, sandbox bwrap, keamanan web, Data Lab (data_utils, charts, Auto-ML, refinery, report), validasi ilmiah Tahap 2 (test terkunci, stratified/repeated CV, temporal rolling-origin tanpa kebocoran, lima jenis masalah, diagnostik statistik, CI bootstrap, uji sintetis pemulihan hubungan), Research Intelligence Tahap 3 (evidence manager, versioning jurnal, verifikasi klaim/sitasi, lineage dataset, manifest reproducibility + replay), pemeriksaan kesehatan data + perbaikan otomatis + error ramah, analisis dataset otomatis (keunikan kolom, korelasi, pratinjau transformasi, refinery dengan fixes terpilih), tes integrasi end-to-end API (`test_e2e_api.py`: upload → analisis/pratinjau → refinery dengan fixes → Auto-ML → laporan + unduh → lineage/versi → restore), E2E browser Playwright (`apps/web/e2e/`: login/logout, unggah → Olah Data → Auto-ML → laporan + unduh → lineage → hapus dataset uji, tab Laporan/Second Brain, responsif mobile, dan Pengaturan simpan/restore termasuk simulasi 9Router mati), provider layer, RAG jurnal + sitasi, endpoint API Fase 1–2 (termasuk rename percakapan), verifikasi angka, model card, token internal API, batas ukuran body/upload, dan timeout tool berbasis proses.

CI lokal (backend + frontend, opsional build Docker):

```bash
scripts/ci.sh            # pytest + tsc + eslint + next build
scripts/ci.sh --backend  # backend saja
scripts/ci.sh --web      # frontend saja
scripts/ci.sh --e2e      # tambah E2E Playwright terhadap stack yang sedang berjalan
scripts/ci.sh --docker   # ikut docker compose build api web
```

E2E browser Playwright (butuh stack berjalan dan Chrome/Chromium sistem; tanpa unduh browser):

```bash
cd apps/web && npm run test:e2e   # atau dari root: scripts/ci.sh --web --e2e
```

Tes E2E memakai prefix dataset `e2e-myth-`, membersihkan dataset/laporan uji di akhir, dan memulihkan pengaturan Pengaturan ke nilai awal. Smoke test UI lama tetap tersedia:

```bash
scripts/smoke_ui.sh   # login, semua tab, dan logout; BASE_URL/CHROME bisa dioverride
```

### Catatan untuk shell fish

Contoh di README memakai syntax bash. Kalau shell kamu fish, padanan cepatnya:

| Bash | Fish |
|---|---|
| `PASS=$(grep ...)` | `set PASS (grep ...)` |
| `VAR=value cmd` | `env VAR=value cmd` |
| `for i in 1 2 3; do ...; done` | `for i in 1 2 3` … `end` |
| `$(cmd)` subshell | `(cmd)` |

Versi fish untuk verifikasi auth manual (jalankan dari root repo saat web + API hidup):

```fish
# health publik vs endpoint protected
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3000/api/health    # 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3000/api/datasets   # 401

# login password benar + simpan cookie
set PASS (grep '^APP_PASSWORD=' .env | cut -d= -f2-)
curl -s -c /tmp/myth-cookies.txt -o /dev/null -w '%{http_code}\n' \
  -H 'Content-Type: application/json' -H 'Origin: http://127.0.0.1:3000' \
  -d "{\"password\":\"$PASS\"}" http://127.0.0.1:3000/api/auth/login          # 200

# endpoint protected dengan sesi
curl -s -b /tmp/myth-cookies.txt -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:3000/api/datasets                                          # 200

# rate limit login: 401 x5 lalu 429
for i in (seq 6)
  curl -s -o /dev/null -w '%{http_code} ' \
    -H 'Content-Type: application/json' -H 'Origin: http://127.0.0.1:3000' \
    -H 'X-Forwarded-For: 198.51.100.77' -d '{"password":"salah"}' \
    http://127.0.0.1:3000/api/auth/login
end; echo

# logout lalu pastikan endpoint kembali 401
curl -s -b /tmp/myth-cookies.txt -c /tmp/myth-cookies.txt -o /dev/null -w '%{http_code}\n' \
  -X POST -H 'Origin: http://127.0.0.1:3000' http://127.0.0.1:3000/api/auth/logout   # 200
curl -s -b /tmp/myth-cookies.txt -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:3000/api/datasets                                          # 401

# token internal API langsung (tanpa lewat web)
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/datasets       # 401
set TOKEN (grep '^INTERNAL_API_TOKEN=' .env | cut -d= -f2-)
curl -s -o /dev/null -w '%{http_code}\n' -H "X-Internal-Token: $TOKEN" \
  http://127.0.0.1:8000/datasets                                              # 200
```

Catatan: URL `/api/` (dengan trailing slash) membalas `308` redirect ke `/api` — perilaku normal Next.js untuk route catch-all, bukan error.
