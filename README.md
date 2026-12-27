# Myth AI

Gabungan **Second Brain** (AI agent lokal: RAG jurnal, memori, riwayat, web aman, tool deterministik) dan **Data Lab** (AI Data Analyst: profil data, grafik, Auto-ML, Olah Data, laporan DOCX/PDF) dalam satu web app lokal-first.

Stack: **Next.js (React + Node.js)** + **Python FastAPI** + **MySQL 8** + **ChromaDB**, dengan provider LLM setara: **Ollama lokal**, **9Router**, dan **OpenRouter** (siap ditambah).

## Struktur

```text
myth-ai/
├── apps/
│   ├── api/                 # Python FastAPI: engine AI gabungan
│   │   ├── main.py          # REST API (health, models, datasets, chat, RAG, reports)
│   │   ├── run_turn.py      # Orchestrator (guardrail, dynamic tool, konteks memori/RAG)
│   │   ├── tool_executor.py # ToolRegistry + validasi JSON Schema + timeout
│   │   ├── providers.py     # Ollama, 9Router, OpenRouter
│   │   ├── journal_rag.py   # RAG jurnal per halaman + sitasi + hybrid retrieval
│   │   ├── myth_store.py    # Persistensi MySQL (datasets, ML, refinery, reports, jurnal)
│   │   ├── analysis_tools.py, web_tools.py, file_tools.py, ...
│   │   └── datalab/         # Modul Data Lab (data_utils, charts, automl, refinery, report, sandbox)
│   └── web/                 # Next.js (React + Node.js)
├── packages/contracts/      # Ruang skema kontrak API bersama
├── docker-compose.yml       # mysql, ollama, api, web
├── .env.example
└── README.md
```

## Status Fase

- **Fase 0 (selesai)**: monorepo, scaffold Next.js, Docker Compose, `.env.example`, provider layer.
- **Fase 1 (selesai)**: engine Python gabungan, orchestrator + tool registry, MySQL schema, RAG jurnal + sitasi, test port + test baru.
- **Fase 2–5 (berikutnya)**: layanan Auto-ML/Refinery/Laporan via API penuh, UI React lengkap (chat, data, grafik, Auto-ML, Olah Data, Second Brain, laporan, pengaturan), verifikasi klaim, migrasi data lama, rilis LAN.

## Konfigurasi

Salin `.env.example` menjadi `.env` di root (untuk Docker Compose) dan `apps/api/.env` (untuk pengembangan lokal). Nilai penting:

- `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASS`, `DB_NAME` — MySQL.
- `OLLAMA_HOST` — default `http://localhost:11434` (lokal) atau `http://host.docker.internal:11434`.
- `NINE_ROUTER_BASE_URL`, `NINE_ROUTER_API_KEY` — default `http://localhost:20128/v1`.
- `OPENROUTER_BASE_URL`, `OPENROUTER_API_KEY` — opsional.
- `DEFAULT_PROVIDER`, `DEFAULT_MODEL` — kosong = user memilih model setara di UI/request.
- `JOURNALS_DIR`, `WORKPLACE_DIR` — penyimpanan dokumen dan workplace.

## Menjalankan (pengembangan lokal)

```bash
cd ~/Project/project/myth-ai/apps/api
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000

cd ../web
npm run dev -- --hostname 0.0.0.0 --port 3000
```

Akses dari perangkat lain di WiFi yang sama: `http://<IP-laptop>:3000` (untuk fase 1, API di `127.0.0.1:8000`; proxy BFF Next.js disiapkan di Fase 3).

## Deployment Docker

```bash
docker compose up -d --build
```

Service: `mysql` (127.0.0.1:3307), `ollama` (127.0.0.1:11435, GPU), `api` (127.0.0.1:8000), `web` (0.0.0.0:3000).

## API Utama (Fase 1)

- `GET /health` — status engine, MySQL, jurnal, provider.
- `GET /models` — daftar model dari Ollama, 9Router, OpenRouter.
- `POST /chat` — `{message, provider, model}` → jawaban + event tool + sitasi/sumber.
- `POST /datasets`, `GET /datasets`, `GET /datasets/{id}`, `DELETE /datasets/{id}` — upload/profil dataset CSV/Excel.
- `POST /rag/journals` (PDF/DOCX/TXT/MD) — index jurnal per halaman.
- `GET /rag/journals`, `DELETE /rag/journals/{doc_id}`, `GET /rag/search?q=...` — cari jurnal + sitasi halaman.
- `GET /reports/{id}/download?fmt=pdf|docx|md` — unduh laporan.

## Testing

```bash
cd apps/api
.venv/bin/python -m pytest -q
```

Tes mencakup 18 tool deterministic + skema ketat, orchestrator/guardrail, sandbox bwrap, keamanan web, Data Lab (data_utils, charts, Auto-ML, refinery, report), provider layer, RAG jurnal + sitasi, dan endpoint API.
