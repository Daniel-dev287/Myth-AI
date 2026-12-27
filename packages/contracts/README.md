# Kontrak API Myth AI

`openapi.json` di folder ini adalah snapshot skema OpenAPI yang dihasilkan langsung dari aplikasi FastAPI (`apps/api/main.py`). Frontend (`apps/web/src/lib/api.ts`) memakai kontrak ini sebagai acuan tipe dan endpoint.

Regenerasi setelah mengubah endpoint atau model Pydantic:

```bash
apps/api/.venv/bin/python scripts/export_openapi.py
```

Skema mencakup seluruh endpoint Fase 1–3: health/models, datasets, grafik, Auto-ML, Olah Data, sandbox, laporan (DOCX/PDF/MD + verifikasi), artefak, percakapan (termasuk `PATCH /conversations/{id}`), pengaturan, serta RAG jurnal.
