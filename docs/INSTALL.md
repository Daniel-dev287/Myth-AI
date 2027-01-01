# Panduan Instalasi & Deployment Myth AI

Dokumen ini menjelaskan cara memasang, menjalankan, dan merilis Myth AI di laptop lokal (pengembangan) maupun lewat Docker Compose. Untuk gambaran komponen dan alur data, lihat [ARCHITECTURE.md](ARCHITECTURE.md).

## Prasyarat

- Linux (pengujian utama di laptop 8 GB RAM; GPU tidak wajib).
- **Python 3.12** untuk API.
- **Node.js 20+** dan npm untuk web.
- **Docker Engine + Docker Compose plugin** untuk stack penuh (MySQL 8, API, web).
- **9Router** terpasang di host untuk fitur chat/AI. 9Router dijalankan **manual** (tanpa systemd/autostart).
- `curl`, dan Chrome/Chromium bila ingin menjalankan smoke test UI.
- Port yang dipakai: web `3000` (bisa diakses LAN), API `127.0.0.1:8000`, MySQL `127.0.0.1:3307`, 9Router `127.0.0.1:20128`.

Jangan menjalankan service tambahan yang berat (Ollama/vector DB terpisah tidak dipakai); embedding RAG berjalan lokal di proses API.

## Variabel Lingkungan

Ada tiga berkas env dan semuanya **tidak boleh di-commit** (sudah masuk `.gitignore`):

| Berkas | Dipakai oleh | Isi utama |
|---|---|---|
| `.env` (root repo) | Docker Compose | password MySQL, `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN`, port, UID/GID, URL 9Router |
| `apps/api/.env` | API mode pengembangan lokal | koneksi MySQL, token internal API, pengaturan provider/9Router, path data |
| `apps/web/.env.local` | Next.js mode pengembangan lokal | `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN`, `API_INTERNAL_URL` |

Nilai wajib dan cara membuatnya:

- `APP_PASSWORD` — password login admin (pilih sendiri, jangan pakai contoh).
- `SESSION_SECRET` — string acak minimal 32 karakter, misalnya:
  `openssl rand -hex 32`
- `INTERNAL_API_TOKEN` — rahasia acak antara web dan API. Nilai yang sama wajib dipakai di `web` dan `api`; bisa dibuat dengan `openssl rand -hex 32`.
- `MYSQL_ROOT_PASSWORD`, `DB_PASS` (root `.env` dan `apps/api/.env`) — password MySQL; `DB_USER` default `myth_user`, `DB_NAME` default `myth_ai`.
- `MYTH_UID` / `MYTH_GID` — isi dengan `id -u` dan `id -g` agar bind mount runtime bisa ditulis container.
- `NINE_ROUTER_BASE_URL` / `NINE_ROUTER_BASE_URL_DOCKER` — default `http://127.0.0.1:20128/v1` (atau `http://localhost:20128/v1`).
- `DEFAULT_PROVIDER=9router`, `DEFAULT_MODEL` (boleh kosong, dipilih di UI), `DATALAB_AI_MODEL` (opsional).

Untuk pengembangan lokal, ketiga berkas dapat disalin dari contoh:

```bash
cp .env.example .env
cp .env.example apps/api/.env
cp .env.example apps/web/.env.local
```

Sesuaikan nilainya; jangan mencetak atau membagikan isi `.env`.

## A. Pengembangan Lokal

### 1. Backend (FastAPI)

```bash
cd apps/api
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Siapkan `apps/api/.env` (lihat tabel di atas). MySQL bisa memakai container khusus dari compose:

```bash
# dari root repo
docker compose up -d mysql
```

Aktifkan 9Router terlebih dahulu (bagian C), lalu jalankan API:

```bash
cd apps/api
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

Cek kesehatan: `curl -sS http://127.0.0.1:8000/health` (endpoint publik untuk healthcheck; endpoint lain butuh `X-Internal-Token` bila token diisi).

### 2. Frontend (Next.js)

```bash
cd apps/web
npm install
```

Buat `apps/web/.env.local` berisi `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN` (sama dengan API), dan `API_INTERNAL_URL=http://127.0.0.1:8000`. Jalankan:

```bash
npm run dev -- --hostname 0.0.0.0 --port 3000
```

Buka `http://localhost:3000` (laptop) atau `http://<IP-laptop>:3000` (perangkat lain di WiFi yang sama).

### 3. Akses LAN

Jika memakai UFW, buka hanya port web untuk subnet lokal:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 3000 proto tcp comment 'Myth AI LAN'
sudo ufw status | grep 3000
```

API (`8000`), MySQL (`3307`), dan 9Router (`20128`) tetap listen di `127.0.0.1` sehingga tidak terekspos ke LAN. Browser hanya memanggil `/api/...` pada origin web yang diteruskan server Next.js ke API.

## B. Deployment Docker (Full Stack)

1. Siapkan `.env` di root repo. Nilai minimal wajib: `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN`, `MYSQL_ROOT_PASSWORD`, `DB_USER`, `DB_PASS`, serta `MYTH_UID`/`MYTH_GID` sesuai user host.
2. Bangun dan jalankan stack:

   ```bash
   docker compose up -d --build
   ```

3. Periksa status dan log:

   ```bash
   docker compose ps
   docker compose logs -f --tail=100 api web
   ```

4. Verifikasi end-to-end tanpa membuka rahasia ke layar:

   ```bash
   TOKEN="$(docker compose exec -T api printenv INTERNAL_API_TOKEN)"
   curl -fsS http://127.0.0.1:3000/api/health
   curl -fsS -H "X-Internal-Token: $TOKEN" http://127.0.0.1:8000/health
   scripts/smoke_ui.sh   # butuh Chrome/Chromium; uji login + semua tab
   ```

Service:

- `mysql` — MySQL 8 di `127.0.0.1:3307`, data di volume `myth_mysql_data`.
- `api` — FastAPI di `127.0.0.1:8000`, `network_mode: host`, bind mount `apps/api/{journals,workspace,data,artifacts,reports}`.
- `web` — Next.js di `0.0.0.0:3000`, `network_mode: host`.

Semua service memakai `restart: unless-stopped`. Perbarui setelah perubahan kode dengan `docker compose up -d --build`; hentikan dengan `docker compose down` (data tetap aman). Jangan lupa 9Router dijalankan manual di host sebelum memakai fitur chat/AI.

## C. Menjalankan 9Router (Manual)

9Router tidak dikelola systemd dan tidak dinyalakan otomatis oleh Docker Compose.

1. Jalankan interaktif: `9router`, lalu pilih Web UI/Terminal UI, dan biarkan terminal tetap terbuka.
2. Atau jalankan di background:

   ```bash
   setsid -f /usr/bin/node ~/.local/lib/node_modules/9router/cli.js --tray --skip-update --host 127.0.0.1 -p 20128 >/tmp/9router.log 2>&1 < /dev/null
   ```

3. Pastikan siap: `curl -sS http://127.0.0.1:20128/v1/models`.
4. Hentikan lewat `Ctrl+C` di terminal atau PID pada `~/.9router/launcher.pid`. Jangan menjalankan manual bersamaan dengan `9router.service` systemd karena CLI akan mematikan instance sebelumnya dan memicu restart berulang.

Jika 9Router mati, fitur deterministik (unggah dataset, analisis, grafik, Auto-ML tanpa AI, Olah Data, laporan) tetap berjalan; chat dan fitur berbasis AI akan gagal dengan pesan error.

## D. CI Lokal

Dari root repo:

```bash
scripts/ci.sh            # backend pytest + frontend tsc, eslint, build
scripts/ci.sh --backend  # backend saja
scripts/ci.sh --web      # frontend saja
scripts/ci.sh --e2e      # tambah E2E Playwright terhadap stack yang sedang berjalan
scripts/ci.sh --docker   # ikut docker compose build api web
```

Persyaratan: venv `apps/api/.venv` (atau `python3` dengan dependensi terpasang) dan `apps/web/node_modules`. Skrip berhenti pada kegagalan pertama.

### E2E Browser Playwright

E2E memakai **Chrome/Chromium sistem** (tanpa mengunduh browser Playwright) dan stack yang sedang berjalan di `http://127.0.0.1:3000` (default `BASE_URL`). Pastikan image web sudah memuat kode terbaru sebelum menjalankan tes:

```bash
docker compose up -d --build web
cd apps/web && npm run test:e2e
```

Atau dari root: `scripts/ci.sh --web --e2e`. Path Chrome dicari otomatis (`/usr/bin/google-chrome-stable`, `/opt/google/chrome/chrome`, `/usr/bin/chromium`); override dengan `CHROME_PATH=/path/ke/chrome`. Cakupan: login/logout, alur Data Lab (unggah → Olah Data + pratinjau → Auto-ML tanpa AI → laporan + unduh PDF/DOCX/MD → lineage → hapus dataset uji), tab Laporan & Second Brain, navigasi mobile, dan Pengaturan (simpan/restore setelan + simulasi `/models` gagal saat 9Router mati). Tes memakai prefix `e2e-myth-`, membersihkan artefak uji, dan memulihkan pengaturan awal; tidak menyentuh dataset/jurnal milikmu. Smoke test UI lama tetap tersedia: `scripts/smoke_ui.sh`.

## E. Backup & Restore

```bash
scripts/backup.sh                          # membuat backups/myth-backup-YYYYMMDD-HHMMSS.tar.gz
scripts/restore.sh backups/<file>.tar.gz   # hentikan API dulu; menimpa DB + file runtime
```

Backup mencakup dump MySQL `myth_ai` dan file runtime (`journals` + Chroma, `artifacts`, `reports`, `data`, `workspace`). Folder `backups/` diabaikan git.

## F. Troubleshooting

- **API 401 "Akses internal API tidak sah"** — `INTERNAL_API_TOKEN` di web dan api berbeda, atau curl langsung ke API tidak menyertakan header `X-Internal-Token`.
- **Login selalu kembali ke halaman masuk** — `SESSION_SECRET` kurang dari 32 karakter atau berbeda antar restart; di HTTPS pastikan `SESSION_COOKIE_SECURE` sesuai skema (untuk HTTP LAN biarkan `false`).
- **`docker compose` gagal karena env wajib** — isi `APP_PASSWORD`, `SESSION_SECRET`, `INTERNAL_API_TOKEN`, `DB_USER`, `DB_PASS`, `MYSQL_ROOT_PASSWORD` di `.env` root.
- **Gagal menulis file di container** — samakan `MYTH_UID`/`MYTH_GID` dengan `id -u`/`id -g`, lalu re-create container.
- **Sandbox Python gagal** — pastikan `bwrap` tersedia (di Docker sudah terpasang) dan container api memakai opsi `seccomp/apparmor: unconfined` seperti di `docker-compose.yml`.
- **MySQL belum siap** — tunggu healthcheck selesai (`docker compose ps`), cek `docker compose logs mysql`.
- **Port bentrok** — ubah `WEB_PORT`, atau hentikan proses lain di `8000`/`3307`/`20128`. Ingat `api` dan `web` memakai `network_mode: host`.
- **Halaman web memakai CSS lama setelah update** — lakukan hard refresh browser (Ctrl+Shift+R).
- **9Router tidak merespons** — cek `curl -sS http://127.0.0.1:20128/v1/models` dan log `/tmp/9router.log`.
