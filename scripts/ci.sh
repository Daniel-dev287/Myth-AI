#!/usr/bin/env bash
# CI lokal Myth AI: tes backend, pemeriksaan tipe/lint/build frontend.
# Opsional: --docker untuk membangun ulang image api & web.
#
# Pemakaian:
#   scripts/ci.sh                # backend + frontend
#   scripts/ci.sh --backend      # backend saja
#   scripts/ci.sh --web          # frontend saja
#   scripts/ci.sh --docker       # ikut build image Docker setelah tes
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_BACKEND=1
RUN_WEB=1
RUN_DOCKER=0

for arg in "$@"; do
  case "$arg" in
    --backend) RUN_WEB=0 ;;
    --web) RUN_BACKEND=0 ;;
    --docker) RUN_DOCKER=1 ;;
    -h|--help)
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Argumen tidak dikenal: $arg (pakai --help)" >&2
      exit 2
      ;;
  esac
done

step() {
  printf '\n== %s ==\n' "$1"
}

if [ "$RUN_BACKEND" -eq 1 ]; then
  step "Backend: pytest"
  cd "$ROOT/apps/api"
  if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  else
    echo "Python tidak ditemukan. Buat venv di apps/api/.venv terlebih dahulu." >&2
    exit 1
  fi
  "$PYTHON" -m pytest
fi

if [ "$RUN_WEB" -eq 1 ]; then
  step "Frontend: TypeScript"
  cd "$ROOT/apps/web"
  if [ ! -d node_modules ]; then
    echo "node_modules belum ada. Jalankan 'npm install' di apps/web." >&2
    exit 1
  fi
  npx tsc --noEmit

  step "Frontend: ESLint"
  npx eslint --max-warnings=0 src

  step "Frontend: build produksi"
  npm run build
fi

if [ "$RUN_DOCKER" -eq 1 ]; then
  step "Docker: build image api & web"
  cd "$ROOT"
  docker compose build api web
fi

printf '\nCI lokal selesai: semua pemeriksaan lulus.\n'
