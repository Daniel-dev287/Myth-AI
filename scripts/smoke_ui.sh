#!/usr/bin/env bash
# Smoke test UI: pastikan setiap tab ter-render, CSS Tailwind termuat, dan proxy API sehat.
# Memakai headless Chrome/Chromium. BASE_URL default http://127.0.0.1:3000.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:3000}"
CHROME="${CHROME:-}"
if [ -z "$CHROME" ]; then
  for candidate in /opt/google/chrome/chrome google-chrome chromium chromium-browser; do
    if command -v "$candidate" >/dev/null 2>&1; then CHROME="$candidate"; break; fi
  done
fi
if [ -z "$CHROME" ] || [ ! -x "$CHROME" ]; then
  echo "Chrome/Chromium tidak ditemukan. Set CHROME=/path/ke/chrome." >&2
  exit 1
fi

echo "1. Cek health API lewat proxy..."
health="$(curl -fsS --max-time 10 "$BASE_URL/api/health")"
echo "$health" | grep -q '"status":"ok"' || { echo "Health tidak OK: $health" >&2; exit 1; }

echo "2. Cek HTML + stylesheet Tailwind..."
html="$(curl -fsS --max-time 15 "$BASE_URL/")"
css_path="$(printf '%s' "$html" | grep -o '/_next/static/[^"]*\.css' | head -n 1 || true)"
[ -n "$css_path" ] || { echo "Stylesheet tidak ditemukan di HTML." >&2; exit 1; }
css="$(curl -fsS --max-time 15 "${BASE_URL}${css_path}")"
[ "${#css}" -gt 20000 ] || { echo "CSS terlalu kecil (${#css} byte) — Tailwind mungkin belum ter-compile." >&2; exit 1; }
printf '%s' "$css" | grep -q '\.panel{' || { echo "CSS tidak memuat komponen .panel." >&2; exit 1; }
echo "   CSS ${#css} byte OK ($css_path)"

echo "3. Render login dan tiap tab terautentikasi dengan headless Chrome..."
if ! command -v node >/dev/null 2>&1; then
  echo "   GAGAL: Node.js dibutuhkan untuk smoke test terautentikasi." >&2
  exit 1
fi
CHROME="$CHROME" BASE_URL="$BASE_URL" node "$(dirname "$0")/smoke_ui_auth.mjs"

echo "Smoke test UI lulus."
