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

echo "3. Render tiap tab dengan headless Chrome..."
check_tab() {
  local tab="$1" marker="$2" dom
  dom="$("$CHROME" --headless=new --no-sandbox --disable-gpu --virtual-time-budget=8000 \
    --dump-dom "${BASE_URL}/?tab=${tab}" 2>/dev/null || true)"
  if ! printf '%s' "$dom" | grep -q "$marker"; then
    echo "   GAGAL: tab '$tab' tidak memuat penanda '$marker'." >&2
    exit 1
  fi
  echo "   tab '$tab' OK"
}

check_tab chat "Percakapan Baru"
check_tab datalab "Dataset aktif"
check_tab journals "Unggah jurnal"
check_tab reports "Filter dataset"
check_tab settings "Status engine"

echo "Smoke test UI lulus."
