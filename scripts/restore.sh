#!/usr/bin/env bash
# Restore backup Myth AI (database MySQL + file runtime).
# Penggunaan: scripts/restore.sh <arsip.tar.gz> [--yes]
# PERHATIAN: menimpa data database dan file runtime yang ada. Hentikan API/web dulu bila memungkinkan.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="${1:-}"
CONFIRM="${2:-}"

if [ -z "$ARCHIVE" ] || [ ! -f "$ARCHIVE" ]; then
  echo "Penggunaan: scripts/restore.sh <arsip.tar.gz> [--yes]" >&2
  exit 1
fi

env_val() {
  local key="$1" file line val=""
  for file in "$ROOT/.env" "$ROOT/apps/api/.env"; do
    [ -f "$file" ] || continue
    line="$(grep -E "^${key}=" "$file" | tail -n 1 || true)"
    if [ -n "$line" ]; then
      val="${line#*=}"
      val="${val%\"}"; val="${val#\"}"
      val="${val%\'}"; val="${val#\'}"
      printf '%s' "$val"
      return 0
    fi
  done
  return 0
}

DB_NAME="${DB_NAME:-$(env_val DB_NAME)}"; DB_NAME="${DB_NAME:-myth_ai}"
DB_HOST="${DB_HOST:-$(env_val DB_HOST)}"; DB_HOST="${DB_HOST:-127.0.0.1}"
DB_PORT="${DB_PORT:-$(env_val DB_PORT)}"; DB_PORT="${DB_PORT:-3306}"
DB_USER="${DB_USER:-$(env_val DB_USER)}"
DB_PASS="${DB_PASS:-$(env_val DB_PASS)}"

if [ "$CONFIRM" != "--yes" ]; then
  echo "Restore akan MENIMPA database '$DB_NAME' dan file runtime di $ROOT/apps/api."
  echo "Hentikan Myth API/web terlebih dahulu. Ketik 'ya' untuk lanjut:"
  read -r answer
  [ "$answer" = "ya" ] || { echo "Dibatalkan."; exit 1; }
fi

if [ -z "$DB_USER" ] || [ -z "$DB_PASS" ]; then
  echo "DB_USER/DB_PASS tidak ditemukan di environment maupun .env" >&2
  exit 1
fi

find_mysql_container() {
  if [ -n "${MYSQL_CONTAINER:-}" ]; then
    printf '%s' "$MYSQL_CONTAINER"
    return 0
  fi
  docker ps --format '{{.Names}} {{.Ports}}' 2>/dev/null \
    | awk -v p=":${DB_PORT}->" 'index($0, p) { print $1; exit }' || true
}

CONTAINER="$(find_mysql_container)"
if [ -z "$CONTAINER" ] && [ "$DB_HOST" = "127.0.0.1" ] && [ "$DB_PORT" = "3306" ]; then
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'ai_mysql'; then
    CONTAINER="ai_mysql"
  fi
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tar -xzf "$ARCHIVE" -C "$TMP"
[ -f "$TMP/mysql.sql" ] || { echo "Arsip tidak berisi mysql.sql" >&2; exit 1; }

echo "Mengimpor database '$DB_NAME'..."
if [ -n "$CONTAINER" ]; then
  docker exec -i -e MYSQL_PWD="$DB_PASS" "$CONTAINER" mysql -u"$DB_USER" "$DB_NAME" < "$TMP/mysql.sql"
else
  if ! command -v mysql >/dev/null 2>&1; then
    echo "mysql client tidak tersedia dan container MySQL tidak ditemukan." >&2
    exit 1
  fi
  MYSQL_PWD="$DB_PASS" mysql -h "$DB_HOST" -P "$DB_PORT" -u "$DB_USER" "$DB_NAME" < "$TMP/mysql.sql"
fi

if [ -f "$TMP/files.tar.gz" ]; then
  echo "Mengekstrak file runtime ke $ROOT ..."
  tar -xzf "$TMP/files.tar.gz" -C "$ROOT"
fi

echo "Restore selesai. Jalankan kembali Myth API/web."
