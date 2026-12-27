#!/usr/bin/env bash
# Backup database MySQL Myth AI + file runtime (jurnal/Chroma, artefak, laporan, data, workspace).
# Penggunaan: scripts/backup.sh [direktori_output]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT/backups}"
TS="$(date +%Y%m%d-%H%M%S)"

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
  # fallback umum untuk pengembangan lokal (container ai_mysql milik proyek lama)
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'ai_mysql'; then
    CONTAINER="ai_mysql"
  fi
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT_DIR"

echo "Membackup database '$DB_NAME'..."
if [ -n "$CONTAINER" ]; then
  docker exec -e MYSQL_PWD="$DB_PASS" "$CONTAINER" \
    mysqldump -u"$DB_USER" --single-transaction --routines --triggers --no-tablespaces "$DB_NAME" \
    > "$TMP/mysql.sql"
else
  if ! command -v mysqldump >/dev/null 2>&1; then
    echo "mysqldump tidak tersedia dan container MySQL tidak ditemukan." >&2
    exit 1
  fi
  MYSQL_PWD="$DB_PASS" mysqldump -h "$DB_HOST" -P "$DB_PORT" -u "$DB_USER" \
    --single-transaction --routines --triggers --no-tablespaces "$DB_NAME" \
    > "$TMP/mysql.sql"
fi

FILES=()
for rel in apps/api/journals apps/api/artifacts apps/api/reports apps/api/data apps/api/workspace; do
  [ -e "$ROOT/$rel" ] && FILES+=("$rel")
done

if [ "${#FILES[@]}" -gt 0 ]; then
  echo "Membackup file runtime: ${FILES[*]}"
  tar -czf "$TMP/files.tar.gz" -C "$ROOT" "${FILES[@]}"
else
  tar -czf "$TMP/files.tar.gz" -C "$TMP" --files-from /dev/null
fi

ARCHIVE="$OUT_DIR/myth-backup-$TS.tar.gz"
tar -czf "$ARCHIVE" -C "$TMP" mysql.sql files.tar.gz

echo "Backup selesai: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "Restore: scripts/restore.sh \"$ARCHIVE\""
