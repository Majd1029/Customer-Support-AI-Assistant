#!/usr/bin/env bash
# Backs up the database, the search collections and uploaded files.
# Usage: backup.sh            (keeps the newest KEEP backups, default 14)
# Check a backup restores with verify-backup.sh. Copies stay on this machine only.
set -euo pipefail
umask 077
cd "$(dirname "$(readlink -f "$0")")"

ROOT=${BACKUP_DIR:-$HOME/sunandsun-support-backups}
KEEP=${KEEP:-14}
mkdir -p "$ROOT"
exec 9>"$ROOT/.lock"
flock -n 9 || { echo "another backup is running"; exit 1; }

out=$ROOT/$(date +%Y-%m-%d_%H%M%S)
tmp=$out.partial
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp"

docker compose exec -T postgres pg_dump -U csvuser -d csvstore -Fc </dev/null >"$tmp/postgres.dump"

# Qdrant has no published port, so its snapshots are fetched through the api container.
collections=$(docker compose exec -T api python -c '
import httpx
for c in httpx.get("http://qdrant:6333/collections").json()["result"]["collections"]: print(c["name"])
' </dev/null)
for name in $collections; do
  docker compose exec -T api python -c '
import sys, httpx
url = "http://qdrant:6333/collections/%s/snapshots" % sys.argv[1]
snap = httpx.post(url, timeout=600).raise_for_status().json()["result"]["name"]
try:
    with httpx.stream("GET", url + "/" + snap, timeout=600) as r:
        r.raise_for_status()
        for part in r.iter_bytes(): sys.stdout.buffer.write(part)
finally:
    httpx.delete(url + "/" + snap, timeout=600)
' "$name" </dev/null >"$tmp/qdrant-$name.snapshot"
done

docker compose exec -T api tar -C /home/user/app/file_processor -cz uploads csv_store extracted_images </dev/null >"$tmp/files.tar.gz"

(cd "$tmp" && sha256sum -- * >SHA256SUMS)
mv "$tmp" "$out"

# Only finished backups (dated names, no suffix) count towards KEEP.
ls -1d "$ROOT"/????-??-??_?????? | sort -r | tail -n +"$((KEEP + 1))" | xargs -r rm -rf
echo "$(date '+%F %T') backup ok: $out ($(du -sh "$out" | cut -f1))"
