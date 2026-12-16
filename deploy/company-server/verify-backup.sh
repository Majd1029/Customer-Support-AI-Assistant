#!/usr/bin/env bash
# Restores a backup into temporary copies, counts what came back, then removes them.
# The live database and collections are not written to.
# Usage: verify-backup.sh [backup-folder]     (default: the newest one)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT=${BACKUP_DIR:-$HOME/sunandsun-support-backups}
dir=$(readlink -f "${1:-$(ls -1d "$ROOT"/????-??-??_?????? | sort | tail -1)}")
(cd "$dir" && sha256sum --quiet -c SHA256SUMS)
echo "checksums ok: $dir"

db=restore_check
pg() { docker compose exec -T postgres "$@"; }
trap 'pg dropdb -U csvuser --if-exists "$db" </dev/null' EXIT
pg createdb -U csvuser "$db" </dev/null
pg pg_restore -U csvuser -d "$db" --exit-on-error <"$dir/postgres.dump"
echo "database restored: $(pg psql -U csvuser -d "$db" -Atc 'select count(*) from auth_users' </dev/null) user account(s)"

for snap in "$dir"/qdrant-*.snapshot; do
  name=$(basename "$snap" .snapshot); name=${name#qdrant-}
  docker compose exec -T api python -c '
import sys, httpx
base = "http://qdrant:6333/collections/restore_check"
try:
    httpx.post(base + "/snapshots/upload?priority=snapshot&wait=true",
               files={"snapshot": ("s.snapshot", sys.stdin.buffer.read())}, timeout=600).raise_for_status()
    n = httpx.post(base + "/points/count", json={"exact": True}).json()["result"]["count"]
    print("collection %s restored: %d pieces" % (sys.argv[1], n))
finally:
    httpx.delete(base)
' "$name" <"$snap"
done
echo "uploaded files in archive: $(tar -tzf "$dir/files.tar.gz" | grep -vc '/$')"
