# Backups

- Made nightly by `backup.sh` into `~/sunandsun-support-backups/<date_time>/`; the newest 14 are kept.
- Check one restores, without touching live data: `./verify-backup.sh [folder]`
- They are on the same disk as the data. Copy them elsewhere to survive a disk failure.
- Not included: `.env`. A lost `.env` only means new secrets and signing in again.

## Real restore (overwrites current data)

Run from this folder, with `B` set to the backup folder.

```bash
docker compose stop web
docker compose exec -T postgres pg_restore -U csvuser -d csvstore --clean --if-exists < "$B/postgres.dump"
for f in "$B"/qdrant-*.snapshot; do
  n=$(basename "$f" .snapshot); n=${n#qdrant-}
  docker compose exec -T api python -c 'import sys,httpx; httpx.post("http://qdrant:6333/collections/%s/snapshots/upload?priority=snapshot&wait=true" % sys.argv[1], files={"snapshot":("s",sys.stdin.buffer.read())}, timeout=600).raise_for_status()' "$n" < "$f"
done
docker compose exec -T api tar -C /home/user/app/file_processor -xz < "$B/files.tar.gz"
docker compose start web
```
