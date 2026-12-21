"""
Load the knowledge folder into the assistant. Run inside the api container:

    docker compose exec api python scripts/ingest_folder.py --dry-run
    docker compose exec api python scripts/ingest_folder.py
    docker compose exec api python scripts/ingest_folder.py --remove-missing

The folder is SUPPORT_KNOWLEDGE_DIR (mounted read-only). It uses the service key
API_KEY, so documents become shared (visible to every signed-in user).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from file_processor.folder_ingest import check_upload_reply, ingest_folder  # noqa: E402


def api_calls(api: str, key: str):
    """The upload and remove calls; documents loaded this way are shared with every signed-in user."""
    headers = {"X-API-Key": key}

    def upload(name: str, path: Path) -> None:
        with path.open("rb") as handle:
            reply = httpx.post(
                f"{api}/upload", headers=headers, timeout=900,
                files={"file": (name, handle)}, data={"caption": "false", "is_public": "true"},
            )
        reply.raise_for_status()
        check_upload_reply(reply.json())
        print(f"  uploaded {name}")

    def remove(name: str) -> None:
        httpx.delete(f"{api}/index/{name}", headers=headers, timeout=120).raise_for_status()
        print(f"  removed  {name}")

    return upload, remove


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=os.environ.get("SUPPORT_KNOWLEDGE_DIR", "/data/knowledge"))
    parser.add_argument("--api", default="http://localhost:" + os.environ.get("PORT", "8080"))
    parser.add_argument("--manifest", default="file_processor/results/ingest_manifest.json")
    parser.add_argument("--dry-run", action="store_true", help="show what would change, change nothing")
    parser.add_argument("--remove-missing", action="store_true", help="also un-index files no longer in the folder")
    args = parser.parse_args()

    key = os.environ.get("API_KEY", "")
    if not key:
        print("API_KEY is not set")
        return 2
    upload, remove = api_calls(args.api, key)

    report = ingest_folder(
        Path(args.dir), Path(args.manifest), upload, remove,
        dry_run=args.dry_run, remove_missing=args.remove_missing,
    )
    prefix = "WOULD: " if args.dry_run else ""
    print(f"{prefix}uploaded {report.uploaded}, unchanged {report.unchanged}, removed {report.removed}, "
          f"failed {report.failed}, skipped {len(report.skipped)}")
    for line in report.skipped:
        print("  skipped", line)
    for line in report.errors:
        print("  ERROR  ", line)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
