"""
Import chosen Odoo records into the assistant. Run inside the api container:

    docker compose exec api python scripts/import_odoo.py          # only count the records
    docker compose exec api python scripts/import_odoo.py --load   # load them

Needs ODOO_URL, ODOO_DB, ODOO_USER (a read-only user) and ODOO_API_KEY. What is read
is listed in file_processor/odoo_import.py. Everything loaded is visible to every
signed-in user. Run it again to refresh; deleted records are removed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from file_processor import odoo_import  # noqa: E402
from file_processor.folder_ingest import ingest_folder  # noqa: E402
from scripts.ingest_folder import api_calls  # noqa: E402

_SETTINGS = ("ODOO_URL", "ODOO_DB", "ODOO_USER", "ODOO_API_KEY")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load", action="store_true", help="load the records (default: only count them)")
    parser.add_argument("--api", default="http://localhost:" + os.environ.get("PORT", "8080"))
    parser.add_argument("--dir", default="file_processor/results/odoo")
    args = parser.parse_args()

    missing = [name for name in (*_SETTINGS, "API_KEY") if not os.environ.get(name)]
    if missing:
        print("Not set:", ", ".join(missing))
        return 2

    try:
        execute = odoo_import.connect(*(os.environ[name] for name in _SETTINGS))
        if not args.load:
            for title, count in odoo_import.count_records(execute).items():
                print(f"{count:7d}  {title}")
            print("Nothing was read or loaded. Add --load to load these records.")
            return 0
        documents = odoo_import.build_documents(execute)
    except odoo_import.OdooError as exc:
        print("Stopped, nothing changed:", exc)
        return 1

    folder = Path(args.dir)
    odoo_import.write_documents(folder, documents)
    upload, remove = api_calls(args.api, os.environ["API_KEY"])
    # A manifest of its own, so removing what Odoo no longer has cannot touch other documents.
    report = ingest_folder(folder, folder.parent / "odoo_manifest.json", upload, remove, remove_missing=True)
    print(f"uploaded {report.uploaded}, unchanged {report.unchanged}, removed {report.removed}, "
          f"failed {report.failed}")
    for line in report.errors:
        print("  ERROR  ", line)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
