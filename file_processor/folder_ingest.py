"""
folder_ingest.py — load the files of one pinned folder into the knowledge base.

The folder comes from the server's own setting and is mounted read-only; nothing
here is reachable over the network. Files that are new or changed are uploaded,
the rest are skipped. Files removed from the folder stay indexed unless asked.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
_SKIPPED_DIRS_PREFIX = "."          # .git, .cache ...
_SKIPPED_FILE_PREFIXES = (".", "~$")  # hidden files, Office lock files


@dataclass
class Report:
    uploaded: int = 0
    unchanged: int = 0
    failed: int = 0
    removed: int = 0
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def source_name(relative_path: str) -> str:
    """Name shown as the document's source; folders are kept so equal file names do not collide."""
    return " - ".join(Path(relative_path).parts)


def check_upload_reply(reply: dict) -> None:
    """The upload endpoint answers 200 even when nothing could be read (e.g. a scan without OCR)."""
    if int((reply.get("stats") or {}).get("total_chunks") or 0) == 0:
        raise RuntimeError("no text could be read from the file (a scan needs text recognition)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _candidates(root: Path, supported: set[str], max_bytes: int, report: Report):
    for current, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(_SKIPPED_DIRS_PREFIX))
        for name in sorted(names):
            path = Path(current) / name
            rel = path.relative_to(root).as_posix()
            if name.startswith(_SKIPPED_FILE_PREFIXES) or path.suffix.lower() not in supported:
                report.skipped.append(f"{rel} (not a supported document)")
            elif path.is_symlink():
                report.skipped.append(f"{rel} (link)")
            elif path.stat().st_size == 0:
                report.skipped.append(f"{rel} (empty)")
            elif path.stat().st_size > max_bytes:
                report.skipped.append(f"{rel} (over {max_bytes // (1024 * 1024)} MB)")
            else:
                yield rel, path


def ingest_folder(
    root: Path,
    manifest_path: Path,
    upload: Callable[[str, Path], None],
    remove: Callable[[str], None],
    *,
    dry_run: bool = False,
    remove_missing: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    supported: set[str] | None = None,
) -> Report:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"knowledge folder not found: {root}")
    if supported is None:
        from file_processor.parser import SUPPORTED
        supported = set(SUPPORTED)

    known = {}
    if manifest_path.exists():
        known = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
    report, files, seen = Report(), dict(known), set()

    for rel, path in _candidates(root, supported, max_bytes, report):
        name = source_name(rel)
        seen.add(name)
        digest = _sha256(path)
        if known.get(name, {}).get("sha256") == digest:
            report.unchanged += 1
            continue
        if dry_run:
            report.uploaded += 1
            continue
        try:
            upload(name, path)
        except Exception as exc:  # one bad file must not stop the rest
            report.failed += 1
            report.errors.append(f"{rel}: {exc}")
            continue
        files[name] = {"sha256": digest}
        report.uploaded += 1

    if remove_missing:
        for name in sorted(set(known) - seen):
            report.removed += 1
            if dry_run:
                continue
            try:
                remove(name)
            except Exception as exc:
                report.failed += 1
                report.errors.append(f"{name}: {exc}")
                continue
            files.pop(name, None)

    if not dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"files": files}, indent=1, ensure_ascii=False), encoding="utf-8")
    return report
