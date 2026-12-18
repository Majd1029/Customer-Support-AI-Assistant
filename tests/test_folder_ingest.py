"""tests/test_folder_ingest.py — loading a pinned folder into the knowledge base."""
from __future__ import annotations

import json
import os

import pytest

from file_processor.folder_ingest import ingest_folder, source_name


class Recorder:
    def __init__(self, fail: set[str] = frozenset()):
        self.uploaded: list[str] = []
        self.removed: list[str] = []
        self.fail = fail

    def upload(self, name: str, path) -> None:
        if name in self.fail:
            raise RuntimeError("boom")
        self.uploaded.append(name)

    def remove(self, name: str) -> None:
        self.removed.append(name)


def write(root, rel, text="hello"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def run(root, rec, **kw):
    return ingest_folder(root, root.parent / "manifest.json", rec.upload, rec.remove, **kw)


def test_new_files_are_uploaded_with_their_folder_in_the_name(tmp_path):
    root = tmp_path / "kb"
    write(root, "a.txt"); write(root, "hr/leave.txt")
    rec = Recorder()
    report = run(root, rec)
    assert sorted(rec.uploaded) == ["a.txt", "hr - leave.txt"]
    assert report.uploaded == 2 and report.failed == 0


def test_unchanged_files_are_not_uploaded_again_but_changed_ones_are(tmp_path):
    root = tmp_path / "kb"
    f = write(root, "a.txt"); write(root, "b.txt")
    run(root, Recorder())
    f.write_text("new text", encoding="utf-8")
    rec = Recorder()
    report = run(root, rec)
    assert rec.uploaded == ["a.txt"] and report.unchanged == 1


def test_unsupported_hidden_empty_oversized_and_linked_files_are_skipped(tmp_path):
    root = tmp_path / "kb"
    write(root, "ok.txt"); write(root, "run.exe"); write(root, ".hidden.txt"); write(root, "~$temp.txt")
    write(root, "empty.txt", ""); write(root, "big.txt", "x" * 200)
    write(root, ".git/config.txt")
    outside = write(tmp_path, "secret.txt")
    try:
        os.symlink(outside, root / "link.txt")
    except (OSError, NotImplementedError):
        pass
    rec = Recorder()
    run(root, rec, max_bytes=100)
    assert rec.uploaded == ["ok.txt"]


def test_a_failed_file_is_retried_next_time_and_does_not_stop_the_rest(tmp_path):
    root = tmp_path / "kb"
    write(root, "a.txt"); write(root, "b.txt")
    report = run(root, Recorder(fail={"a.txt"}))
    assert report.failed == 1 and report.uploaded == 1
    rec = Recorder()
    run(root, rec)
    assert rec.uploaded == ["a.txt"]


def test_dry_run_changes_nothing(tmp_path):
    root = tmp_path / "kb"
    write(root, "a.txt")
    rec = Recorder()
    report = run(root, rec, dry_run=True)
    assert rec.uploaded == [] and report.uploaded == 1
    assert not (tmp_path / "manifest.json").exists()


def test_files_removed_from_the_folder_stay_indexed_unless_asked(tmp_path):
    root = tmp_path / "kb"
    gone = write(root, "a.txt"); write(root, "b.txt")
    run(root, Recorder())
    gone.unlink()
    rec = Recorder()
    run(root, rec)
    assert rec.removed == []
    run(root, rec, remove_missing=True)
    assert rec.removed == ["a.txt"]
    assert "a.txt" not in json.loads((tmp_path / "manifest.json").read_text())["files"]


def test_a_missing_folder_is_an_error_not_an_empty_success(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "nope", Recorder())


def test_source_name_flattens_folders():
    assert source_name("hr/policies/leave.pdf") == "hr - policies - leave.pdf"


def test_an_upload_that_produced_no_pieces_is_a_failure():
    from file_processor.folder_ingest import check_upload_reply
    check_upload_reply({"stats": {"total_chunks": 3}})
    with pytest.raises(RuntimeError, match="no text"):
        check_upload_reply({"stats": {"total_chunks": 0}})
    with pytest.raises(RuntimeError, match="no text"):
        check_upload_reply({})
