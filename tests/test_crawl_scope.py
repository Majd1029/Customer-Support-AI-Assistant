"""tests/test_crawl_scope.py — crawl requests are pinned to the shared inbox and folder."""
from __future__ import annotations

import pytest

from file_processor.crawl_scope import (
    CrawlScopeError,
    enforce_drive_scope,
    enforce_gmail_scope,
)


def test_gmail_scope_overrides_request_query():
    env = {"SUPPORT_GMAIL_QUERY": "label:support-shared"}
    config = {"label": "INBOX", "query": "from:ceo@x.com", "user_id": "u1"}
    out = enforce_gmail_scope(config, env)
    assert out["query"] == "label:support-shared"
    assert out["label"] is None
    # user_id selects the Google token in _run_crawler; ownership is fixed to __global__ there.
    assert out["user_id"] == "u1"


def test_drive_scope_overrides_folder_id():
    env = {"SUPPORT_DRIVE_FOLDER_ID": "F123"}
    out = enforce_drive_scope({"folder_id": "OTHER", "user_id": "u1"}, env)
    assert out["folder_id"] == "F123"
    assert out["user_id"] == "u1"


@pytest.mark.parametrize("fn", [enforce_gmail_scope, enforce_drive_scope])
@pytest.mark.parametrize("env", [{}, {"SUPPORT_GMAIL_QUERY": "  ", "SUPPORT_DRIVE_FOLDER_ID": "  "}])
def test_missing_or_blank_env_raises(fn, env):
    with pytest.raises(CrawlScopeError):
        fn({}, env)


def test_other_fields_preserved_and_input_not_mutated():
    env = {"SUPPORT_GMAIL_QUERY": "label:s"}
    config = {"max_results": 7, "after": "2026-01-01", "before": "2026-12-01", "query": "x"}
    out = enforce_gmail_scope(config, env)
    assert (out["max_results"], out["after"], out["before"]) == (7, "2026-01-01", "2026-12-01")
    assert config["query"] == "x"
