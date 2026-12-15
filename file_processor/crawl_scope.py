"""
crawl_scope.py — pin Gmail/Drive crawls to the shared support inbox and folder.

The scope comes from the environment, never from the request body, so an admin
(or a tampered request) cannot index anything outside the shared sources.
Chunk ownership is fixed to "__global__" inside api._run_crawler.
"""
from __future__ import annotations

import os
from typing import Mapping


class CrawlScopeError(RuntimeError):
    """Raised when the required scope setting is missing or blank."""


def _required(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        raise CrawlScopeError(f"{name} is not set; refusing to crawl without a pinned scope.")
    return value


def enforce_gmail_scope(config: dict, env: Mapping[str, str] | None = None) -> dict:
    env = os.environ if env is None else env
    out = dict(config)
    out["query"] = _required(env, "SUPPORT_GMAIL_QUERY")
    out["label"] = None
    return out


def enforce_drive_scope(config: dict, env: Mapping[str, str] | None = None) -> dict:
    env = os.environ if env is None else env
    out = dict(config)
    out["folder_id"] = _required(env, "SUPPORT_DRIVE_FOLDER_ID")
    return out
