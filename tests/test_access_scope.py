"""tests/test_access_scope.py — a normal user only reaches their own and shared documents."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from file_processor import api, auth_manager
from file_processor.login_limiter import LoginLimiter

USER  = {"user_id": "u1", "role": "user"}
ADMIN = {"user_id": "a1", "role": "admin"}


@pytest.fixture(autouse=True)
def search_store_present():
    """These tests are about who may search, so they must not need a running Qdrant."""
    with patch.object(api, "_require_embedding"), patch.object(api, "_qdrant_client", object()):
        yield


@pytest.fixture
def client():
    def as_(principal):
        api.app.dependency_overrides[api.optional_user] = lambda: principal
        return TestClient(api.app)
    yield as_
    api.app.dependency_overrides.clear()


def _search(client, principal, body):
    with patch.object(api, "_require_embedding"), patch.object(api, "_retr_retrieve", return_value=[]) as retr:
        response = client(principal).post("/search", json=body)
    return response, retr


def test_user_search_is_limited_and_cannot_be_overridden(client):
    response, retr = _search(client, USER, {"query": "q", "filters": {"owner_id": "someone-else"}})
    assert response.status_code == 200
    assert retr.call_args.kwargs["filters"]["owner_id"] == ["u1", "__global__"]


def test_admin_search_is_not_limited(client):
    _, retr = _search(client, ADMIN, {"query": "q"})
    assert "owner_id" not in (retr.call_args.kwargs["filters"] or {})


@pytest.mark.parametrize("path,body", [
    ("/search",     {"query": "q", "collection": "semantic_memory"}),
    ("/ask",        {"question": "q", "collection": "semantic_memory"}),
    ("/ask/stream", {"question": "q", "collection": "semantic_memory"}),
])
def test_user_cannot_pick_another_collection(client, path, body):
    with patch.object(api, "_require_embedding"):
        assert client(USER).post(path, json=body).status_code == 403


@pytest.mark.parametrize("principal,owner,status", [
    (USER, "other", 404), (USER, "u1", 200), (USER, "__global__", 200), (ADMIN, "other", 200),
])
def test_document_chunks_follow_ownership(client, principal, owner, status):
    with patch.object(api, "_require_embedding"), patch.object(api, "_qdrant_client", object()), \
         patch.object(api, "_emb_get_chunks_by_doc_id", return_value=[{"owner_id": owner}]):
        assert client(principal).get("/documents/d1/chunks").status_code == status


def test_missing_jwt_secret_is_never_the_public_default(monkeypatch):
    monkeypatch.delenv("JWT_SECRET", raising=False)
    first, second = auth_manager._load_jwt_secret(), auth_manager._load_jwt_secret()
    assert "dev-secret" not in first and len(first) >= 32 and first != second


def test_five_failed_logins_block_that_address_only():
    limiter = LoginLimiter(max_failures=5, window_s=900)
    for _ in range(5):
        assert not limiter.is_blocked("a@x.test", "1.1.1.1")
        limiter.record_failure("a@x.test", "1.1.1.1")
    assert limiter.is_blocked("A@x.test", "1.1.1.1")
    assert not limiter.is_blocked("a@x.test", "2.2.2.2")
    limiter.reset("a@x.test", "1.1.1.1")
    assert not limiter.is_blocked("a@x.test", "1.1.1.1")


def test_login_endpoint_returns_429_after_repeated_failures(client):
    with patch.object(api, "AUTH_ENABLED", True), patch.object(api, "_auth_login", return_value=(None, "bad")):
        c = client(None)
        body = {"username_or_email": "limit@x.test", "password": "nope"}
        codes = [c.post("/auth/login", json=body).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]


def test_user_cannot_list_another_collection(client):
    with patch.object(api, "_require_embedding"):
        assert client(USER).get("/index/documents?collection=semantic_memory").status_code == 403


@pytest.mark.parametrize("method,path,body", [
    ("get", "/csv-tables", None),
    ("post", "/query", {"question": "q"}),
])
def test_imported_tables_are_admin_only(client, method, path, body):
    kwargs = {"json": body} if body else {}
    with patch.object(api, "CSV_ENABLED", False):
        assert getattr(client(USER), method)(path, **kwargs).status_code == 403
        assert getattr(client(ADMIN), method)(path, **kwargs).status_code != 403
