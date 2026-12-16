"""tests/test_access.py — every non-public endpoint needs a login; sensitive ones need admin.

No accounts are created: logged-in users are injected with a dependency override.
"""
from __future__ import annotations

import re

import pytest

pytest.importorskip("fastapi")

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from file_processor import api

PUBLIC = {
    "/", "/health", "/app-state", "/supported-formats", "/shared/{share_token}",
    "/auth/register", "/auth/login", "/auth/me", "/auth/google", "/auth/google/callback",
}

ADMIN_ONLY = [
    ("POST", "/upload"), ("POST", "/index"), ("DELETE", "/index/x"),
    ("GET", "/results"), ("GET", "/results/x"), ("DELETE", "/results/x"),
    ("GET", "/backup"), ("POST", "/backup"), ("DELETE", "/backup/x"),
    ("GET", "/feedback"), ("GET", "/feedback/summary"),
    ("GET", "/qdrant-status"), ("GET", "/collection-stats"),
    ("GET", "/auth/google/status?user_id=x"), ("DELETE", "/auth/google/x"),
]

PROTECTED = sorted(
    (method, re.sub(r"\{[^}]+\}", "x", route.path))
    for route in api.app.routes
    if isinstance(route, APIRoute) and route.path not in PUBLIC
    for method in route.methods
)


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture
def as_user():
    api.app.dependency_overrides[api.optional_user] = lambda: {"user_id": "u1", "role": "user"}
    yield
    api.app.dependency_overrides.pop(api.optional_user, None)


@pytest.mark.parametrize("method,path", PROTECTED)
def test_anonymous_is_rejected(client, method, path):
    assert client.request(method, path).status_code == 401


@pytest.mark.parametrize("method,path", PROTECTED)
def test_wrong_service_key_is_rejected(client, method, path):
    assert client.request(method, path, headers={"X-API-Key": "nope"}).status_code == 401


@pytest.mark.parametrize("method,path", ADMIN_ONLY)
def test_normal_user_is_forbidden(client, as_user, method, path):
    assert client.request(method, path).status_code == 403


@pytest.mark.parametrize("path", ["/user-facts/someone-else", "/user-memory/someone-else"])
def test_normal_user_cannot_read_another_users_data(client, as_user, path):
    assert client.get(path).status_code == 403


def test_crawler_service_key_passes_the_admin_guard(client):
    resp = client.get("/results/does-not-exist", headers={"X-API-Key": api._service_key()})
    assert resp.status_code == 404


def test_normal_user_can_use_user_endpoints(client, as_user):
    assert client.get("/tasks/does-not-exist").status_code == 404
