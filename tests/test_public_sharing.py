"""tests/test_public_sharing.py - links that open a conversation without signing in are off unless asked for."""
import uuid

import pytest
from fastapi.testclient import TestClient

from file_processor import api


@pytest.fixture
def client():
    return TestClient(api.app, raise_server_exceptions=False)


def _sign_up(client) -> dict:
    name = f"sh_{uuid.uuid4().hex[:8]}"
    token = client.post("/auth/register", json={"username": name, "password": "pass1234"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_creating_a_share_link_is_refused_by_default(client, monkeypatch):
    monkeypatch.delenv("ALLOW_PUBLIC_SHARING", raising=False)
    resp = client.post("/conversations/any-session/share", headers=_sign_up(client))
    assert resp.status_code == 403


def test_existing_share_link_stops_opening(client, monkeypatch):
    monkeypatch.delenv("ALLOW_PUBLIC_SHARING", raising=False)
    resp = client.get("/shared/some-old-token")
    assert resp.status_code == 403


def test_sharing_can_be_switched_on(client, monkeypatch):
    monkeypatch.setenv("ALLOW_PUBLIC_SHARING", "true")
    assert client.get("/shared/some-unknown-token").status_code != 403
