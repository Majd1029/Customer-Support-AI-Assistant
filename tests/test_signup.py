"""tests/test_signup.py — public sign-up is closed; admins create staff accounts."""
from __future__ import annotations

import uuid

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from file_processor import api
from file_processor import auth_manager as am


@pytest.fixture
def client():
    return TestClient(api.app, raise_server_exceptions=False)


def _name() -> str:
    return f"su_{uuid.uuid4().hex[:8]}"


def test_register_is_closed_by_default(client, monkeypatch):
    monkeypatch.delenv("ALLOW_SELF_REGISTER", raising=False)
    resp = client.post("/auth/register", json={"username": _name(), "password": "pass1234"})
    assert resp.status_code == 403


def test_register_can_be_reopened(client, monkeypatch):
    monkeypatch.setenv("ALLOW_SELF_REGISTER", "true")
    resp = client.post("/auth/register", json={"username": _name(), "password": "pass1234"})
    assert resp.status_code == 200


def test_unknown_google_account_is_not_created():
    assert am.get_or_create_google_user("g-new", "new@x.test", "New", allow_create=False) is None


def test_existing_staff_can_sign_in_with_google():
    name = _name()
    user, err = am.create_staff_user(name, "pass1234", f"{name}@x.test")
    assert err is None and user["role"] == "user"
    signed_in = am.get_or_create_google_user(f"g-{name}", f"{name}@x.test", "Staff", allow_create=False)
    assert signed_in["user_id"] == user["user_id"]
