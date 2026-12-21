"""tests/test_health_without_groq.py - a deployment that does not use Groq is not unhealthy for that."""
import pytest
from fastapi.testclient import TestClient

from file_processor import api


@pytest.fixture
def client():
    return TestClient(api.app, raise_server_exceptions=False)


def test_unconfigured_groq_is_reported_off_and_not_as_a_fault(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    body = client.get("/health").json()
    assert body["services"]["groq"]["status"] == "off"
    assert "groq" not in body["impact"]
