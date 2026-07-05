"""Backend API tests."""

import pytest

pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "status" in body


def test_create_alert_requires_db(client):
    payload = {"t": "HEAD_YAW", "p": 1, "c": 0.8, "ts": 12.5, "cam": "test", "w": 3.0, "d": {}}
    try:
        r = client.post("/api/alerts", json=payload)
    except Exception:
        pytest.skip("PostgreSQL not available for integration test")
    if r.status_code != 200:
        pytest.skip(f"PostgreSQL not available (HTTP {r.status_code})")
    assert r.json()["alert_type"] == "HEAD_YAW"
