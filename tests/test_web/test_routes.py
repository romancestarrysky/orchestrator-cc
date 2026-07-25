"""Tests for REST routes."""
import pytest
from fastapi.testclient import TestClient
from web.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_post_run_returns_run_id(client):
    r = client.post("/api/runs", json={"prompt": "test", "hardcoded": True})
    assert r.status_code == 201
    body = r.json()
    assert "run_id" in body
    assert "ws_url" in body


def test_post_run_rejects_empty_prompt(client):
    r = client.post("/api/runs", json={"prompt": "", "hardcoded": False})
    assert r.status_code == 400


def test_get_runs_lists_recent(client):
    r = client.get("/api/runs?limit=5")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_report_returns_404_when_missing(client):
    r = client.get("/api/runs/nonexistent/report")
    assert r.status_code == 404


def test_get_workers_lists_all(client):
    r = client.get("/api/workers")
    assert r.status_code == 200
    workers = r.json()
    assert isinstance(workers, list)
    assert len(workers) >= 5
    for w in workers:
        assert "name" in w
        assert "capabilities" in w