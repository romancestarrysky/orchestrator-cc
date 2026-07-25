"""Tests for WebSocket route."""
import json
import time
import pytest
from fastapi.testclient import TestClient
from web.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_websocket_receives_events_for_run(client):
    # Submit a run
    r = client.post("/api/runs", json={"prompt": "ws test", "hardcoded": True})
    assert r.status_code == 201
    run_id = r.json()["run_id"]

    # Open WebSocket and collect events. Some early events (e.g.
    # run.started) may have already fired before the WS subscribed, so
    # we only assert on node events and the final terminal event.
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        events = []
        for _ in range(50):
            try:
                msg = ws.receive_text()
                events.append(json.loads(msg))
            except Exception:
                break
            if events and events[-1].get("type") in ("run.completed", "run.failed"):
                break

    types = [e["type"] for e in events]
    # Must have at least one node event and a terminal event.
    assert any(t.startswith("node.") for t in types)
    assert "run.completed" in types or "run.failed" in types


def test_websocket_snapshot_for_finished_run(client):
    # Submit a run and wait for it to finish
    r = client.post("/api/runs", json={"prompt": "snap", "hardcoded": True})
    run_id = r.json()["run_id"]
    for _ in range(120):
        s = client.get(f"/api/runs/{run_id}")
        body = s.json()
        if "run" in body and body["run"]["status"] in ("completed", "failed"):
            break
        time.sleep(1.0)

    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "run.snapshot"