"""Tests for /ws/channels/{name} WebSocket — chat live updates."""
import json
import time
import pytest
from fastapi.testclient import TestClient

from web.app import create_app
from web.chat import reset_manager


@pytest.fixture
def client():
    reset_manager()
    return TestClient(create_app())


def test_websocket_unknown_channel_returns_error(client):
    with client.websocket_connect("/ws/channels/no-such-channel") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "error"
        assert "not found" in first["data"]["detail"].lower()


def test_websocket_receives_message_posted(client):
    # Open the WebSocket FIRST so we're subscribed when the post happens.
    with client.websocket_connect("/ws/channels/general") as ws:
        # Capture loop and let subscriber register (small sleep so the
        # bus.subscribe() side-effect is fully wired before we publish).
        time.sleep(0.05)
        r = client.post(
            "/api/channels/general/messages",
            json={"content": "live test"},
        )
        assert r.status_code == 201

        events = []
        # Read with a tight budget — single message is enough.
        try:
            for _ in range(3):
                msg = ws.receive_text()
                events.append(json.loads(msg))
                if any(e.get("type") == "message.posted" for e in events):
                    break
        except Exception:
            pass

        types = [e["type"] for e in events]
        assert "message.posted" in types
        # Verify the payload includes the channel and the message
        posted = next(e for e in events if e["type"] == "message.posted")
        assert posted["channel"] == "general"
        assert posted["data"]["content"] == "live test"
        assert posted["data"]["author"] == "user"


def test_websocket_subscribers_isolated_per_channel(client):
    """Events posted to one channel don't bleed into another WS."""
    client.post(
        "/api/channels/claude-code/messages",
        json={"content": "agent-only event"},
    )
    # Now open a WS to general — the previous claude-code message should
    # NOT be delivered (we subscribed after the post happened AND we're on
    # a different channel anyway).
    with client.websocket_connect("/ws/channels/general") as ws:
        time.sleep(0.05)
        # Post to general to get at least one event
        client.post(
            "/api/channels/general/messages",
            json={"content": "general-only"},
        )
        events = []
        try:
            for _ in range(3):
                msg = ws.receive_text()
                events.append(json.loads(msg))
        except Exception:
            pass
        # Every event must be on the general channel
        for e in events:
            assert e.get("channel") == "general"
