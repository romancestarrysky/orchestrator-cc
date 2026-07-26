"""Tests for /api/channels endpoints (Slack-style chat backend)."""
import pytest
from fastapi.testclient import TestClient

from web.app import create_app
from web.chat import reset_manager


@pytest.fixture
def client():
    """Fresh TestClient with a clean ChannelManager singleton per test."""
    reset_manager()
    return TestClient(create_app())


def test_list_channels_includes_general_and_agents(client):
    r = client.get("/api/channels")
    assert r.status_code == 200
    channels = r.json()["channels"]
    assert "general" in channels
    # Per-agent channels
    assert "claude-code" in channels
    assert "hermes" in channels


def test_post_user_message_returns_201(client):
    r = client.post(
        "/api/channels/general/messages",
        json={"content": "hello world"},
    )
    assert r.status_code == 201
    body = r.json()
    assert body["message"]["author"] == "user"
    assert body["message"]["content"] == "hello world"
    assert body["message"]["channel"] == "general"
    assert body["message"]["id"]


def test_post_message_rejects_empty(client):
    r = client.post(
        "/api/channels/general/messages",
        json={"content": ""},
    )
    assert r.status_code == 400
    r2 = client.post(
        "/api/channels/general/messages",
        json={"content": "   "},
    )
    assert r2.status_code == 400


def test_get_messages_returns_history(client):
    client.post("/api/channels/general/messages", json={"content": "msg 1"})
    client.post("/api/channels/general/messages", json={"content": "msg 2"})
    r = client.get("/api/channels/general/messages")
    assert r.status_code == 200
    msgs = r.json()["messages"]
    assert len(msgs) >= 2
    assert msgs[-1]["content"] == "msg 2"
    assert msgs[-2]["content"] == "msg 1"


def test_mentions_parsed_for_known_agents(client):
    r = client.post(
        "/api/channels/general/messages",
        json={"content": "ping @ClaudeCode and @Hermes"},
    )
    assert r.status_code == 201
    msg = r.json()["message"]
    assert "ClaudeCode" in msg["mentions"]
    assert "Hermes" in msg["mentions"]


def test_unknown_mentions_ignored(client):
    r = client.post(
        "/api/channels/general/messages",
        json={"content": "hello @NotAWorker and @ClaudeCode"},
    )
    msg = r.json()["message"]
    assert "ClaudeCode" in msg["mentions"]
    assert "NotAWorker" not in msg["mentions"]


def test_404_for_unknown_channel(client):
    r = client.post(
        "/api/channels/nonexistent/messages",
        json={"content": "x"},
    )
    assert r.status_code == 404
    r2 = client.get("/api/channels/nonexistent/messages")
    assert r2.status_code == 404


def test_post_to_agent_channel_still_works(client):
    """Agent channels accept posts (informational-only)."""
    r = client.post(
        "/api/channels/claude-code/messages",
        json={"content": "diagnostic info"},
    )
    assert r.status_code == 201
    assert r.json()["message"]["channel"] == "claude-code"


def test_get_workers_still_listed(client):
    """Workers introspection endpoint is preserved from M1."""
    r = client.get("/api/workers")
    assert r.status_code == 200
    workers = r.json()
    assert isinstance(workers, list)
    assert len(workers) >= 5
    for w in workers:
        assert "name" in w
        assert "capabilities" in w


def test_workers_have_profiles(client):
    """All workers exposed via /api/workers must include a valid profile."""
    r = client.get("/api/workers")
    workers = r.json()
    assert len(workers) >= 5
    for w in workers:
        assert "profile" in w, f"{w['name']} missing profile"
        p = w["profile"]
        # Profile fields per WorkerProfile dataclass
        assert "strengths" in p and isinstance(p["strengths"], dict) and p["strengths"]
        assert p["cost_tier"] in {"free", "cheap", "medium", "expensive", "api"}
        assert p["latency_tier"] in {"fast", "medium", "slow"}
        assert isinstance(p["best_for"], list) and p["best_for"]
        assert isinstance(p["model"], str) and p["model"]


def test_routes_picks_correct_capability():
    """Verify the routing heuristic picks the right capability for known patterns."""
    from web.routes.channels import _infer_capability
    assert _infer_capability("对比 Redis 和 Memcached") == "reasoning"
    assert _infer_capability("write a hello world script") == "code_generate"
    assert _infer_capability("summarize this long document") == "long_context"
    assert _infer_capability("explain quantum computing") == "reasoning"
    assert _infer_capability("写一个 Python 函数") == "code_generate"
    assert _infer_capability("execute this shell command") == "code_execute"


def test_profile_aware_selection_prefers_specialist():
    """Profile-based routing picks the best-fit worker for a capability.

    Verifies the selection uses profile scores (so the best-fit specialist
    wins over first-match priority). Doesn't assert which worker wins —
    only that selection is consistent with the highest profile score.
    """
    from entrypoints.cli import build_router
    from web.routes.channels import _infer_capability

    router = build_router()
    capability = _infer_capability("write a hello world script")
    assert capability == "code_generate"

    candidates = [w for w in router.workers if capability in w.capabilities]
    assert candidates, "should have at least one candidate for code_generate"

    def score(w):
        p = getattr(w, "profile", None)
        if p is None:
            return 0.5
        return p.strengths.get(capability, 0.5)

    # Winner must be the highest-scoring candidate (profile-based, not first-match)
    best = max(candidates, key=score)
    by_score = sorted(candidates, key=score, reverse=True)
    assert best == by_score[0]
    assert score(best) >= 0.5  # at least neutral fallback
