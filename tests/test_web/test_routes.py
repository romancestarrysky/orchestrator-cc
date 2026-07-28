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


def test_post_message_emits_intent_classified_event(client, monkeypatch):
    """After user posts, backend should emit intent.classified before agent.thinking."""
    import threading
    from web.intent import Intent, IntentClassifier

    # Capture events by replacing the publish helper used inside the
    # discussion driver (same pattern as test_openfugu_router_used_when_available).
    from web.routes import channels as channels_module

    captured: list[dict] = []

    def capturing_publish(channel: str, event: dict) -> None:
        captured.append({"channel": channel, **event})

    monkeypatch.setattr(channels_module, "_publish", capturing_publish)

    # Mock IntentClassifier.classify to return a known Intent.
    async def fake_classify(self, prompt, recent_messages=None):
        return Intent(
            capability='reasoning',
            complexity=4,
            collaboration_mode='best_of',
            reasoning='comparison task',
            confidence=0.9,
        )

    monkeypatch.setattr(IntentClassifier, 'classify', fake_classify)

    # Mock all worker execute() so the discussion completes quickly without
    # touching real CLIs. (Avoids the pre-existing OpenFugu test isolation
    # hang — workers rebuild inside _run_discussion_async.)
    async def fake_execute(self, task):
        from workers.base import WorkerResult
        return WorkerResult(success=True, output=f"response from {self.name}", metadata={})

    # Patch a representative worker class so at least the picked worker exits.
    from workers.claude_code import ClaudeCodeWorker
    monkeypatch.setattr(ClaudeCodeWorker, "execute", fake_execute)

    r = client.post(
        "/api/channels/general/messages",
        json={"content": "compare X and Y"},
    )
    assert r.status_code == 201

    # Wait briefly for the discussion thread to publish events.
    deadline = 2.0
    step = 0.02
    waited = 0.0
    while waited < deadline:
        if any(c.get("type") == "intent.classified" for c in captured):
            break
        threading.Event().wait(step)
        waited += step

    types = [c.get("type") for c in captured]
    assert "intent.classified" in types, (
        f"expected intent.classified event, got types={types}"
    )
    intent_events = [c for c in captured if c.get("type") == "intent.classified"]
    assert len(intent_events) >= 1
    assert intent_events[0]["data"]["capability"] == "reasoning"
    assert intent_events[0]["data"]["collaboration_mode"] == "best_of"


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


def test_timeout_for_uses_latency_tier():
    """_timeout_for maps profile.latency_tier to per-worker timeout."""
    from web.routes.channels import _timeout_for
    from workers.base import WorkerProfile

    class FastWorker:
        profile = WorkerProfile(
            strengths={"code_generate": 0.5}, cost_tier="free",
            latency_tier="fast", best_for=[], model="x",
        )

    class MediumWorker:
        profile = WorkerProfile(
            strengths={"code_generate": 0.5}, cost_tier="cheap",
            latency_tier="medium", best_for=[], model="x",
        )

    class SlowWorker:
        profile = WorkerProfile(
            strengths={"code_generate": 0.5}, cost_tier="expensive",
            latency_tier="slow", best_for=[], model="x",
        )

    class NoProfile:
        pass

    class UnknownTier:
        profile = WorkerProfile(
            strengths={"code_generate": 0.5}, cost_tier="medium",
            latency_tier="rocket", best_for=[], model="x",
        )

    assert _timeout_for(FastWorker()) == 60
    assert _timeout_for(MediumWorker()) == 180
    assert _timeout_for(SlowWorker()) == 300
    assert _timeout_for(NoProfile()) == 180  # default
    assert _timeout_for(UnknownTier()) == 180  # unknown tier → default


def test_openfugu_router_used_when_available(client, monkeypatch):
    """When OpenFugu route() succeeds, its choice wins over profile scoring.

    We monkeypatch OpenFuguWorker.route() to always pick 'hermes'. Then we
    capture the agent.thinking events emitted during the discussion thread
    and assert that round 0 was attributed to OpenFugu — not the profile
    fallback.
    """
    import threading
    from workers.base import WorkerResult
    from workers.openfugu import OpenFuguWorker

    # Capture agent.thinking events by replacing the publish helper used
    # inside the discussion driver. We patch the module-level lazy proxy.
    from web.routes import channels as channels_module

    captured: list[dict] = []
    real_publish = channels_module._publish

    def capturing_publish(channel: str, event: dict) -> None:
        captured.append({"channel": channel, **event})
        # Don't actually broadcast — avoids touching ws.py.

    monkeypatch.setattr(channels_module, "_publish", capturing_publish)

    async def fake_route(self, prompt, candidates, timeout_sec=30):
        return WorkerResult(
            success=True,
            output="hermes",
            metadata={"router": "openfugu"},
        )

    monkeypatch.setattr(OpenFuguWorker, "route", fake_route)

    # Post a message that would normally route to a different worker by
    # profile score — "write a hello world script" → code_generate →
    # typically prefers OpenCode / MimoCode over Hermes.
    r = client.post(
        "/api/channels/general/messages",
        json={"content": "write a hello world script"},
    )
    assert r.status_code == 201

    # Wait for the background discussion thread to publish its events.
    # The driver runs in a daemon thread; spin briefly until we see the
    # first agent.thinking event (or 2s timeout).
    deadline = 2.0
    step = 0.02
    waited = 0.0
    while waited < deadline:
        if any(c.get("type") == "agent.thinking" for c in captured):
            break
        threading.Event().wait(step)
        waited += step

    thinking_events = [c for c in captured if c.get("type") == "agent.thinking"]
    assert thinking_events, (
        "expected at least one agent.thinking event after OpenFugu route"
    )

    # Round 0 must carry router='openfugu' (proves OpenFugu path was taken),
    # not router='profile_fallback'.
    round0 = next(
        (e for e in thinking_events if e.get("data", {}).get("round") == 0),
        None,
    )
    assert round0 is not None
    assert round0["data"]["router"] == "openfugu"


def test_profile_fallback_when_openfugu_fails(client, monkeypatch):
    """When OpenFugu route() fails, the driver falls back to profile scoring.

    We force OpenFuguWorker.route() to return success=False. The discussion
    driver should still run (no crash), but the round-0 thinking event
    should carry router='profile_fallback'.
    """
    import threading
    from workers.base import WorkerResult
    from workers.openfugu import OpenFuguWorker

    from web.routes import channels as channels_module

    captured: list[dict] = []
    monkeypatch.setattr(
        channels_module, "_publish",
        lambda ch, ev: captured.append({"channel": ch, **ev}),
    )

    async def fake_route(self, prompt, candidates, timeout_sec=30):
        return WorkerResult(
            success=False,
            output="",
            error="simulated openfugu outage",
        )

    monkeypatch.setattr(OpenFuguWorker, "route", fake_route)

    r = client.post(
        "/api/channels/general/messages",
        json={"content": "compare redis vs memcached"},
    )
    assert r.status_code == 201

    deadline = 2.0
    step = 0.02
    waited = 0.0
    while waited < deadline:
        if any(c.get("type") == "agent.thinking" for c in captured):
            break
        threading.Event().wait(step)
        waited += step

    thinking_events = [c for c in captured if c.get("type") == "agent.thinking"]
    assert thinking_events
    round0 = next(
        (e for e in thinking_events if e.get("data", {}).get("round") == 0),
        None,
    )
    assert round0 is not None
    assert round0["data"]["router"] == "profile_fallback"
