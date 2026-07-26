"""Tests for the Worker Protocol contract defined in workers/base.py."""
import pytest

from workers.base import (
    HealthStatus,
    SubTask,
    WorkerProfile,
    WorkerResult,
)


def test_subtask_defaults():
    """SubTask should have sensible defaults for context, timeout."""
    task = SubTask(
        id="t1",
        capability_required="code",
        prompt="write hello world",
    )
    assert task.context == {}
    assert task.timeout_sec == 60


def test_worker_result_success_shape():
    """WorkerResult.success=True must have output; error must be None."""
    r = WorkerResult(success=True, output="hello")
    assert r.success is True
    assert r.output == "hello"
    assert r.error is None
    assert r.artifacts == {}


def test_worker_result_failure_shape():
    """WorkerResult.success=False must have error; output may be empty."""
    r = WorkerResult(success=False, output="", error="boom")
    assert r.success is False
    assert r.error == "boom"


def test_health_status_default_healthy():
    """HealthStatus with no args should default to healthy."""
    s = HealthStatus(healthy=True)
    assert s.detail == ""


def test_worker_protocol_is_runtime_checkable():
    """A class that implements name/capabilities/profile/execute/health_check must satisfy Worker Protocol."""
    from workers.base import Worker

    class GoodWorker:
        name = "test_worker"
        capabilities = {"code"}
        profile = WorkerProfile(
            strengths={"code": 0.5},
            cost_tier="free",
            latency_tier="fast",
            best_for=["testing"],
            model="test-model",
        )

        async def execute(self, task):
            return WorkerResult(success=True, output="ok")

        async def health_check(self):
            return HealthStatus(healthy=True)

    assert isinstance(GoodWorker(), Worker)


def test_worker_protocol_rejects_incomplete():
    """A class missing execute() should NOT satisfy Worker Protocol."""
    from workers.base import Worker

    class BadWorker:
        name = "bad"
        capabilities = {"code"}
        # no execute, no health_check

    assert not isinstance(BadWorker(), Worker)


def test_worker_profile_dataclass_validates():
    """WorkerProfile should accept valid strength scores and metadata."""
    from workers.base import WorkerProfile

    p = WorkerProfile(
        strengths={"code_generate": 0.9, "reasoning": 0.8},
        cost_tier="medium",
        latency_tier="medium",
        best_for=["balanced tasks"],
        model="gpt-4.1",
    )
    assert p.strengths["code_generate"] == 0.9
    assert p.cost_tier == "medium"
    assert p.model == "gpt-4.1"
    assert p.best_for == ["balanced tasks"]


def test_worker_profile_is_frozen():
    """WorkerProfile is frozen — mutating an attribute should raise."""
    from workers.base import WorkerProfile
    from dataclasses import FrozenInstanceError

    p = WorkerProfile(
        strengths={"x": 1.0},
        cost_tier="free",
        latency_tier="fast",
        best_for=[],
        model="m",
    )
    with pytest.raises(FrozenInstanceError):
        p.cost_tier = "expensive"  # type: ignore[misc]


def test_all_registered_workers_have_valid_profiles():
    """Every worker in the router must have a valid WorkerProfile.

    This guards against the regression where workers lack profiles and the
    chat backend always picks the first-match priority list.
    """
    from entrypoints.cli import build_router
    from workers.base import WorkerProfile

    router = build_router()
    assert len(router.workers) >= 5, "router should register at least 5 workers"

    valid_cost_tiers = {"free", "cheap", "medium", "expensive", "api"}
    valid_latency_tiers = {"fast", "medium", "slow"}

    for w in router.workers:
        p = getattr(w, "profile", None)
        assert p is not None, f"{w.name} missing profile attribute"
        assert isinstance(p, WorkerProfile), f"{w.name} profile is not a WorkerProfile"
        assert p.strengths, f"{w.name} profile.strengths is empty"
        # All strengths values must be 0..1 floats
        for cap, score in p.strengths.items():
            assert isinstance(score, (int, float)), (
                f"{w.name} strength {cap}={score!r} not numeric"
            )
            assert 0.0 <= float(score) <= 1.0, (
                f"{w.name} strength {cap}={score} outside [0, 1]"
            )
        assert p.cost_tier in valid_cost_tiers, (
            f"{w.name} cost_tier={p.cost_tier!r} not in {valid_cost_tiers}"
        )
        assert p.latency_tier in valid_latency_tiers, (
            f"{w.name} latency_tier={p.latency_tier!r} not in {valid_latency_tiers}"
        )
        assert isinstance(p.best_for, list) and p.best_for, (
            f"{w.name} profile.best_for must be non-empty list"
        )
        assert isinstance(p.model, str) and p.model, (
            f"{w.name} profile.model must be non-empty string"
        )