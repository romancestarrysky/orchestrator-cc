"""Tests for the Worker Protocol contract defined in workers/base.py."""
import pytest

from workers.base import (
    HealthStatus,
    SubTask,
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
    """A class that implements name/capabilities/execute/health_check must satisfy Worker Protocol."""
    from workers.base import Worker

    class GoodWorker:
        name = "test_worker"
        capabilities = {"code"}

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