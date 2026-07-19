"""Tests for CapabilityRouter — maps SubTask.capability_required to a Worker."""
import pytest

from routing.capability_router import CapabilityRouter, NoCapabilityError
from workers.base import HealthStatus, SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


def _stub_worker(name: str, caps: set[str]):
    """Build a minimal Worker that satisfies the Protocol."""

    class Stub:
        pass

    s = Stub()
    s.name = name
    s.capabilities = caps

    async def execute(task):
        return WorkerResult(success=True, output=f"{name} did {task.id}")

    async def health_check():
        return HealthStatus(healthy=True)

    s.execute = execute
    s.health_check = health_check
    return s


def test_router_selects_worker_with_required_capability():
    """Router picks the first worker whose capabilities contain the required key."""
    router = CapabilityRouter([
        _stub_worker("a", {"code"}),
        _stub_worker("b", {"reasoning"}),
    ])
    task = SubTask(id="t1", capability_required="reasoning", prompt="x")
    assert router.route(task).name == "b"


def test_router_returns_first_match_when_multiple():
    """When multiple workers have the capability, first registered wins."""
    router = CapabilityRouter([
        _stub_worker("first", {"code"}),
        _stub_worker("second", {"code"}),
    ])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    assert router.route(task).name == "first"


def test_router_raises_when_no_match():
    """No worker with required capability → NoCapabilityError."""
    router = CapabilityRouter([
        _stub_worker("a", {"code"}),
    ])
    task = SubTask(id="t1", capability_required="vision", prompt="x")
    with pytest.raises(NoCapabilityError) as exc_info:
        router.route(task)
    assert "vision" in str(exc_info.value)
    assert "a" in str(exc_info.value)  # available workers listed


def test_router_with_real_workers():
    """Integration smoke test using the real ClaudeCodeWorker + LocalVllmQwenWorker."""
    router = CapabilityRouter([
        ClaudeCodeWorker(),
        LocalVllmQwenWorker(),
    ])
    code_task = SubTask(id="t1", capability_required="code_generate", prompt="x")
    reasoning_task = SubTask(id="t2", capability_required="reasoning", prompt="x")
    assert router.route(code_task).name == "claude_code"
    assert router.route(reasoning_task).name == "claude_code"  # first match


def test_router_with_empty_worker_list():
    """Empty worker list always raises NoCapabilityError."""
    router = CapabilityRouter([])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    with pytest.raises(NoCapabilityError):
        router.route(task)


def test_route_all_returns_all_matches():
    """route_all() returns ALL Workers matching, in priority order."""
    router = CapabilityRouter([
        _stub_worker("first", {"code"}),
        _stub_worker("second", {"code"}),
        _stub_worker("third", {"reasoning"}),
    ])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    matches = router.route_all(task)
    assert len(matches) == 2
    assert matches[0].name == "first"
    assert matches[1].name == "second"


def test_route_all_empty_when_no_match():
    """route_all() returns empty list when no match (does not raise)."""
    router = CapabilityRouter([
        _stub_worker("a", {"code"}),
    ])
    task = SubTask(id="t1", capability_required="vision", prompt="x")
    matches = router.route_all(task)
    assert matches == []


def test_route_all_empty_when_no_workers():
    """route_all() with empty worker list returns empty list (not raise)."""
    router = CapabilityRouter([])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    assert router.route_all(task) == []