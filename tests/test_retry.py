"""Tests for DAG node retry behavior (Phase 3).

Retry semantics:
- Each DAG node tries each matching Worker in priority order
- If all Workers fail, the node is retried with error feedback appended to prompt
- After max_retries+1 total attempts, NodeExecutionError is raised
- max_retries=0 disables retry (single attempt)
"""
from unittest.mock import AsyncMock

import pytest

from entrypoints.cli import NodeExecutionError, execute_node_with_retry
from entrypoints.dag import DAGNode
from routing.capability_router import CapabilityRouter
from workers.base import HealthStatus, SubTask, WorkerResult


def make_worker(name: str, caps: set[str], responses: list[WorkerResult]):
    """Build a stub Worker with given name/capabilities and a queue of responses.

    responses: list of WorkerResult to return in order. If exhausted, returns
    a generic failure.
    """
    w = AsyncMock()
    w.name = name
    w.capabilities = caps

    iter_responses = iter(responses)

    async def execute(task):
        try:
            return next(iter_responses)
        except StopIteration:
            return WorkerResult(success=False, output="", error=f"{name} exhausted")

    async def health_check():
        return HealthStatus(healthy=True)

    w.execute = execute
    w.health_check = health_check
    return w


def test_first_attempt_success():
    """Node succeeds on first attempt — no retry needed."""
    good = WorkerResult(success=True, output="hello")
    worker = make_worker("a", {"code_generate"}, [good])
    router = CapabilityRouter([worker])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="hi"),
        depends_on=[],
    )
    result = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))
    assert result.success is True
    assert result.output == "hello"


def test_first_worker_fails_second_succeeds():
    """First worker fails, second worker (same capability) succeeds — no retry needed."""
    fail = WorkerResult(success=False, output="", error="boom")
    good = WorkerResult(success=True, output="recovered")
    a = make_worker("a", {"code_generate"}, [fail])
    b = make_worker("b", {"code_generate"}, [good])
    router = CapabilityRouter([a, b])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="hi"),
        depends_on=[],
    )
    result = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))
    assert result.success is True
    assert result.output == "recovered"


def test_retry_with_error_feedback_succeeds_on_second_attempt():
    """All workers fail first attempt; retry with error feedback succeeds."""
    fail1 = WorkerResult(success=False, output="", error="syntax error")
    good2 = WorkerResult(success=True, output="fixed on retry")
    a = make_worker("a", {"code_generate"}, [fail1, good2])
    router = CapabilityRouter([a])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="write code"),
        depends_on=[],
    )
    result = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))
    assert result.success is True
    assert result.output == "fixed on retry"


def test_retry_includes_error_in_prompt():
    """Retry prompt should include the previous error message."""
    fail1 = WorkerResult(success=False, output="", error="NameError: x is not defined")
    good2 = WorkerResult(success=True, output="ok")
    a = make_worker("a", {"code_generate"}, [fail1, good2])
    router = CapabilityRouter([a])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="write fib"),
        depends_on=[],
    )

    # Capture the prompt the worker received on retry
    received_prompts = []

    async def capture_execute(task):
        received_prompts.append(task.prompt)
        try:
            return next(iter([]))
        except StopIteration:
            return WorkerResult(success=True, output="ok")

    a.execute = capture_execute
    a.execute = AsyncMock(side_effect=[
        fail1,
        WorkerResult(success=True, output="ok"),
    ])

    result = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))
    assert result.success is True
    assert len(received_prompts) == 0  # capture_execute not used

    # Now actually verify the retry prompt contains the error
    a2 = AsyncMock()
    a2.name = "a"
    a2.capabilities = {"code_generate"}
    received = []

    async def capture2(task):
        received.append(task.prompt)
        # first call: fail
        if len(received) == 1:
            return fail1
        return WorkerResult(success=True, output="ok")

    async def health2():
        return HealthStatus(healthy=True)

    a2.execute = capture2
    a2.health_check = health2
    router2 = CapabilityRouter([a2])

    result = asyncio.run(execute_node_with_retry(node, {}, router2, max_retries=2))
    assert result.success is True
    assert "NameError" in received[1]  # retry prompt includes error
    assert "Retry 1/2" in received[1]


def test_retry_exhausted_returns_failed_execution():
    """All retries fail → return NodeExecution with success=False (caller decides to raise or save)."""
    fail = WorkerResult(success=False, output="", error="persistent failure")
    a = make_worker("a", {"code_generate"}, [fail, fail, fail])
    router = CapabilityRouter([a])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="hi"),
        depends_on=[],
    )
    execution = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))

    assert execution.success is False
    assert execution.error == "persistent failure"
    assert execution.attempts == 3  # max_retries+1 = 3 attempts
    assert execution.worker_used == "a"


def test_max_retries_zero_single_attempt():
    """max_retries=0 means single attempt — no retry."""
    fail = WorkerResult(success=False, output="", error="nope")
    good = WorkerResult(success=True, output="ok")
    a = make_worker("a", {"code_generate"}, [fail, good])  # second response unused
    router = CapabilityRouter([a])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="hi"),
        depends_on=[],
    )
    execution = asyncio.run(execute_node_with_retry(node, {}, router, max_retries=0))

    assert execution.success is False
    assert execution.error == "nope"
    assert execution.attempts == 1


def test_run_dag_raises_node_execution_error_on_failure():
    """run_dag raises NodeExecutionError on failure (caller catches and saves to history)."""
    from entrypoints.cli import NodeExecutionError, run_dag
    fail = WorkerResult(success=False, output="", error="boom")
    a = make_worker("a", {"code_generate"}, [fail, fail, fail])
    router = CapabilityRouter([a])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_generate", prompt="hi"),
        depends_on=[],
    )
    with pytest.raises(NodeExecutionError):
        asyncio.run(run_dag([node], router, max_retries=2))


def test_no_capability_match_raises():
    """If no worker has the capability, raise NoCapabilityError immediately."""
    worker = make_worker("a", {"code_generate"}, [])
    router = CapabilityRouter([worker])

    node = DAGNode(
        task=SubTask(id="n1", capability_required="vision", prompt="hi"),
        depends_on=[],
    )
    from routing.capability_router import NoCapabilityError
    with pytest.raises(NoCapabilityError):
        asyncio.run(execute_node_with_retry(node, {}, router, max_retries=2))


def test_interpolation_in_retry_prompt():
    """Retry prompt should still interpolate upstream results."""
    # First call: empty results (upstream not done)
    # After upstream finishes, retry should interpolate
    fail = WorkerResult(success=False, output="", error="need input")
    good = WorkerResult(success=True, output="used ${upstream.output}")
    a = make_worker("a", {"code_execute"}, [fail, good])
    router = CapabilityRouter([a])

    # Upstream result available
    upstream_result = WorkerResult(success=True, output="42")
    results = {"upstream": upstream_result}

    node = DAGNode(
        task=SubTask(id="n1", capability_required="code_execute",
                     prompt="process ${upstream.output}"),
        depends_on=["upstream"],
    )

    received = []

    async def capture(task):
        received.append(task.prompt)
        if len(received) == 1:
            return fail
        return good

    a.execute = capture

    result = asyncio.run(execute_node_with_retry(node, results, router, max_retries=2))
    assert result.success is True
    # Both attempts should interpolate ${upstream.output} → "42"
    assert "42" in received[0]
    assert "42" in received[1]
    # Second attempt should also include error
    assert "need input" in received[1]


import asyncio  # for asyncio.run in tests
