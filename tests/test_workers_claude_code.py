"""Tests for the ClaudeCodeWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from workers.base import HealthStatus, SubTask
from workers.claude_code import ClaudeCodeWorker


def test_claude_code_worker_metadata():
    """Worker advertises name + capabilities."""
    w = ClaudeCodeWorker()
    assert w.name == "claude_code"
    assert "code_generate" in w.capabilities
    assert "reasoning" in w.capabilities


def test_claude_code_satisfies_protocol():
    """ClaudeCodeWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(ClaudeCodeWorker(), Worker)


async def test_execute_success(monkeypatch):
    """execute() should run `claude -p <prompt>`, capture stdout, return success."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"hello output", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code", prompt="say hello")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello output"
    assert result.error is None


async def test_execute_nonzero_returncode(monkeypatch):
    """Non-zero exit code should produce success=False with error message."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b"some error"))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t2", capability_required="code", prompt="bad prompt")
    result = await w.execute(task)

    assert result.success is False
    assert result.error is not None
    assert "exit 1" in result.error


async def test_execute_timeout(monkeypatch):
    """asyncio.TimeoutError should produce success=False with 'timeout' error."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t3", capability_required="code", prompt="slow")
    task.timeout_sec = 1
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


async def test_health_check_when_claude_present(monkeypatch):
    """health_check returns healthy=True when `which claude` succeeds."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"/usr/bin/claude\n", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


async def test_health_check_when_claude_missing(monkeypatch):
    """health_check returns healthy=False when `which claude` fails."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False


async def test_execute_claude_not_found(monkeypatch):
    """When `claude` is not on PATH, FileNotFoundError → success=False with friendly error."""
    w = ClaudeCodeWorker()

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'claude'")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t4", capability_required="code", prompt="anything")
    result = await w.execute(task)

    assert result.success is False
    assert "not found" in result.error.lower() or "no such file" in result.error.lower()