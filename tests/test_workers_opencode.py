"""Tests for the OpenCodeWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import AsyncMock

from workers.base import SubTask
from workers.opencode import OpenCodeWorker


def test_opencode_worker_metadata():
    """Worker advertises name + capabilities."""
    w = OpenCodeWorker()
    assert w.name == "opencode"
    assert "code_generate" in w.capabilities
    assert "reasoning" in w.capabilities


def test_opencode_satisfies_protocol():
    """OpenCodeWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(OpenCodeWorker(), Worker)


async def test_opencode_execute_success(monkeypatch):
    """execute() should run `opencode run <prompt>`, capture stdout, return success."""
    from unittest.mock import MagicMock

    w = OpenCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"hello from opencode", b""))
    fake_proc.returncode = 0

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="say hello")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from opencode"
    assert result.error is None

    # Verify the right command was invoked: opencode run <prompt>
    fake_exec.assert_called_once()
    cmd_args = fake_exec.call_args[0]
    assert cmd_args[0] == "opencode"
    assert cmd_args[1] == "run"
    assert cmd_args[2] == "say hello"


async def test_opencode_execute_nonzero_returncode(monkeypatch):
    """Non-zero exit should produce success=False with error message."""
    w = OpenCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b"some error"))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="bad")
    result = await w.execute(task)

    assert result.success is False
    assert "exit 1" in result.error


async def test_opencode_execute_timeout(monkeypatch):
    """Timeout should produce success=False with timeout error."""
    w = OpenCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="slow", timeout_sec=1)
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


async def test_opencode_execute_not_found(monkeypatch):
    """FileNotFoundError should produce success=False."""
    w = OpenCodeWorker()

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'opencode'")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="hi")
    result = await w.execute(task)

    assert result.success is False
    assert "not found" in result.error.lower()


async def test_opencode_health_check_present(monkeypatch):
    """health_check returns healthy=True when `which opencode` succeeds."""
    w = OpenCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"/usr/bin/opencode\n", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


async def test_opencode_health_check_missing(monkeypatch):
    """health_check returns healthy=False when `which opencode` fails."""
    w = OpenCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False