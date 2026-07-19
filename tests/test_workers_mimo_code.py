"""Tests for the MimoCodeWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import AsyncMock

from workers.base import SubTask
from workers.mimo_code import MimoCodeWorker


def test_mimo_worker_metadata():
    """Worker advertises name + capabilities."""
    w = MimoCodeWorker()
    assert w.name == "mimo_code"
    assert "code_generate" in w.capabilities
    assert "reasoning" in w.capabilities


def test_mimo_satisfies_protocol():
    """MimoCodeWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(MimoCodeWorker(), Worker)


async def test_mimo_execute_success(monkeypatch):
    """execute() should run `mimo run <prompt>`, capture stdout, return success."""
    from unittest.mock import MagicMock

    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"hello from mimo", b""))
    fake_proc.returncode = 0

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="say hello")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from mimo"

    # Verify correct command: mimo run <prompt>
    fake_exec.assert_called_once()
    cmd_args = fake_exec.call_args[0]
    assert cmd_args[0] == "mimo"
    assert cmd_args[1] == "run"
    assert cmd_args[2] == "say hello"


async def test_mimo_execute_nonzero(monkeypatch):
    """Non-zero exit produces success=False with error."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b"oops"))
    fake_proc.returncode = 2

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="bad")
    result = await w.execute(task)

    assert result.success is False
    assert "exit 2" in result.error


async def test_mimo_execute_timeout(monkeypatch):
    """Timeout produces success=False."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="slow", timeout_sec=1)
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


async def test_mimo_execute_not_found(monkeypatch):
    """FileNotFoundError produces success=False with friendly error."""
    w = MimoCodeWorker()

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("'mimo' not found")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="hi")
    result = await w.execute(task)

    assert result.success is False
    assert "not found" in result.error.lower()


async def test_mimo_health_check_present(monkeypatch):
    """health_check returns healthy=True when mimo on PATH."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"/usr/bin/mimo\n", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


async def test_mimo_health_check_missing(monkeypatch):
    """health_check returns healthy=False when mimo not on PATH."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False