"""Tests for the HermesWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import MagicMock

from workers.base import SubTask
from workers.hermes import HermesWorker, DEFAULT_HERMES_CLI


def test_hermes_worker_metadata():
    """Worker advertises name + capabilities."""
    w = HermesWorker()
    assert w.name == "hermes"
    assert "code_generate" in w.capabilities
    assert "reasoning" in w.capabilities


def test_hermes_satisfies_protocol():
    """HermesWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(HermesWorker(), Worker)


def test_hermes_default_cli_path():
    """Default CLI path points to hermes-agent/cli.py."""
    w = HermesWorker()
    assert w.hermes_cli == DEFAULT_HERMES_CLI
    assert w.hermes_cli == "/home/morgan/hermes-agent/cli.py"


def test_hermes_custom_cli_path():
    """Constructor accepts custom CLI path."""
    w = HermesWorker(hermes_cli="/custom/path/hermes-cli.py")
    assert w.hermes_cli == "/custom/path/hermes-cli.py"


async def test_hermes_execute_success(monkeypatch):
    """execute() should run `python <cli> --query <prompt>`, capture stdout."""
    from unittest.mock import AsyncMock, MagicMock

    w = HermesWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"hello from hermes", b""))
    fake_proc.returncode = 0

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="reasoning", prompt="think about things")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from hermes"
    assert result.error is None

    # Verify the right command was invoked
    fake_exec.assert_called_once()
    cmd_args = fake_exec.call_args[0]
    assert cmd_args[0] == "python"
    assert cmd_args[1] == "/home/morgan/hermes-agent/cli.py"
    assert cmd_args[2] == "--query"
    assert cmd_args[3] == "think about things"


async def test_hermes_execute_nonzero_returncode(monkeypatch):
    """Non-zero exit should produce success=False with error message."""
    from unittest.mock import AsyncMock, MagicMock

    w = HermesWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b"api error"))
    fake_proc.returncode = 1

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="reasoning", prompt="bad")
    result = await w.execute(task)

    assert result.success is False
    assert "exit 1" in result.error


async def test_hermes_execute_timeout(monkeypatch):
    """Timeout should produce success=False with timeout error."""
    from unittest.mock import AsyncMock, MagicMock

    w = HermesWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="reasoning", prompt="slow", timeout_sec=1)
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


async def test_hermes_execute_python_not_found(monkeypatch):
    """If python not on PATH, return error."""
    w = HermesWorker()

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'python'")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="reasoning", prompt="hi")
    result = await w.execute(task)

    assert result.success is False
    assert "not found" in result.error.lower() or "no such file" in result.error.lower()


async def test_hermes_health_check_cli_exists(tmp_path):
    """health_check returns healthy=True when CLI file exists."""
    fake_cli = tmp_path / "hermes-cli.py"
    fake_cli.write_text("# fake hermes cli")
    w = HermesWorker(hermes_cli=str(fake_cli))

    status = await w.health_check()
    assert status.healthy is True


async def test_hermes_health_check_cli_missing():
    """health_check returns healthy=False when CLI file does not exist."""
    w = HermesWorker(hermes_cli="/nonexistent/path/hermes.py")

    status = await w.health_check()
    assert status.healthy is False
    assert "not found" in status.detail.lower()