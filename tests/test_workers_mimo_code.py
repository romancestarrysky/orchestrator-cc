"""Tests for the MimoCodeWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import AsyncMock

from workers.base import SubTask
from workers.mimo_code import MimoCodeWorker, _detect_credits_error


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


def test_mimo_profile_scores_lowered_for_paid_tier():
    """code_generate and reasoning must be <= 0.75 (lower than OpenClaw 0.85)."""
    w = MimoCodeWorker()
    assert w.profile.strengths["code_generate"] <= 0.75
    assert w.profile.strengths["reasoning"] <= 0.75


def test_detect_credits_error_positive_cases():
    """All known credits/quota phrases trigger detection."""
    assert _detect_credits_error("Error: credits exhausted")
    assert _detect_credits_error("Quota exceeded for this month")
    assert _detect_credits_error("Payment required to continue")
    assert _detect_credits_error("Please purchase more credits")
    assert _detect_credits_error("Free tier limit reached")
    assert _detect_credits_error("Rate limit exceeded (429)")
    assert _detect_credits_error("Insufficient balance")
    assert _detect_credits_error("Error: credits ran out")
    # Pattern match in stdout when stderr is empty
    assert _detect_credits_error("", "free tier ended today")


def test_detect_credits_error_negative_cases():
    """Normal output does NOT trigger detection."""
    assert not _detect_credits_error("Hello world")
    assert not _detect_credits_error("SyntaxError: invalid syntax")
    assert not _detect_credits_error("")
    assert not _detect_credits_error("Some random error")
    # Credit as substring of unrelated word does NOT trigger (regex uses \\s+)
    assert not _detect_credits_error("credit card declined")


def test_mimo_cli_override_default_path():
    """Default mimo_cli arg is 'mimo' (PATH lookup)."""
    w = MimoCodeWorker()
    assert w.mimo_cli == "mimo"


def test_mimo_cli_override_explicit():
    """Constructor accepts explicit mimo_cli path for testing."""
    w = MimoCodeWorker(mimo_cli="/custom/path/mimo")
    assert w.mimo_cli == "/custom/path/mimo"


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
    # Not a credits error
    assert "credits" not in result.error.lower()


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


async def test_mimo_execute_credits_error_fast_fail(monkeypatch):
    """When stderr contains credits/quota pattern, execute() fails fast with metadata."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(
        return_value=(b"", b"Error: credits exhausted, please purchase more")
    )
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code_generate", prompt="x")
    result = await w.execute(task)

    assert result.success is False
    assert "credits" in result.error.lower() or "quota" in result.error.lower()
    assert result.metadata.get("credits_exhausted") is True


async def test_mimo_execute_uses_cli_override(monkeypatch):
    """execute() uses mimo_cli constructor arg when provided."""
    from unittest.mock import MagicMock

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"ok", b""))
    fake_proc.returncode = 0

    fake_exec = MagicMock()

    async def fake_exec_impl(*args, **kwargs):
        return fake_proc

    fake_exec.side_effect = fake_exec_impl
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    w = MimoCodeWorker(mimo_cli="/opt/mimo/bin/mimo")
    task = SubTask(id="t1", capability_required="code_generate", prompt="x")
    await w.execute(task)

    cmd_args = fake_exec.call_args[0]
    assert cmd_args[0] == "/opt/mimo/bin/mimo"


async def test_mimo_health_check_present(monkeypatch):
    """health_check returns healthy=True when mimo on PATH AND probe succeeds."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    # Stage 1: `which mimo` → /usr/bin/mimo, exit 0
    # Stage 2: `mimo run ping` → ok, exit 0
    fake_proc.communicate = AsyncMock(
        side_effect=[(b"/usr/bin/mimo\n", b""), (b"pong", b"")]
    )
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


async def test_mimo_health_check_missing(monkeypatch):
    """health_check returns healthy=False when mimo not on PATH (stage 1 fails)."""
    w = MimoCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1  # `which mimo` returns 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False


async def test_mimo_health_check_detects_credits_in_probe(monkeypatch):
    """health_check should mark unhealthy when stage-2 probe returns credits error."""
    w = MimoCodeWorker()

    calls = {"n": 0}

    async def fake_exec(*args, **kwargs):
        calls["n"] += 1
        proc = AsyncMock()
        if calls["n"] == 1:
            # Stage 1: `which mimo` → success
            proc.communicate = AsyncMock(return_value=(b"/usr/bin/mimo\n", b""))
            proc.returncode = 0
        else:
            # Stage 2: `mimo run ping` → credits error in stderr
            proc.communicate = AsyncMock(
                return_value=(b"", b"Error: credits exhausted. Please purchase more.")
            )
            proc.returncode = 2
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False
    assert "credits" in status.detail.lower() or "quota" in status.detail.lower()


async def test_mimo_health_check_probe_timeout(monkeypatch):
    """health_check should mark unhealthy when stage-2 probe times out."""
    w = MimoCodeWorker()

    calls = {"n": 0}

    async def fake_exec(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # Stage 1: PATH ok
            proc = AsyncMock()
            proc.communicate = AsyncMock(return_value=(b"/usr/bin/mimo\n", b""))
            proc.returncode = 0
            # kill() is sync on real subprocess objects — use MagicMock
            from unittest.mock import MagicMock
            proc.kill = MagicMock()
            return proc
        else:
            # Stage 2: probe hangs forever. Build a proc-like object whose
            # kill() is sync (MagicMock) and communicate() raises TimeoutError
            # on first call, then succeeds on second (after worker kills).
            from unittest.mock import MagicMock
            proc = MagicMock()
            proc.communicate = AsyncMock(
                side_effect=[asyncio.TimeoutError(), (b"", b"")]
            )
            proc.kill = MagicMock()
            proc.returncode = 0
            return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    # Patch wait_for to use a very short timeout for the test
    orig_wait_for = asyncio.wait_for

    async def short_wait_for(coro, timeout, *a, **kw):
        # Use 0.05s instead of 15.0s for test speed
        if timeout == 15.0:
            timeout = 0.05
        return await orig_wait_for(coro, timeout=timeout, *a, **kw)

    monkeypatch.setattr(asyncio, "wait_for", short_wait_for)

    status = await w.health_check()
    assert status.healthy is False
    assert "timed out" in status.detail.lower()


async def test_mimo_health_check_nonzero_probe_but_no_credits(monkeypatch):
    """Probe returning non-zero with no credits error → still healthy (transient)."""
    w = MimoCodeWorker()

    calls = {"n": 0}

    async def fake_exec(*args, **kwargs):
        calls["n"] += 1
        proc = AsyncMock()
        if calls["n"] == 1:
            proc.communicate = AsyncMock(return_value=(b"/usr/bin/mimo\n", b""))
            proc.returncode = 0
        else:
            # Non-zero exit but no credits pattern → transient
            proc.communicate = AsyncMock(return_value=(b"", b"some unrelated error"))
            proc.returncode = 3
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    # Still healthy — credits pattern is the key signal
    assert status.healthy is True