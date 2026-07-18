"""Tests for LocalPythonWorker (subprocess-based Python script executor)."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from workers.base import HealthStatus, SubTask
from workers.local_python import LocalPythonWorker, SCRIPT_PATTERN


def test_local_python_worker_metadata():
    """Worker advertises name + code_execute capability."""
    w = LocalPythonWorker()
    assert w.name == "local_python"
    assert "code_execute" in w.capabilities


def test_local_python_satisfies_protocol():
    """LocalPythonWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(LocalPythonWorker(), Worker)


def test_extract_script_with_tags():
    """Extract script from <script>...</script> tags."""
    w = LocalPythonWorker()
    prompt = "Please run this:\n<script>\nprint('hello')\n</script>\nThanks!"
    assert w._extract_script(prompt) == "print('hello')"


def test_extract_script_without_tags():
    """If no tags, fall back to entire prompt."""
    w = LocalPythonWorker()
    assert w._extract_script("just a prompt, no script") == "just a prompt, no script"


def test_extract_script_multiline():
    """Multiline script in tags is captured fully."""
    w = LocalPythonWorker()
    script = "import sys\nprint(sys.version)\nprint('done')"
    prompt = f"<script>{script}</script>"
    assert w._extract_script(prompt) == script


async def test_execute_success(tmp_path):
    """Execute a real Python script that prints to stdout."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>print('hello world')</script>",
        timeout_sec=10,
    )
    result = await w.execute(task)

    assert result.success is True
    assert "hello world" in result.output
    assert result.error is None
    assert result.metadata["returncode"] == 0
    assert str(script_path) in result.metadata["script_path"]


async def test_execute_script_too_large(tmp_path):
    """Reject scripts exceeding 100KB size limit."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    big_script = "x = 1\n" * 20_000  # ~140KB
    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt=f"<script>{big_script}</script>",
        timeout_sec=5,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "too large" in result.error.lower()


async def test_execute_nonzero_returncode(tmp_path):
    """Script that exits non-zero should produce success=False with stderr in error."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>import sys; sys.exit(2)</script>",
        timeout_sec=5,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "exit 2" in result.error


async def test_execute_timeout(tmp_path):
    """Hanging script should produce timeout error."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>import time; time.sleep(60)</script>",
        timeout_sec=1,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


async def test_execute_no_script_tags(tmp_path):
    """If prompt has no <script> tags, treat entire prompt as script."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="print('whole prompt as script')",
        timeout_sec=10,
    )
    result = await w.execute(task)

    assert result.success is True
    assert "whole prompt as script" in result.output


async def test_execute_python_not_found(tmp_path, monkeypatch):
    """If python not on PATH, return error."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'python'")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>print('hi')</script>",
        timeout_sec=5,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "not found" in result.error.lower() or "no such file" in result.error.lower()


async def test_execute_real_csv_mean_computation(tmp_path):
    """Real-world test: execute a CSV mean-computation script."""
    import tempfile

    # Create a sample CSV
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("name,age,score\nAlice,30,85.5\nBob,25,92.0\nCharlie,35,78.5\n")

    script_path = tmp_path / "compute.py"
    w = LocalPythonWorker(script_path=script_path)

    script = f"""
import csv
with open('{csv_path}') as f:
    rows = list(csv.DictReader(f))
print('mean_age:', sum(int(r['age']) for r in rows) / len(rows))
print('mean_score:', sum(float(r['score']) for r in rows) / len(rows))
"""
    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt=f"<script>{script}</script>",
        timeout_sec=10,
    )
    result = await w.execute(task)

    assert result.success is True
    assert "mean_age:" in result.output
    assert "30.0" in result.output
    assert "mean_score:" in result.output


async def test_health_check_python_present(monkeypatch):
    """health_check returns healthy=True when python on PATH."""
    w = LocalPythonWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"/usr/bin/python\n", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


async def test_health_check_python_missing(monkeypatch):
    """health_check returns healthy=False when python not on PATH."""
    w = LocalPythonWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False