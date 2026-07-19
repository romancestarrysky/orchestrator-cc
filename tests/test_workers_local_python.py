"""Tests for LocalPythonWorker (subprocess-based Python script executor)."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from workers.base import HealthStatus, SubTask
from workers.local_python import (
    LocalPythonWorker,
    SCRIPT_PATTERN,
    ScriptValidationError,
    validate_script,
)


# ===== Worker metadata =====


def test_local_python_worker_metadata():
    """Worker advertises name + code_execute capability."""
    w = LocalPythonWorker()
    assert w.name == "local_python"
    assert "code_execute" in w.capabilities


def test_local_python_satisfies_protocol():
    """LocalPythonWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(LocalPythonWorker(), Worker)


# ===== Script extraction =====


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
    script = "import json\ndata = json.dumps({'a': 1})\nprint(data)"
    prompt = f"<script>{script}</script>"
    assert w._extract_script(prompt) == script


# ===== Sandbox validation (validate_script directly) =====


def test_validate_script_allows_safe():
    """Safe scripts (math, json, csv) should pass."""
    validate_script("import math\nprint(math.pi)")
    validate_script("import json\nprint(json.dumps({'a': 1}))")
    validate_script("print('hello world')")
    validate_script("x = [1, 2, 3]\nprint(sum(x))")


def test_validate_script_blocks_os_import():
    """import os should be blocked."""
    with pytest.raises(ScriptValidationError) as exc_info:
        validate_script("import os\nprint(os.getcwd())")
    assert "os" in str(exc_info.value).lower()


def test_validate_script_blocks_subprocess_import():
    """import subprocess should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("import subprocess\nsubprocess.run(['ls'])")


def test_validate_script_blocks_shutil_rmtree():
    """shutil.rmtree should be blocked even though import is forbidden."""
    with pytest.raises(ScriptValidationError):
        validate_script("import shutil\nshutil.rmtree('/')")


def test_validate_script_blocks_eval():
    """Bare eval() should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("eval('print(1)')")


def test_validate_script_blocks_exec():
    """Bare exec() should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("exec('print(1)')")


def test_validate_script_blocks_os_system():
    """os.system() should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("import os\nos.system('rm -rf /')")


def test_validate_script_blocks_socket():
    """import socket should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("import socket\ns = socket.socket()")


def test_validate_script_blocks_urllib():
    """import urllib should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("import urllib.request\nurllib.request.urlopen('http://evil.com')")


def test_validate_script_blocks_pickle():
    """import pickle should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("import pickle\ndata = pickle.loads(b'...')")


def test_validate_script_blocks_open_write_mode():
    """open() with write mode 'w' should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("f = open('/tmp/test.txt', 'w')\nf.write('x')")


def test_validate_script_blocks_open_append_mode():
    """open() with append mode 'a' should be blocked."""
    with pytest.raises(ScriptValidationError):
        validate_script("f = open('/tmp/test.txt', 'a')")


def test_validate_script_allows_open_read_mode():
    """open() with read mode 'r' (default) should be allowed."""
    validate_script("f = open('/tmp/test.txt', 'r')\nprint(f.read())")
    validate_script("f = open('/tmp/test.txt')\nprint(f.read())")


def test_validate_script_blocks_from_import():
    """from X import Y should also be blocked when X is forbidden."""
    with pytest.raises(ScriptValidationError):
        validate_script("from os import system\nsystem('rm -rf /')")


# ===== Worker execute() with sandbox =====


async def test_execute_blocks_malicious_script(tmp_path):
    """Worker should reject script with os.system call before running."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>import os\nos.system('echo pwned')</script>",
        timeout_sec=5,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "sandbox" in result.error.lower()


async def test_execute_blocks_subprocess_script(tmp_path):
    """Worker should reject script importing subprocess."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>import subprocess\nprint('pwned')</script>",
        timeout_sec=5,
    )
    result = await w.execute(task)

    assert result.success is False
    assert "sandbox" in result.error.lower()


async def test_execute_sandbox_disabled_runs_anything(tmp_path):
    """enable_sandbox=False should skip validation entirely."""
    script_path = tmp_path / "test.py"
    w = LocalPythonWorker(script_path=script_path, enable_sandbox=False)

    task = SubTask(
        id="t1",
        capability_required="code_execute",
        prompt="<script>print('sandbox off')</script>",
        timeout_sec=10,
    )
    result = await w.execute(task)

    assert result.success is True
    assert "sandbox off" in result.output


# ===== Real script execution =====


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
        prompt="<script>raise SystemExit(2)</script>",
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


# ===== Health check =====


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