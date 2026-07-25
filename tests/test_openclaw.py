"""Tests for the OpenClawWorker (subprocess-based LocalWorker)."""
import asyncio
from pathlib import Path
import pytest
from workers.openclaw import OpenClawWorker
from workers.base import SubTask, WorkerResult


@pytest.fixture
def fake_openclaw(tmp_path: Path):
    """Create a fake openclaw binary that echoes 'OK <args>'."""
    bin_path = tmp_path / "openclaw"
    bin_path.write_text(
        "#!/bin/bash\necho \"OK $@\"\n"
    )
    bin_path.chmod(0o755)
    return str(bin_path)


@pytest.mark.asyncio
async def test_openclaw_executes_subprocess(fake_openclaw):
    worker = OpenClawWorker(openclaw_cli=fake_openclaw)
    result = await worker.execute(SubTask(
        id="t", capability_required="code_generate",
        prompt="hello", timeout_sec=10,
    ))
    assert result.success
    assert "OK" in result.output


@pytest.mark.asyncio
async def test_openclaw_filename_not_found(tmp_path):
    worker = OpenClawWorker(openclaw_cli=str(tmp_path / "nope"))
    result = await worker.execute(SubTask(
        id="t", capability_required="code_generate",
        prompt="hello", timeout_sec=10,
    ))
    assert not result.success
    assert "not found" in result.error.lower() or "no such" in result.error.lower()


@pytest.mark.asyncio
async def test_openclaw_health_check_passes(fake_openclaw):
    worker = OpenClawWorker(openclaw_cli=fake_openclaw)
    status = await worker.health_check()
    assert status.healthy