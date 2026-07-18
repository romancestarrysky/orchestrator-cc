"""End-to-end test for Phase 1: full DAG run with real Workers.

This test requires:
- `claude` CLI on PATH (skip if not present)
- vLLM running at http://localhost:8000/v1 (skip if not present)
- /tmp/sample.csv present (or copy from outputs/sample.csv)

Mark as integration: pytest -m integration
"""
import asyncio
import shutil
from pathlib import Path

import pytest

from entrypoints.cli import CSV_REPORT_DAG, build_router, interpolate_context
from routing.capability_router import CapabilityRouter
from workers.base import WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


pytestmark = pytest.mark.integration


@pytest.fixture
def sample_csv(tmp_path):
    src = Path("outputs/sample.csv")
    if not src.exists():
        pytest.skip("outputs/sample.csv missing — create from plan template")
    dst = tmp_path / "sample.csv"
    shutil.copy(src, dst)
    return dst


@pytest.fixture
def skip_if_no_workers():
    """Skip if neither claude CLI nor vLLM are reachable."""
    claude = ClaudeCodeWorker()
    vllm = LocalVllmQwenWorker()
    claude_ok = asyncio.run(claude.health_check()).healthy
    vllm_ok = asyncio.run(vllm.health_check()).healthy
    if not (claude_ok or vllm_ok):
        pytest.skip("No Workers reachable (need claude CLI or local vLLM)")


async def test_e2e_csv_to_report(skip_if_no_workers, sample_csv):
    """Full DAG run: write_script → execute_script → format_report."""
    # Verify the general capability (needed for format_report) is reachable.
    # ClaudeCodeWorker covers code/reasoning/long_context but NOT general;
    # LocalVllmQwenWorker covers general. So vLLM must be up for the full DAG.
    vllm = LocalVllmQwenWorker()
    if not (await vllm.health_check()).healthy:
        pytest.skip("Local vLLM unreachable — format_report node requires `general` capability")

    router = build_router()
    results = await _run_dag_async(CSV_REPORT_DAG, router)

    # Verify all nodes completed
    assert set(results.keys()) == {"write_script", "execute_script", "format_report"}

    # Verify final report is non-trivial
    final = results["format_report"].output
    assert len(final) > 100, f"Report too short: {len(final)} chars"
    assert "Alice" in final or "name" in final.lower(), "Report doesn't reference the CSV data"


async def _run_dag_async(dag, router):
    """Inline copy of entrypoints.cli.run_dag to avoid sys.exit on failure."""
    results: dict[str, WorkerResult] = {}
    completed = set()

    for node in dag:
        for dep in node.depends_on:
            assert dep in completed

        interpolated_prompt = interpolate_context(node.task.prompt, results)
        from dataclasses import replace
        task = replace(node.task, prompt=interpolated_prompt)

        worker = router.route(task)
        result = await worker.execute(task)
        assert result.success, f"{task.id} failed: {result.error}"
        results[task.id] = result
        completed.add(task.id)

    return results