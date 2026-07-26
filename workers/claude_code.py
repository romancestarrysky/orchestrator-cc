"""ClaudeCodeWorker: invokes the local `claude` CLI as a subprocess.

This is a LocalWorker Adapter. The orchestrator treats it like any other Worker;
the subprocess boundary is invisible to the rest of the system.
"""
import asyncio

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile


class ClaudeCodeWorker:
    """Worker Adapter that shells out to the `claude` CLI."""

    name = "claude_code"
    capabilities = {"code_generate", "reasoning", "long_context"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.78, "reasoning": 0.86, "long_context": 0.80},
        cost_tier="expensive",
        latency_tier="medium",
        best_for=["complex reasoning", "long-context code review", "balanced general tasks"],
        model="claude-opus-4.5",
    )

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                "claude",
                "-p",
                task.prompt,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=task.timeout_sec
            )
        except asyncio.TimeoutError:
            return WorkerResult(
                success=False,
                output="",
                error=f"timeout after {task.timeout_sec}s",
            )
        except FileNotFoundError:
            return WorkerResult(
                success=False,
                output="",
                error="`claude` CLI not found on PATH",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"claude exit {proc.returncode}: {stderr.decode(errors='replace')}",
            )

        return WorkerResult(
            success=True,
            output=stdout.decode(errors="replace"),
            metadata={"returncode": proc.returncode},
        )

    async def health_check(self) -> HealthStatus:
        try:
            proc = await asyncio.create_subprocess_exec(
                "which",
                "claude",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            return HealthStatus(healthy=False, detail="`claude` not on PATH")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(ClaudeCodeWorker(), Worker), "ClaudeCodeWorker must satisfy Worker Protocol"