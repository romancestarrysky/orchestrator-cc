"""OpenCodeWorker: invokes the local `opencode` CLI as a subprocess.

This is a LocalWorker Adapter following the same pattern as ClaudeCodeWorker.
Uses `opencode run <message>` for non-interactive execution.
"""
import asyncio

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile


class OpenCodeWorker:
    """Worker Adapter that shells out to the `opencode` CLI."""

    name = "opencode"
    capabilities = {"code_generate", "reasoning"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.92, "reasoning": 0.65, "long_context": 0.50},
        cost_tier="free",
        latency_tier="fast",
        best_for=["quick code generation", "fast iteration", "simple scripts"],
        model="qwen2.5-coder-7b",
    )

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                "opencode",
                "run",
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
                error="`opencode` CLI not found on PATH",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"opencode exit {proc.returncode}: {stderr.decode(errors='replace')}",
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
                "opencode",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            return HealthStatus(healthy=False, detail="`opencode` not on PATH")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(OpenCodeWorker(), Worker), "OpenCodeWorker must satisfy Worker Protocol"