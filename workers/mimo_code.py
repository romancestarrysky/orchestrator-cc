"""MimoCodeWorker: invokes the local `mimo` CLI as a subprocess.

This is a LocalWorker Adapter following the same pattern as ClaudeCodeWorker.
Uses `mimo run <message>` for non-interactive execution.

Mimo (Xiaomi's coding agent) — uses ACP (Agent Client Protocol) like OpenCode.
"""
import asyncio

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile


class MimoCodeWorker:
    """Worker Adapter that shells out to the `mimo` CLI."""

    name = "mimo_code"
    capabilities = {"code_generate", "reasoning"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.95, "reasoning": 0.70, "long_context": 0.50},
        cost_tier="cheap",
        latency_tier="fast",
        best_for=["mathematical code", "algorithmic problems", "complex algorithms"],
        model="mimo-7b",
    )

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                "mimo",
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
                error="`mimo` CLI not found on PATH",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"mimo exit {proc.returncode}: {stderr.decode(errors='replace')}",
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
                "mimo",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            return HealthStatus(healthy=False, detail="`mimo` not on PATH")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(MimoCodeWorker(), Worker), "MimoCodeWorker must satisfy Worker Protocol"