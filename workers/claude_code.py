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
        strengths={"code_generate": 0.72, "reasoning": 0.70, "long_context": 0.75},
        cost_tier="expensive",
        latency_tier="medium",
        best_for=["general tasks", "fallback when others fail"],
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
        """Verify the `claude` binary exists AND runs.

        We use `claude --version` instead of `which claude` because:
        - `which` only proves the file is on PATH; `claude --version` proves
          the binary actually executes (catches broken shebang / corrupt install).
        - `--version` is a no-API-call check, so it doesn't burn Anthropic credits.

        If `--version` succeeds but a real prompt fails (e.g. expired API
        key), execute() will surface that error and the discussion loop
        will fall back to the next-best candidate.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "claude",
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=10,
            )
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            err_tail = stderr.decode(errors="replace").strip()[-200:]
            return HealthStatus(healthy=False, detail=f"claude --version failed: {err_tail}")
        except (OSError, asyncio.SubprocessError, asyncio.TimeoutError) as e:
            return HealthStatus(healthy=False, detail=f"claude probe error: {e}")


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(ClaudeCodeWorker(), Worker), "ClaudeCodeWorker must satisfy Worker Protocol"