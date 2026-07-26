"""OpenClawWorker: invokes the OpenClaw agent CLI as a subprocess.

CLI signature (from Task 1.1):
    openclaw infer model run --model <provider/model> --prompt <text> --json --local
"""
import asyncio
import os
import shutil
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_OPENCLAW_MODEL = "anthropic/claude-opus-4"


def _auto_detect_openclaw() -> str | None:
    """Return path to openclaw binary or None."""
    return os.environ.get("OPENCLAW_CLI") or shutil.which("openclaw")


class OpenClawWorker:
    """Worker Adapter that shells out to the OpenClaw CLI."""

    name = "openclaw"
    capabilities = {"code_generate", "reasoning", "long_context"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.65, "reasoning": 0.85, "long_context": 0.95},
        cost_tier="cheap",
        latency_tier="medium",
        best_for=["long-context analysis", "document summarization", "cross-domain reasoning"],
        model="agnes-various",
    )

    def __init__(self, openclaw_cli: str | None = None, model: str | None = None):
        self.openclaw_cli = openclaw_cli or _auto_detect_openclaw()
        self.model = model or os.environ.get("OPENCLAW_MODEL", DEFAULT_OPENCLAW_MODEL)

    async def execute(self, task: SubTask) -> WorkerResult:
        if not self.openclaw_cli:
            return WorkerResult(
                success=False, output="",
                error="openclaw CLI not found (set OPENCLAW_CLI or install on PATH)",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                self.openclaw_cli,
                "infer", "model", "run",
                "--model", self.model,
                "--prompt", task.prompt,
                "--json", "--local",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=task.timeout_sec
            )
        except asyncio.TimeoutError:
            return WorkerResult(
                success=False, output="",
                error=f"timeout after {task.timeout_sec}s",
            )
        except FileNotFoundError as e:
            return WorkerResult(
                success=False, output="",
                error=f"openclaw CLI not found: {e}",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False, output="",
                error=f"openclaw exit {proc.returncode}: {stderr.decode(errors='replace')}",
            )

        return WorkerResult(
            success=True,
            output=stdout.decode(errors="replace"),
            metadata={"returncode": proc.returncode, "openclaw_cli": self.openclaw_cli,
                      "model": self.model},
        )

    async def health_check(self) -> HealthStatus:
        if not self.openclaw_cli:
            return HealthStatus(healthy=False, detail="openclaw CLI not on PATH")
        cli_path = Path(self.openclaw_cli)
        if not cli_path.exists():
            return HealthStatus(healthy=False, detail=f"openclaw CLI not found at {self.openclaw_cli}")
        return HealthStatus(healthy=True)


assert isinstance(OpenClawWorker(), Worker), "OpenClawWorker must satisfy Worker Protocol"