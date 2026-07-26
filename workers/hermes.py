"""HermesWorker: invokes the Hermes Agent CLI as a subprocess.

Hermes is a multi-LLM agent with tool calling. Uses `--query` flag for
non-interactive single-query execution.

CLI: python /home/morgan/hermes-agent/cli.py --query "<prompt>"
"""
import asyncio
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_HERMES_CLI = "/home/morgan/hermes-agent/cli.py"


class HermesWorker:
    """Worker Adapter that shells out to the Hermes Agent CLI."""

    name = "hermes"
    capabilities = {"code_generate", "reasoning", "long_context"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.72, "reasoning": 0.82, "long_context": 0.78},
        cost_tier="medium",
        latency_tier="medium",
        best_for=["general-purpose tasks", "conversational analysis"],
        model="gpt-4.1",
    )

    def __init__(self, hermes_cli: str | Path = DEFAULT_HERMES_CLI):
        self.hermes_cli = str(hermes_cli)

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                "python",
                self.hermes_cli,
                "--query", task.prompt,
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
        except FileNotFoundError as e:
            return WorkerResult(
                success=False,
                output="",
                error=f"hermes CLI not found: {e}",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"hermes exit {proc.returncode}: {stderr.decode(errors='replace')}",
            )

        return WorkerResult(
            success=True,
            output=stdout.decode(errors="replace"),
            metadata={"returncode": proc.returncode, "hermes_cli": self.hermes_cli},
        )

    async def health_check(self) -> HealthStatus:
        # Hermes is healthy if its CLI script exists
        cli_path = Path(self.hermes_cli)
        if not cli_path.exists():
            return HealthStatus(healthy=False, detail=f"hermes CLI not found at {self.hermes_cli}")
        return HealthStatus(healthy=True)


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(HermesWorker(), Worker), "HermesWorker must satisfy Worker Protocol"