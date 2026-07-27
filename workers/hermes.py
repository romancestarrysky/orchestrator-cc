"""HermesWorker: invokes the Hermes Agent CLI as a subprocess.

Hermes is a multi-LLM agent with tool calling. Uses `--query` flag for
non-interactive single-query execution.

CLI: python /home/morgan/hermes-agent/cli.py --query "<prompt>"

NOTE: `--quiet --compact` flags suppress the ASCII-art TUI banner. The
"Unknown toolsets: ..." warning still leaks to stderr; we filter that
line from the output post-process.

As of 2026-07-28 the default Hermes model (agnes-2.0-flash) is not
recognized by any configured provider — every call returns HTTP 400.
health_check() detects this by running a tiny probe and returns
unhealthy with the actual error, so the router will skip Hermes until
the provider config is fixed.
"""
import asyncio
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_HERMES_CLI = "/home/morgan/hermes-agent/cli.py"

# Short probe prompt — we don't care about the answer, only that the
# call doesn't crash with a provider/auth error.
_HEALTH_PROBE = "ping"
_HEALTH_TIMEOUT = 30  # seconds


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
                "--quiet",
                "--compact",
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

        stdout_data = stdout.decode(errors="replace").strip()
        stderr_data = stderr.decode(errors="replace").strip()

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"hermes exit {proc.returncode}: {stderr_data[:500]}",
            )

        # Filter "Warning:" / "Unknown toolsets:" / "session_id:" lines from
        # stdout — these are stderr leaks + the auto-printed session ID.
        # If the entire response was warnings, fall back to a sentinel so
        # callers don't get an empty output (which looks like a hang).
        output = stdout_data
        if output:
            lines = output.split("\n")
            filtered = [
                l for l in lines
                if not l.lower().startswith(("warning:", "unknown toolsets", "session_id:"))
            ]
            output = "\n".join(filtered).strip()

        return WorkerResult(
            success=True,
            output=output or "(no output — hermes call completed without text response)",
            metadata={"returncode": proc.returncode, "hermes_cli": self.hermes_cli,
                      "had_stderr": bool(stderr_data)},
        )

    async def health_check(self) -> HealthStatus:
        """Probe Hermes with a tiny query and report based on real response.

        Returns unhealthy if:
        - The CLI script doesn't exist.
        - The probe returns an error (provider/auth/model not configured).
        - The probe returns no output at all (likely silent auth failure).
        """
        cli_path = Path(self.hermes_cli)
        if not cli_path.exists():
            return HealthStatus(healthy=False, detail=f"hermes CLI not found at {self.hermes_cli}")

        try:
            proc = await asyncio.create_subprocess_exec(
                "python",
                self.hermes_cli,
                "--query", _HEALTH_PROBE,
                "--quiet", "--compact",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=_HEALTH_TIMEOUT,
            )
        except (asyncio.TimeoutError, FileNotFoundError, OSError) as e:
            return HealthStatus(healthy=False, detail=f"hermes probe failed: {e}")

        if proc.returncode != 0:
            stderr_tail = stderr.decode(errors="replace").strip()[-300:]
            return HealthStatus(
                healthy=False,
                detail=f"hermes exit {proc.returncode}: {stderr_tail}",
            )

        stdout_data = stdout.decode(errors="replace").strip()
        # No stdout at all = likely silent auth/provider failure.
        if not stdout_data:
            return HealthStatus(
                healthy=False,
                detail="hermes returned empty output (provider/auth/model likely misconfigured)",
            )

        return HealthStatus(healthy=True)


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(HermesWorker(), Worker), "HermesWorker must satisfy Worker Protocol"