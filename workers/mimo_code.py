"""MimoCodeWorker: invokes the local `mimo` CLI as a subprocess.

Mimo (Xiaomi's coding agent) — uses ACP (Agent Client Protocol) like OpenCode.
Uses `mimo run <message>` for non-interactive execution.

Note: MimoCode free tier may have expired. Health check detects
"credits" / "quota" / "expired" patterns in stderr/exit codes and
marks the worker unhealthy so the router skips it.
"""
import asyncio
import re

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile


# Patterns that indicate credits / quota / payment issues. Case-insensitive
# (combined string is .lower()ed before matching).
_CREDITS_PATTERNS = [
    r"credits?\s+(expired|exhausted|insufficient|used\s+up|ran\s+out)",
    r"quota\s+(exceeded|exhausted|reached)",
    r"payment\s+required",
    r"please\s+(purchase|upgrade|top\s+up|add\s+credits)",
    r"free\s+tier\s+(ended|expired|limit\s+reached)",
    r"rate\s+limit\s+exceeded",
    r"insufficient\s+(balance|funds|credits)",
]


def _detect_credits_error(stderr: str, stdout: str = "") -> bool:
    """Return True if stderr/stdout indicates credits/quota/payment issue.

    Combines stderr + stdout (case-insensitive) and tests against the
    compiled regex patterns. Used by both health_check() (probe stage)
    and execute() (fast-fail on real call).
    """
    combined = (stderr + "\n" + stdout).lower()
    return any(re.search(pat, combined) for pat in _CREDITS_PATTERNS)


class MimoCodeWorker:
    """Worker Adapter that shells out to the `mimo` CLI."""

    name = "mimo_code"
    capabilities = {"code_generate", "reasoning"}
    profile = WorkerProfile(
        # Lowered scores — MimoCode is paid-only now, shouldn't be first pick.
        # OpenFugu / Hermes / OpenClaw score higher for code_generate, so
        # MimoCode only gets chosen when those are unhealthy AND this one
        # appears healthy (e.g., credits restored).
        strengths={
            "code_generate": 0.70,
            "reasoning": 0.65,
            "long_context": 0.40,
        },
        cost_tier="cheap",
        latency_tier="fast",
        best_for=["mathematical code", "algorithmic problems", "complex algorithms"],
        model="mimo-v2.5-pro",
    )

    def __init__(self, mimo_cli: str | None = None):
        """Create MimoCodeWorker.

        Args:
            mimo_cli: Path to the mimo CLI binary. Defaults to "mimo"
                (PATH lookup). Override for tests / sandboxed envs.
        """
        self.mimo_cli = mimo_cli or "mimo"

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            proc = await asyncio.create_subprocess_exec(
                self.mimo_cli,
                "run",
                task.prompt,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            # Single wait_for — `proc.communicate()` drains both streams and
            # is what we want; credits errors come back within seconds.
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
                error=f"`{self.mimo_cli}` CLI not found on PATH",
            )

        stderr_str = stderr.decode(errors="replace")
        stdout_str = stdout.decode(errors="replace")

        # Fast-fail on credits/quota errors (no need to wait for full timeout).
        if _detect_credits_error(stderr_str, stdout_str):
            snippet = stderr_str[:200] or stdout_str[:200]
            return WorkerResult(
                success=False,
                output="",
                error=f"mimo credits/quota issue: {snippet}",
                metadata={"credits_exhausted": True},
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output="",
                error=f"mimo exit {proc.returncode}: {stderr_str}",
            )

        return WorkerResult(
            success=True,
            output=stdout_str,
            metadata={"returncode": proc.returncode},
        )

    async def health_check(self) -> HealthStatus:
        """Check if `mimo` is available AND has credits.

        Two-stage check:
        1. PATH check (fast — `which mimo`)
        2. Quick probe invocation with 15s timeout — `mimo run ping`.
           Inspects stderr/stdout for credits/quota patterns and returns
           unhealthy if found. Otherwise returns healthy (even if
           returncode != 0, since transient errors are tolerable).
        """
        # Stage 1: PATH check
        try:
            proc = await asyncio.create_subprocess_exec(
                "which", self.mimo_cli,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode != 0:
                return HealthStatus(healthy=False, detail=f"`{self.mimo_cli}` not on PATH")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=str(e))

        # Stage 2: Probe with timeout
        try:
            proc = await asyncio.create_subprocess_exec(
                self.mimo_cli, "run", "ping",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=15.0
                )
            except asyncio.TimeoutError:
                proc.kill()
                # Drain so the process actually dies (kill is async-friendly
                # but communicate() ensures we don't leak the handle).
                try:
                    await proc.communicate()
                except Exception:
                    pass
                return HealthStatus(healthy=False, detail="mimo probe timed out (>15s)")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=f"mimo probe failed: {e}")

        stderr_str = stderr.decode(errors="replace")
        stdout_str = stdout.decode(errors="replace")

        # Credits/quota detected → unhealthy (router skips automatically)
        if _detect_credits_error(stderr_str, stdout_str):
            return HealthStatus(
                healthy=False,
                detail="mimo credits/quota exhausted — see execute() error or buy credits",
            )

        # Probe ran without credits errors → healthy (regardless of exit code,
        # since non-zero may be transient or just "ping not understood")
        return HealthStatus(
            healthy=True,
            detail=f"probe exit={proc.returncode}",
        )


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(MimoCodeWorker(), Worker), "MimoCodeWorker must satisfy Worker Protocol"