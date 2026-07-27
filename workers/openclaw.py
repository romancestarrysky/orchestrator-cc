"""OpenClawWorker: invokes the OpenClaw agent CLI as a subprocess.

CLI signature:
    openclaw infer model run --model <provider/model> --prompt <text> --json --local

OpenClaw returns a JSON envelope; we extract outputs[0].text so the
caller gets just the model response, not the metadata dump.
"""
import asyncio
import json
import os
import shutil
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

# Verified-working default as of 2026-07-28 (anthropic/claude-opus-4 used
# to be the default but requires a paid key — sensenova is the cheap
# long-context specialist that's actually wired up).
DEFAULT_OPENCLAW_MODEL = "sensenova/sensenova-6.7-flash-lite"
_HEALTH_PROBE = "ping"
_HEALTH_TIMEOUT = 60  # sensenova cold-start can be slow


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
        model="sensenova-6.7-flash-lite",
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

        # Extract the model's text from the JSON envelope. If parsing fails
        # (truncated output, non-JSON, unexpected schema) fall back to the
        # raw stdout — the caller can still see something.
        raw = stdout.decode(errors="replace").strip()
        text = _extract_text(raw) or raw

        return WorkerResult(
            success=True,
            output=text,
            metadata={"returncode": proc.returncode, "openclaw_cli": self.openclaw_cli,
                      "model": self.model},
        )

    async def health_check(self) -> HealthStatus:
        """Probe sensenova with a tiny query and report based on real response."""
        if not self.openclaw_cli:
            return HealthStatus(healthy=False, detail="openclaw CLI not on PATH")
        cli_path = Path(self.openclaw_cli)
        if not cli_path.exists():
            return HealthStatus(healthy=False, detail=f"openclaw CLI not found at {self.openclaw_cli}")

        try:
            proc = await asyncio.create_subprocess_exec(
                self.openclaw_cli,
                "infer", "model", "run",
                "--model", self.model,
                "--prompt", _HEALTH_PROBE,
                "--json", "--local",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=_HEALTH_TIMEOUT,
            )
        except (asyncio.TimeoutError, FileNotFoundError, OSError) as e:
            return HealthStatus(healthy=False, detail=f"openclaw probe failed: {e}")

        if proc.returncode != 0:
            stderr_tail = stderr.decode(errors="replace").strip()[-300:]
            return HealthStatus(
                healthy=False,
                detail=f"openclaw exit {proc.returncode}: {stderr_tail}",
            )

        raw = stdout.decode(errors="replace").strip()
        if not _extract_text(raw):
            return HealthStatus(
                healthy=False,
                detail="openclaw returned no text response (model/provider likely misconfigured)",
            )

        return HealthStatus(healthy=True)


def _extract_text(raw_json: str) -> str | None:
    """Pull outputs[0].text out of the openclaw JSON envelope.

    Returns None if the response can't be parsed (then callers fall back
    to raw stdout).
    """
    if not raw_json:
        return None
    try:
        envelope = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    outputs = envelope.get("outputs") or []
    if not outputs:
        return None
    first = outputs[0]
    text = first.get("text") if isinstance(first, dict) else None
    return text if text else None


assert isinstance(OpenClawWorker(), Worker), "OpenClawWorker must satisfy Worker Protocol"