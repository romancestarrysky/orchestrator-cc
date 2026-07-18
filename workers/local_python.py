"""LocalPythonWorker: actually executes Python scripts.

Capability: `code_execute` — distinct from Claude's `code_generate`.

Safety:
- Script extracted from <script>...</script> tags in prompt (or entire prompt)
- Size limit (100KB) — rejects huge scripts
- Script written to configurable temp file (default /tmp/orch_script.py)
- Subprocess with task.timeout_sec
- Captures stdout/stderr/exit code
- Python interpreter must be on PATH

Not a true sandbox — relies on Python interpreter + user awareness. Phase 3
should add a real sandbox (RestrictedPython, subprocess in container, etc.).
"""
import asyncio
import re
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult

SCRIPT_PATTERN = re.compile(r"<script>\s*(.*?)\s*</script>", re.DOTALL)
MAX_SCRIPT_SIZE = 100_000  # 100KB
DEFAULT_SCRIPT_PATH = Path("/tmp/orch_script.py")


class LocalPythonWorker:
    """Worker Adapter that executes a Python script via subprocess and returns stdout."""

    name = "local_python"
    capabilities = {"code_execute"}

    def __init__(self, script_path: Path | str = DEFAULT_SCRIPT_PATH):
        self.script_path = Path(script_path)

    def _extract_script(self, prompt: str) -> str:
        """Extract Python script from <script>...</script> tags.

        If no tags, return the entire prompt (assumes it's a script).
        """
        match = SCRIPT_PATTERN.search(prompt)
        return match.group(1) if match else prompt

    async def execute(self, task: SubTask) -> WorkerResult:
        script = self._extract_script(task.prompt)

        # Safety: size check
        if len(script) > MAX_SCRIPT_SIZE:
            return WorkerResult(
                success=False,
                output="",
                error=f"script too large: {len(script)} bytes (max {MAX_SCRIPT_SIZE})",
            )

        # Write script to file
        try:
            self.script_path.write_text(script)
        except OSError as e:
            return WorkerResult(
                success=False,
                output="",
                error=f"failed to write script: {e}",
            )

        # Execute
        try:
            proc = await asyncio.create_subprocess_exec(
                "python",
                str(self.script_path),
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
                error="`python` not found on PATH",
            )

        if proc.returncode != 0:
            return WorkerResult(
                success=False,
                output=stdout.decode(errors="replace"),
                error=f"exit {proc.returncode}: {stderr.decode(errors='replace')}",
            )

        return WorkerResult(
            success=True,
            output=stdout.decode(errors="replace"),
            metadata={"returncode": proc.returncode, "script_path": str(self.script_path)},
        )

    async def health_check(self) -> HealthStatus:
        try:
            proc = await asyncio.create_subprocess_exec(
                "which",
                "python",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            return HealthStatus(healthy=False, detail="python not on PATH")
        except (OSError, asyncio.SubprocessError) as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(LocalPythonWorker(), Worker), "LocalPythonWorker must satisfy Worker Protocol"