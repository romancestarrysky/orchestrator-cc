"""LocalPythonWorker: actually executes Python scripts.

Capability: `code_execute` — distinct from Claude's `code_generate`.

Safety (Phase 2):
- Script extracted from <script>...</script> tags in prompt (or entire prompt)
- Size limit (100KB) — rejects huge scripts
- **AST sandbox** — rejects scripts containing forbidden imports/calls
- Script written to configurable temp file (default /tmp/orch_script.py)
- Subprocess with task.timeout_sec
- Captures stdout/stderr/exit code
- Python interpreter must be on PATH

Sandbox is AST-based blacklist (not a true sandbox). Phase 3 could add
RestrictedPython or container-based isolation for stronger guarantees.
"""
import ast
import asyncio
import re
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

SCRIPT_PATTERN = re.compile(r"<script>\s*(.*?)\s*</script>", re.DOTALL)
MAX_SCRIPT_SIZE = 100_000  # 100KB
DEFAULT_SCRIPT_PATH = Path("/tmp/orch_script.py")

# AST sandbox blacklist
# Module imports we refuse entirely (modules with side effects or dangerous APIs)
FORBIDDEN_MODULES = frozenset({
    "os", "subprocess", "shutil", "socket", "urllib", "urllib2", "urllib3",
    "requests", "httpx", "http", "http.client", "importlib", "ctypes",
    "ctypes.util", "pickle", "shelve", "marshal", "code", "codeop",
    "pty", "fcntl", "pwd", "grp", "resource", "sys", "signal", "atexit",
    "multiprocessing", "threading", "subprocess",
})

# (module, attribute) pairs we refuse, even if the module import is allowed
FORBIDDEN_ATTR_ACCESS = frozenset({
    ("os", "system"), ("os", "popen"), ("os", "execv"), ("os", "execve"),
    ("os", "execvp"), ("os", "execvpe"), ("os", "spawn"), ("os", "spawnv"),
    ("os", "spawnve"), ("os", "remove"), ("os", "unlink"), ("os", "rmdir"),
    ("os", "removedirs"), ("os", "rename"), ("os", "renames"), ("os", "replace"),
    ("os", "chmod"), ("os", "chown"), ("os", "kill"), ("os", "killpg"),
    ("os", "system"),
    ("shutil", "rmtree"), ("shutil", "move"), ("shutil", "copy"),
    ("pathlib", "Path.unlink"), ("pathlib", "Path.rmdir"),
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"),
    ("builtins", "__import__"),
})

# Bare function calls we refuse (no attribute access)
FORBIDDEN_BUILTINS = frozenset({"eval", "exec", "compile", "__import__"})

# File open modes we refuse (write modes)
FORBIDDEN_OPEN_MODES = frozenset({"w", "a", "x", "wb", "ab", "xb", "w+", "a+", "x+", "r+"})


class ScriptValidationError(Exception):
    """Raised when a script fails the AST sandbox check."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        super().__init__(f"script blocked by sandbox: {'; '.join(violations)}")


def validate_script(script: str) -> None:
    """Parse script as AST and check for forbidden patterns.

    Raises ScriptValidationError if any violations found.
    """
    try:
        tree = ast.parse(script, filename="<submitted>")
    except SyntaxError as e:
        raise ScriptValidationError([f"syntax error: {e}"])

    violations: list[str] = []
    for node in ast.walk(tree):
        # Check imports: `import X` and `from X import Y`
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    violations.append(f"import {alias.name} not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    violations.append(f"from {node.module} import ... not allowed")

        # Check function calls
        elif isinstance(node, ast.Call):
            # Direct function call: eval(...), exec(...), open(...)
            if isinstance(node.func, ast.Name):
                func_name = node.func.id

                # Block dangerous builtins
                if func_name in FORBIDDEN_BUILTINS:
                    violations.append(f"call to {func_name}() not allowed")

                # Block open() with write modes
                if func_name == "open" and node.args:
                    mode_arg = node.args[1] if len(node.args) >= 2 else None
                    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
                        if mode_arg.value in FORBIDDEN_OPEN_MODES:
                            violations.append(
                                f"open(mode={mode_arg.value!r}) not allowed (write modes blocked)"
                            )

            # Attribute call: os.system(...), shutil.rmtree(...)
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in FORBIDDEN_ATTR_ACCESS:
                        violations.append(f"call to {pair[0]}.{pair[1]}() not allowed")

    if violations:
        raise ScriptValidationError(violations)


class LocalPythonWorker:
    """Worker Adapter that executes a Python script via subprocess and returns stdout."""

    name = "local_python"
    capabilities = {"code_execute"}
    profile = WorkerProfile(
        strengths={"code_execute": 0.90},
        cost_tier="free",
        latency_tier="fast",
        best_for=["sandboxed script execution"],
        model="sandbox",
    )

    def __init__(
        self,
        script_path: Path | str = DEFAULT_SCRIPT_PATH,
        enable_sandbox: bool = True,
    ):
        self.script_path = Path(script_path)
        self.enable_sandbox = enable_sandbox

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

        # Safety: AST sandbox
        if self.enable_sandbox:
            try:
                validate_script(script)
            except ScriptValidationError as e:
                return WorkerResult(
                    success=False,
                    output="",
                    error=f"sandbox blocked script: {e}",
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