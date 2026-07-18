# AI Agent Orchestrator — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local multi-agent orchestrator (Phase 1 MVP) demonstrating end-to-end task routing across Claude Code + local Qwen via forked coze-studio.

**Architecture:** Fork `coze-dev/coze-studio` into a sibling directory → modify its Worker registration layer to accept our Python Worker Adapters → Python side implements `Worker` Protocol with two adapters (Claude Code CLI subprocess + local vLLM HTTP) → CLI drives the orchestrator.

**Tech Stack:** Go (coze-studio fork — orchestration core), Python 3.11+ (Worker Adapters, router, CLI), pytest, httpx, click.

**Spec:** `docs/superpowers/specs/2026-07-18-ai-agent-orchestrator-design.md`

**Phase 1 success criterion:** Run the e2e task in §5 of the spec ("CSV → Markdown report") end-to-end and produce a correct report file in `outputs/<timestamp>/`.

---

## File Structure

```
/home/morgan/projects/orchestrator/
├── README.md
├── .gitignore
├── coze-studio-fork/                   # ✅ Cloned + modified coze-studio (committed)
├── workers/                            # Python — Worker Adapters
│   ├── __init__.py
│   ├── base.py                         # Worker / SubTask / WorkerResult / HealthStatus
│   ├── claude_code.py                  # LocalWorker (subprocess)
│   └── local_vllm_qwen.py              # LocalWorker (HTTP)
├── routing/
│   ├── __init__.py
│   └── capability_router.py
├── entrypoints/
│   ├── __init__.py
│   └── cli.py                          # `orchestrator run "<prompt>"`
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_workers_base.py
│   ├── test_workers_claude_code.py
│   ├── test_workers_local_vllm_qwen.py
│   ├── test_capability_router.py
│   └── e2e_csv_to_report.py
├── outputs/                            # ❌ gitignored (runtime artifacts)
└── docs/
    └── superpowers/
        ├── specs/2026-07-18-ai-agent-orchestrator-design.md
        ├── plans/2026-07-18-ai-agent-orchestrator-phase1.md  ← this file
        └── research/
            └── 2026-07-18-coze-studio-worker-layer.md        # Task 6 output
```

**Cross-language boundary:** Go scheduler ↔ Python Workers via subprocess. Go spawns Python worker processes; Python returns JSON to stdout. `Worker` Protocol is language-agnostic.

---

## Task 1: Project Skeleton

**Files:**
- Create: `README.md`
- Create: `.gitignore`

- [ ] **Step 1: Write README.md**

```markdown
# AI Agent Orchestrator (Phase 1 MVP)

Local multi-agent orchestrator. Receives a natural-language task, decomposes it, routes subtasks to Worker Agents (Claude Code + local Qwen via vLLM), executes via a DAG, and merges results.

**Status:** Phase 1 MVP in progress.

**Spec:** `docs/superpowers/specs/2026-07-18-ai-agent-orchestrator-design.md`
**Plan:** `docs/superpowers/plans/2026-07-18-ai-agent-orchestrator-phase1.md`

## Quick start (Phase 1)

```bash
# After Phase 1 complete:
orchestrator run "用 Python 写一个脚本，读 /tmp/sample.csv，统计每列均值，输出 Markdown 报告"
```

## Layout

- `coze-studio-fork/` — forked coze-studio (Go scheduler, modified Worker layer)
- `workers/` — Python Worker Adapters
- `routing/` — CapabilityRouter
- `entrypoints/` — CLI
- `tests/` — pytest suite
- `docs/superpowers/` — specs, plans, research
```

- [ ] **Step 2: Write `.gitignore`**

```
outputs/
__pycache__/
*.pyc
.venv/
.env
*.log
.coverage
.pytest_cache/
```

- [ ] **Step 3: Commit**

```bash
git add README.md .gitignore
git commit -m "chore: project skeleton with README and gitignore"
```

---

## Task 2: Worker Base Interface

**Files:**
- Create: `workers/__init__.py`
- Create: `workers/base.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/test_workers_base.py`

- [ ] **Step 1: Write failing test (`tests/test_workers_base.py`)**

```python
"""Tests for the Worker Protocol contract defined in workers/base.py."""
import pytest

from workers.base import (
    HealthStatus,
    SubTask,
    WorkerResult,
)


def test_subtask_defaults():
    """SubTask should have sensible defaults for context, timeout."""
    task = SubTask(
        id="t1",
        capability_required="code",
        prompt="write hello world",
    )
    assert task.context == {}
    assert task.timeout_sec == 60


def test_worker_result_success_shape():
    """WorkerResult.success=True must have output; error must be None."""
    r = WorkerResult(success=True, output="hello")
    assert r.success is True
    assert r.output == "hello"
    assert r.error is None
    assert r.artifacts == {}


def test_worker_result_failure_shape():
    """WorkerResult.success=False must have error; output may be empty."""
    r = WorkerResult(success=False, output="", error="boom")
    assert r.success is False
    assert r.error == "boom"


def test_health_status_default_healthy():
    """HealthStatus with no args should default to healthy."""
    s = HealthStatus(healthy=True)
    assert s.detail == ""


def test_worker_protocol_is_runtime_checkable():
    """A class that implements name/capabilities/execute/health_check must satisfy Worker Protocol."""
    from workers.base import Worker

    class GoodWorker:
        name = "test_worker"
        capabilities = {"code"}

        async def execute(self, task):
            return WorkerResult(success=True, output="ok")

        async def health_check(self):
            return HealthStatus(healthy=True)

    assert isinstance(GoodWorker(), Worker)


def test_worker_protocol_rejects_incomplete():
    """A class missing execute() should NOT satisfy Worker Protocol."""
    from workers.base import Worker

    class BadWorker:
        name = "bad"
        capabilities = {"code"}
        # no execute, no health_check

    assert not isinstance(BadWorker(), Worker)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_base.py -v`
Expected: ImportError or ModuleNotFoundError because `workers/base.py` does not exist yet.

- [ ] **Step 3: Write minimal implementation (`workers/base.py`)**

```python
"""Core data types and Worker Protocol for the orchestrator.

Language-agnostic contract: any worker (Python class, subprocess shim, remote agent)
that satisfies the Worker Protocol can be plugged into the orchestrator.
"""
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class SubTask:
    """The smallest unit of work the orchestrator dispatches to a Worker."""

    id: str
    capability_required: str
    prompt: str
    context: dict[str, Any] = field(default_factory=dict)
    timeout_sec: int = 60


@dataclass
class WorkerResult:
    """What a Worker returns after executing a SubTask."""

    success: bool
    output: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class HealthStatus:
    """Result of a Worker's health_check()."""

    healthy: bool
    detail: str = ""


@runtime_checkable
class Worker(Protocol):
    """Protocol every Worker Adapter must satisfy.

    Implementations may be Python classes (LocalWorker), subprocess shims, or
    remote agents (Phase 6). The orchestrator only depends on this interface.
    """

    name: str
    capabilities: set[str]

    async def execute(self, task: SubTask) -> WorkerResult: ...

    async def health_check(self) -> HealthStatus: ...
```

- [ ] **Step 4: Create empty `workers/__init__.py`**

```python
"""Worker Adapters package."""
```

- [ ] **Step 5: Create empty `tests/__init__.py`**

```python
"""Test package."""
```

- [ ] **Step 6: Create `tests/conftest.py`**

```python
"""Pytest configuration: ensure project root is on sys.path so 'workers' is importable."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
```

- [ ] **Step 7: Run test to verify it passes**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_base.py -v`
Expected: 6 tests pass.

- [ ] **Step 8: Commit**

```bash
git add workers/ tests/
git commit -m "feat(workers): Worker Protocol with base data types"
```

---

## Task 3: claude_code Worker Adapter (subprocess)

**Files:**
- Create: `workers/claude_code.py`
- Create: `tests/test_workers_claude_code.py`

- [ ] **Step 1: Write failing test (`tests/test_workers_claude_code.py`)**

```python
"""Tests for the ClaudeCodeWorker (subprocess-based LocalWorker)."""
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from workers.base import HealthStatus, SubTask
from workers.claude_code import ClaudeCodeWorker


def test_claude_code_worker_metadata():
    """Worker advertises name + capabilities."""
    w = ClaudeCodeWorker()
    assert w.name == "claude_code"
    assert "code" in w.capabilities
    assert "reasoning" in w.capabilities


def test_claude_code_satisfies_protocol():
    """ClaudeCodeWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(ClaudeCodeWorker(), Worker)


@pytest.mark.asyncio
async def test_execute_success(monkeypatch):
    """execute() should run `claude -p <prompt>`, capture stdout, return success."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"hello output", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t1", capability_required="code", prompt="say hello")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello output"
    assert result.error is None


@pytest.mark.asyncio
async def test_execute_nonzero_returncode(monkeypatch):
    """Non-zero exit code should produce success=False with error message."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b"some error"))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t2", capability_required="code", prompt="bad prompt")
    result = await w.execute(task)

    assert result.success is False
    assert result.error is not None
    assert "exit 1" in result.error


@pytest.mark.asyncio
async def test_execute_timeout(monkeypatch):
    """asyncio.TimeoutError should produce success=False with 'timeout' error."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    task = SubTask(id="t3", capability_required="code", prompt="slow")
    task.timeout_sec = 1
    result = await w.execute(task)

    assert result.success is False
    assert "timeout" in result.error.lower()


@pytest.mark.asyncio
async def test_health_check_when_claude_present(monkeypatch):
    """health_check returns healthy=True when `which claude` succeeds."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"/usr/bin/claude\n", b""))
    fake_proc.returncode = 0

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is True


@pytest.mark.asyncio
async def test_health_check_when_claude_missing(monkeypatch):
    """health_check returns healthy=False when `which claude` fails."""
    w = ClaudeCodeWorker()

    fake_proc = AsyncMock()
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.returncode = 1

    async def fake_exec(*args, **kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    status = await w.health_check()
    assert status.healthy is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_claude_code.py -v`
Expected: ModuleNotFoundError for `workers.claude_code`.

- [ ] **Step 3: Write implementation (`workers/claude_code.py`)**

```python
"""ClaudeCodeWorker: invokes the local `claude` CLI as a subprocess.

This is a LocalWorker Adapter. The orchestrator treats it like any other Worker;
the subprocess boundary is invisible to the rest of the system.
"""
import asyncio

from .base import HealthStatus, SubTask, Worker, WorkerResult


class ClaudeCodeWorker:
    """Worker Adapter that shells out to the `claude` CLI."""

    name = "claude_code"
    capabilities = {"code", "reasoning", "long_context"}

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
        try:
            proc = await asyncio.create_subprocess_exec(
                "which",
                "claude",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                return HealthStatus(healthy=True)
            return HealthStatus(healthy=False, detail="`claude` not on PATH")
        except Exception as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(ClaudeCodeWorker(), Worker), "ClaudeCodeWorker must satisfy Worker Protocol"
```

- [ ] **Step 4: Add `pytest-asyncio` to dev dependencies (one-time setup)**

Run:
```bash
pip install pytest pytest-asyncio httpx
```

If a `requirements-dev.txt` does not exist, create it:
```bash
cat > requirements-dev.txt <<'EOF'
pytest>=8.0
pytest-asyncio>=0.23
httpx>=0.27
EOF
pip install -r requirements-dev.txt
```

- [ ] **Step 5: Add `asyncio_mode = auto` to `tests/conftest.py`**

Edit `tests/conftest.py` to add:

```python
"""Pytest configuration: ensure project root is on sys.path so 'workers' is importable."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Configure pytest-asyncio to auto-mark async tests
import pytest


def pytest_collection_modifyitems(config, items):
    """Auto-mark all async test functions so we don't have to write @pytest.mark.asyncio."""
    for item in items:
        if asyncio.iscoroutinefunction(item.function):
            item.add_marker(pytest.mark.asyncio)
```

And add `import asyncio` at the top of conftest.py.

Full updated `tests/conftest.py`:
```python
"""Pytest configuration: ensure project root is on sys.path; auto-mark async tests."""
import asyncio
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_collection_modifyitems(config, items):
    """Auto-mark all async test functions so we don't have to write @pytest.mark.asyncio."""
    for item in items:
        if asyncio.iscoroutinefunction(item.function):
            item.add_marker(pytest.mark.asyncio)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_claude_code.py -v`
Expected: 7 tests pass (1 metadata + 1 protocol + 5 async).

- [ ] **Step 7: Commit**

```bash
git add workers/claude_code.py tests/test_workers_claude_code.py tests/conftest.py requirements-dev.txt
git commit -m "feat(workers): ClaudeCodeWorker subprocess adapter"
```

---

## Task 4: local_vllm_qwen Worker Adapter (HTTP)

**Files:**
- Create: `workers/local_vllm_qwen.py`
- Create: `tests/test_workers_local_vllm_qwen.py`

- [ ] **Step 1: Write failing test (`tests/test_workers_local_vllm_qwen.py`)**

```python
"""Tests for the LocalVllmQwenWorker (HTTP-based LocalWorker)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from workers.base import SubTask
from workers.local_vllm_qwen import LocalVllmQwenWorker


def test_vllm_worker_metadata():
    """Worker advertises name + capabilities + default model."""
    w = LocalVllmQwenWorker()
    assert w.name == "local_vllm_qwen"
    assert "reasoning" in w.capabilities
    assert "code" in w.capabilities
    assert "general" in w.capabilities


def test_vllm_worker_satisfies_protocol():
    """LocalVllmQwenWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(LocalVllmQwenWorker(), Worker)


def test_vllm_worker_custom_base_url():
    """Constructor should accept custom base_url and model."""
    w = LocalVllmQwenWorker(base_url="http://gpu-box:9999/v1", model="custom-model")
    assert w.base_url == "http://gpu-box:9999/v1"
    assert w.model == "custom-model"


@pytest.mark.asyncio
async def test_execute_success(monkeypatch):
    """execute() should POST to /chat/completions, return success with content."""
    w = LocalVllmQwenWorker()

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "choices": [{"message": {"content": "hello from qwen"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t1", capability_required="general", prompt="say hi")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from qwen"
    assert result.metadata["usage"]["prompt_tokens"] == 5


@pytest.mark.asyncio
async def test_execute_http_error(monkeypatch):
    """httpx.HTTPError should produce success=False with error message."""
    import httpx

    w = LocalVllmQwenWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(side_effect=httpx.HTTPError("connection refused"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t2", capability_required="general", prompt="say hi")
    result = await w.execute(task)

    assert result.success is False
    assert "connection refused" in result.error


@pytest.mark.asyncio
async def test_health_check_success(monkeypatch):
    """health_check returns healthy=True when /models responds 200."""
    w = LocalVllmQwenWorker()

    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is True


@pytest.mark.asyncio
async def test_health_check_failure(monkeypatch):
    """health_check returns healthy=False when /models fails."""
    import httpx

    w = LocalVllmQwenWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(side_effect=httpx.HTTPError("down"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is False
    assert "down" in status.detail
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_local_vllm_qwen.py -v`
Expected: ModuleNotFoundError for `workers.local_vllm_qwen`.

- [ ] **Step 3: Write implementation (`workers/local_vllm_qwen.py`)**

```python
"""LocalVllmQwenWorker: calls a local vLLM server (OpenAI-compatible API).

Default base_url points to the local Qwen deployment. Override via constructor
for other vLLM instances.
"""
import httpx

from .base import HealthStatus, SubTask, Worker, WorkerResult


class LocalVllmQwenWorker:
    """Worker Adapter that talks to a local vLLM OpenAI-compatible endpoint."""

    name = "local_vllm_qwen"
    capabilities = {"reasoning", "code", "general"}

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen3.6-35B-A3B",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            async with httpx.AsyncClient(timeout=task.timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": task.prompt}],
                        "temperature": 0.7,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as e:
            return WorkerResult(success=False, output="", error=f"HTTP error: {e}")
        except Exception as e:
            return WorkerResult(success=False, output="", error=f"unexpected: {e}")

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            return WorkerResult(
                success=False,
                output="",
                error=f"malformed response: {e}",
            )

        return WorkerResult(
            success=True,
            output=content,
            metadata={"model": self.model, "usage": data.get("usage", {})},
        )

    async def health_check(self) -> HealthStatus:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/models")
                resp.raise_for_status()
                return HealthStatus(healthy=True)
        except Exception as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(LocalVllmQwenWorker(), Worker), "LocalVllmQwenWorker must satisfy Worker Protocol"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_workers_local_vllm_qwen.py -v`
Expected: 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add workers/local_vllm_qwen.py tests/test_workers_local_vllm_qwen.py
git commit -m "feat(workers): LocalVllmQwenWorker HTTP adapter"
```

---

## Task 5: CapabilityRouter

**Files:**
- Create: `routing/__init__.py`
- Create: `routing/capability_router.py`
- Create: `tests/test_capability_router.py`

- [ ] **Step 1: Write failing test (`tests/test_capability_router.py`)**

```python
"""Tests for CapabilityRouter — maps SubTask.capability_required to a Worker."""
import pytest

from routing.capability_router import CapabilityRouter, NoCapabilityError
from workers.base import HealthStatus, SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


def _stub_worker(name: str, caps: set[str]):
    """Build a minimal Worker that satisfies the Protocol."""

    class Stub:
        pass

    s = Stub()
    s.name = name
    s.capabilities = caps

    async def execute(task):
        return WorkerResult(success=True, output=f"{name} did {task.id}")

    async def health_check():
        return HealthStatus(healthy=True)

    s.execute = execute
    s.health_check = health_check
    return s


def test_router_selects_worker_with_required_capability():
    """Router picks the first worker whose capabilities contain the required key."""
    router = CapabilityRouter([
        _stub_worker("a", {"code"}),
        _stub_worker("b", {"reasoning"}),
    ])
    task = SubTask(id="t1", capability_required="reasoning", prompt="x")
    assert router.route(task).name == "b"


def test_router_returns_first_match_when_multiple():
    """When multiple workers have the capability, first registered wins."""
    router = CapabilityRouter([
        _stub_worker("first", {"code"}),
        _stub_worker("second", {"code"}),
    ])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    assert router.route(task).name == "first"


def test_router_raises_when_no_match():
    """No worker with required capability → NoCapabilityError."""
    router = CapabilityRouter([
        _stub_worker("a", {"code"}),
    ])
    task = SubTask(id="t1", capability_required="vision", prompt="x")
    with pytest.raises(NoCapabilityError) as exc_info:
        router.route(task)
    assert "vision" in str(exc_info.value)
    assert "a" in str(exc_info.value)  # available workers listed


def test_router_with_real_workers():
    """Integration smoke test using the real ClaudeCodeWorker + LocalVllmQwenWorker."""
    router = CapabilityRouter([
        ClaudeCodeWorker(),
        LocalVllmQwenWorker(),
    ])
    code_task = SubTask(id="t1", capability_required="code", prompt="x")
    reasoning_task = SubTask(id="t2", capability_required="reasoning", prompt="x")
    assert router.route(code_task).name == "claude_code"
    assert router.route(reasoning_task).name == "claude_code"  # first match


def test_router_with_empty_worker_list():
    """Empty worker list always raises NoCapabilityError."""
    router = CapabilityRouter([])
    task = SubTask(id="t1", capability_required="code", prompt="x")
    with pytest.raises(NoCapabilityError):
        router.route(task)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_capability_router.py -v`
Expected: ModuleNotFoundError for `routing.capability_router`.

- [ ] **Step 3: Write implementation (`routing/capability_router.py`)**

```python
"""CapabilityRouter: maps a SubTask's required capability to a concrete Worker.

Phase 1 strategy: first-match wins (workers registered in priority order).
Phase 5 (optional) may upgrade this to an LLM-driven router.
"""
from typing import Iterable

from ..workers.base import SubTask, Worker


class NoCapabilityError(Exception):
    """Raised when no registered Worker has the required capability."""


class CapabilityRouter:
    """Routes a SubTask to the first Worker whose capabilities match."""

    def __init__(self, workers: Iterable[Worker]):
        self.workers: list[Worker] = list(workers)

    def route(self, task: SubTask) -> Worker:
        for w in self.workers:
            if task.capability_required in w.capabilities:
                return w
        available = ", ".join(f"{w.name}{sorted(w.capabilities)}" for w in self.workers)
        raise NoCapabilityError(
            f"No worker has capability '{task.capability_required}'. "
            f"Available workers: [{available}]"
        )
```

- [ ] **Step 4: Create empty `routing/__init__.py`**

```python
"""Routing package."""
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/test_capability_router.py -v`
Expected: 5 tests pass.

- [ ] **Step 6: Commit**

```bash
git add routing/ tests/test_capability_router.py
git commit -m "feat(routing): CapabilityRouter with first-match strategy"
```

---

## Task 6: Phase 0 Research — Read coze-studio Worker Layer

**Files:**
- Create: `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md`

**Purpose:** Before modifying coze-studio, deeply understand its Worker registration, scheduler, and how to inject custom Workers. Output is a research doc that the next task will use.

- [ ] **Step 1: Clone coze-studio to a sibling directory**

```bash
cd /home/morgan/projects/orchestrator
git clone https://github.com/coze-dev/coze-studio.git coze-studio-fork
cd coze-studio-fork
# Look at recent commits to know what's the latest stable
git log --oneline -5
```

Expected: repo clones (a few minutes, several hundred MB).

- [ ] **Step 2: Map the Worker layer**

```bash
cd /home/morgan/projects/orchestrator/coze-studio-fork
find . -type d -name "worker*" 2>/dev/null
grep -r "type Worker" --include="*.go" -l 2>/dev/null | head -20
grep -r "WorkerRegistry" --include="*.go" -l 2>/dev/null | head -20
```

Expected: output showing where Worker types/registries live.

- [ ] **Step 3: Read the Worker type definition**

Open the file containing `type Worker` (likely in `backend/api/model/worker/` or `backend/infra/worker/`):
- Identify the Go interface (methods, fields)
- Identify how capabilities are declared
- Identify how Workers are registered (constructor? registry pattern? plugin?)

- [ ] **Step 4: Read the registry and scheduler**

- How does the scheduler find available Workers?
- How does a Task reference a Worker?
- Where is the routing logic (capability → worker)?
- Are there extension points (plugin system, factory)?

- [ ] **Step 5: Read existing default Workers**

- What does the default set of Workers look like (e.g., is there a `BuiltinWorker`, `CloudWorker`, etc.)?
- Pick the simplest existing Worker and trace its full lifecycle (register → used in DAG → result merged).

- [ ] **Step 6: Write the research doc**

Create `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md`:

```markdown
# coze-studio Worker Layer Research

**Date:** 2026-07-18
**Author:** Morgan (via Task 6 of Phase 1 plan)
**Source repo:** https://github.com/coze-dev/coze-studio
**Local path:** `coze-studio-fork/`

## 1. Worker Type Definition

[FILL: paste the Go interface and explain fields/methods]

## 2. Registration Mechanism

[FILL: how Workers are registered — constructor, registry, factory, plugin?]

## 3. Scheduler Integration

[FILL: how the scheduler finds Workers, dispatches tasks]

## 4. Routing Logic

[FILL: how capability → worker mapping works today]

## 5. Default Workers

[FILL: list of built-in Workers and what they do]

## 6. Extension Points (for our LocalWorkerRegistry)

[FILL: where in the code we can inject a custom WorkerRegistry]

## 7. Implementation Plan for LocalWorkerRegistry

[FILL: concrete list of files to modify + sketch of Go code]

## 8. Open Questions / Risks

[FILL: things still unclear or risky]
```

- [ ] **Step 7: Commit the research doc**

```bash
cd /home/morgan/projects/orchestrator
git add docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md
git commit -m "docs: coze-studio Worker layer research findings"
```

---

## Task 7: LocalWorkerRegistry inside coze-studio-fork

**Files:**
- Modify: `coze-studio-fork/backend/.../worker/registry/` (path TBD per research)
- Create: `coze-studio-fork/backend/.../worker/local_worker.go` (path TBD per research)

**This task depends on Task 6's research doc.** The exact file paths and Go code come from `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md` §6 and §7.

- [ ] **Step 1: Read research doc, list the files to modify**

Open `docs/superpowers/research/2026-07-18-coze-studio-worker-layer.md`. From §7 ("Implementation Plan for LocalWorkerRegistry"), extract the list of files to modify. Write them down:

```
FILES_TO_MODIFY:
- <path A> — <what to change>
- <path B> — <what to change>
```

- [ ] **Step 2: Implement the LocalWorkerRegistry**

Per research doc §7, create the Go file that defines a `LocalWorkerRegistry` satisfying the existing `Worker` interface. The registry should:
- Hold a list of Worker capabilities (loaded from a config file `local_workers.yaml`)
- For each registered local worker, spawn a Python subprocess on first use
- Forward `SubTask` payloads to the subprocess via stdin (JSON)
- Read JSON `WorkerResult` from stdout
- Surface the result back to the scheduler

Sketch (refine per actual Go types from research):

```go
// local_worker.go
package worker

import (
    "encoding/json"
    "os/exec"
    "sync"
)

// LocalWorkerSpec describes one Python worker process the registry can spawn.
type LocalWorkerSpec struct {
    Name         string   `yaml:"name"`
    Command      string   `yaml:"command"`      // e.g. "python -m workers.claude_code"
    Capabilities []string `yaml:"capabilities"`
}

// LocalWorkerRegistry implements Worker by shelling out to a Python subprocess.
type LocalWorkerRegistry struct {
    specs []LocalWorkerSpec
    mu    sync.Mutex
}

// NewLocalWorkerRegistry loads specs from a YAML file at <project>/local_workers.yaml.
func NewLocalWorkerRegistry(path string) (*LocalWorkerRegistry, error) { /* ... */ }

// Register makes the orchestrator aware of one spec.
func (r *LocalWorkerRegistry) Register(spec LocalWorkerSpec) { /* ... */ }

// Run executes one task on the named worker (satisfies the Worker interface).
func (r *LocalWorkerRegistry) Run(workerName string, task SubTask) (WorkerResult, error) {
    spec := r.findSpec(workerName)
    cmd := exec.Command("sh", "-c", spec.Command)
    cmd.Stdin = encodeJSON(task)
    out, err := cmd.Output()
    if err != nil { return WorkerResult{}, err }
    var result WorkerResult
    json.Unmarshal(out, &result)
    return result, nil
}

// Capabilities returns the union of capabilities across all registered local workers.
func (r *LocalWorkerRegistry) Capabilities() []string { /* ... */ }
```

(The exact signatures are dictated by the existing `Worker` interface — copy from the research doc §1.)

- [ ] **Step 3: Wire LocalWorkerRegistry into the scheduler**

Modify the scheduler initialization (path per research §6) so the default registry is replaced/augmented by `LocalWorkerRegistry`. Typical pattern:

```go
// In the scheduler bootstrap
localReg, err := NewLocalWorkerRegistry("local_workers.yaml")
if err != nil { return err }
scheduler.RegisterWorkerSource(localReg)
```

- [ ] **Step 4: Add `local_workers.yaml` config**

Create `coze-studio-fork/local_workers.yaml`:

```yaml
workers:
  - name: claude_code
    command: python -m workers.claude_code
    capabilities: [code, reasoning, long_context]
  - name: local_vllm_qwen
    command: python -m workers.local_vllm_qwen
    capabilities: [reasoning, code, general]
```

- [ ] **Step 5: Build coze-studio-fork**

```bash
cd /home/morgan/projects/orchestrator/coze-studio-fork
# Read README.md or Makefile for the right build command
cat README.md | grep -A 5 -i "build\|make"
make build 2>&1 | tail -20
```

Expected: build succeeds. Fix any compile errors in your LocalWorkerRegistry code.

- [ ] **Step 6: Smoke test — run coze-studio-fork with a minimal DAG**

Per the smoke test from research §5 (the simplest existing default worker), construct a minimal DAG that calls one of our local workers. Verify the Python subprocess is invoked and returns a valid `WorkerResult`.

- [ ] **Step 7: Commit**

```bash
cd /home/morgan/projects/orchestrator
git add coze-studio-fork/
git commit -m "feat(coze-studio-fork): LocalWorkerRegistry that spawns Python workers"
```

---

## Task 8: CLI Entry Point

**Files:**
- Create: `entrypoints/__init__.py`
- Create: `entrypoints/cli.py`

- [ ] **Step 1: Write `entrypoints/cli.py`**

```python
"""CLI entry point for the Orchestrator.

Phase 1 scope: hardcoded DAG for the "CSV → Markdown report" task.
Phase 2+: read task DAG from a config / natural-language parser.

Usage:
    python -m entrypoints.cli run "用 Python 写一个脚本，读 /tmp/sample.csv..."
"""
import asyncio
import copy
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from routing.capability_router import CapabilityRouter
from workers.base import SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


@dataclass
class DAGNode:
    """A single node in the execution DAG. Phase 1: linear, no branches."""

    task: SubTask
    depends_on: list[str]  # empty for first node


CSV_REPORT_DAG: list[DAGNode] = [
    DAGNode(
        task=SubTask(
            id="write_script",
            capability_required="code",
            prompt=(
                "Write a Python script at /tmp/orch_report.py that:\n"
                "1. Reads /tmp/sample.csv using csv.DictReader\n"
                "2. Computes mean of each numeric column\n"
                "3. Prints a Markdown table summary to stdout\n"
                "Return ONLY the script content, no markdown fences, no commentary."
            ),
            timeout_sec=60,
        ),
        depends_on=[],
    ),
    DAGNode(
        task=SubTask(
            id="execute_script",
            capability_required="code",
            prompt=(
                "Run the following Python script and return its stdout verbatim:\n\n"
                "<script>\n${write_script.output}\n</script>\n\n"
                "Use: python /tmp/orch_report.py (the script has already been written to that path by the previous step)."
            ),
            timeout_sec=30,
        ),
        depends_on=["write_script"],
    ),
    DAGNode(
        task=SubTask(
            id="format_report",
            capability_required="general",
            prompt=(
                "Given the following CSV statistics, produce a clean Markdown report "
                "with a heading, a table of means, and a one-paragraph summary:\n\n"
                "${execute_script.output}"
            ),
            timeout_sec=60,
        ),
        depends_on=["execute_script"],
    ),
]


def build_router() -> CapabilityRouter:
    return CapabilityRouter([
        ClaudeCodeWorker(),
        LocalVllmQwenWorker(),
    ])


def interpolate_context(template: str, results: dict[str, WorkerResult]) -> str:
    """Replace ${node_id.output} placeholders with prior results."""
    out = template
    for node_id, result in results.items():
        out = out.replace(f"${{{node_id}.output}}", result.output)
    return out


async def run_dag(dag: list[DAGNode], router: CapabilityRouter) -> dict[str, WorkerResult]:
    """Execute nodes in dependency order. Phase 1: sequential only.

    IMPORTANT: deep-copy the DAG so we never mutate the module-level constant.
    """
    results: dict[str, WorkerResult] = {}
    completed = set()

    for node in dag:
        # Wait for dependencies
        for dep in node.depends_on:
            assert dep in completed, f"Dependency {dep} not completed before {node.task.id}"

        # Build an interpolated copy of the task — never mutate the original
        interpolated_prompt = interpolate_context(node.task.prompt, results)
        task = copy.replace(node.task, prompt=interpolated_prompt)

        print(f"[Executor] DAG node '{task.id}' (capability={task.capability_required})", flush=True)
        worker = router.route(task)
        print(f"[Router]   → {worker.name}", flush=True)

        t0 = time.time()
        result = await worker.execute(task)
        elapsed = time.time() - t0

        if not result.success:
            print(f"[ERROR]    {task.id} failed: {result.error}", file=sys.stderr, flush=True)
            sys.exit(1)

        results[task.id] = result
        completed.add(task.id)
        print(f"[OK]       {task.id} done in {elapsed:.1f}s ({len(result.output)} chars)", flush=True)

    return results


def write_output(prompt: str, results: dict[str, WorkerResult]) -> Path:
    """Write final outputs to outputs/<timestamp>/."""
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = Path("outputs") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "prompt.txt").write_text(prompt)
    for node_id, result in results.items():
        (out_dir / f"{node_id}.txt").write_text(result.output)

    # Final report = the last node's output
    final_node_id = list(results.keys())[-1]
    (out_dir / "report.md").write_text(results[final_node_id].output)

    return out_dir


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print("Usage: python -m entrypoints.cli run \"<natural language task>\"", file=sys.stderr)
        sys.exit(2)

    prompt = sys.argv[2]
    print(f"[Task Parser] Phase 1 hardcoded DAG: CSV → Markdown report", flush=True)

    router = build_router()
    results = asyncio.run(run_dag(CSV_REPORT_DAG, router))
    out_dir = write_output(prompt, results)

    print(f"\n[Result Merger] Outputs written to: {out_dir}", flush=True)
    print(f"[Result Merger] Final report:        {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create empty `entrypoints/__init__.py`**

```python
"""CLI entry points."""
```

- [ ] **Step 3: Smoke-test CLI parses and prints DAG**

Run:
```bash
cd /home/morgan/projects/orchestrator
python -m entrypoints.cli --help 2>&1 | head -10
python -m entrypoints.cli 2>&1 | head -5
```

Expected: usage message; exit code 2 for missing args.

- [ ] **Step 4: Commit**

```bash
git add entrypoints/
git commit -m "feat(cli): Phase 1 CSV-to-report DAG runner"
```

---

## Task 9: End-to-End Validation + Phase 1 Retro

**Files:**
- Create: `tests/e2e_csv_to_report.py`
- Create: `outputs/sample.csv` (test fixture, NOT gitignored — committed for repeatability)
- Create: `docs/superpowers/specs/2026-07-18-phase1-retro.md`

- [ ] **Step 1: Create test fixture `outputs/sample.csv`**

```csv
name,age,score
Alice,30,85.5
Bob,25,92.0
Charlie,35,78.5
Diana,28,88.0
Eve,42,95.5
```

- [ ] **Step 2: Write the E2E test (`tests/e2e_csv_to_report.py`)**

```python
"""End-to-end test for Phase 1: full DAG run with real Workers.

This test requires:
- `claude` CLI on PATH (skip if not present)
- vLLM running at http://localhost:8000/v1 (skip if not present)
- /tmp/sample.csv present

Mark as integration: pytest -m integration
"""
import shutil
from pathlib import Path

import pytest

from entrypoints.cli import CSV_REPORT_DAG, build_router, interpolate_context, write_output
from routing.capability_router import CapabilityRouter
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


pytestmark = pytest.mark.integration


@pytest.fixture
def sample_csv(tmp_path):
    src = Path("outputs/sample.csv")
    if not src.exists():
        pytest.skip("outputs/sample.csv missing — run `git checkout` or create from plan")
    dst = tmp_path / "sample.csv"
    shutil.copy(src, dst)
    return dst


@pytest.fixture
def skip_if_no_workers():
    """Skip if neither claude CLI nor vLLM are reachable."""
    import asyncio

    claude = ClaudeCodeWorker()
    vllm = LocalVllmQwenWorker()
    claude_ok = asyncio.run(claude.health_check()).healthy
    vllm_ok = asyncio.run(vllm.health_check()).healthy
    if not (claude_ok or vllm_ok):
        pytest.skip("No Workers reachable (need claude CLI or local vLLM)")


def test_e2e_csv_to_report(skip_if_no_workers, sample_csv):
    """Full DAG run: write_script → execute_script → format_report."""
    import asyncio

    router = build_router()
    results = asyncio.run(_run_dag_async(CSV_REPORT_DAG, router))

    # Verify all nodes completed
    assert set(results.keys()) == {"write_script", "execute_script", "format_report"}

    # Verify final report is non-trivial
    final = results["format_report"].output
    assert len(final) > 100, f"Report too short: {len(final)} chars"
    assert "Alice" in final or "name" in final.lower(), "Report doesn't reference the CSV data"


async def _run_dag_async(dag, router):
    """Inline copy of entrypoints.cli.run_dag to avoid sys.exit on failure."""
    from workers.base import WorkerResult

    results: dict[str, WorkerResult] = {}
    completed = set()

    for node in dag:
        for dep in node.depends_on:
            assert dep in completed

        node.task.prompt = interpolate_context(node.task.prompt, results)
        worker = router.route(node.task)
        result = await worker.execute(node.task)
        assert result.success, f"{node.task.id} failed: {result.error}"
        results[node.task.id] = result
        completed.add(node.task.id)

    return results
```

- [ ] **Step 3: Run unit tests (must all pass before E2E)**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/ -v --ignore=tests/e2e_csv_to_report.py`
Expected: all unit tests pass (Workers + Router).

- [ ] **Step 4: Run E2E (manual, since CI is out of scope for Phase 1)**

```bash
cd /home/morgan/projects/orchestrator
# Ensure prerequisites
which claude || echo "claude CLI not found"
curl -s http://localhost:8000/v1/models || echo "vLLM not running"
ls outputs/sample.csv

# Run the actual CLI
python -m entrypoints.cli run "Phase 1 acceptance task: CSV → Markdown report"
```

Expected:
- Each DAG node prints `[OK]`
- Final line shows `Outputs written to: outputs/<timestamp>/`
- File `outputs/<timestamp>/report.md` exists with non-trivial Markdown content
- Whole run completes in < 2 minutes

- [ ] **Step 5: Inspect outputs**

```bash
ls outputs/<timestamp>/
cat outputs/<timestamp>/report.md
```

Verify the report:
- Has a heading
- Has a table or list of means
- References the names from sample.csv

- [ ] **Step 6: Run E2E pytest**

Run: `cd /home/morgan/projects/orchestrator && python -m pytest tests/e2e_csv_to_report.py -v -m integration`
Expected: passes (or skips if Workers unreachable).

- [ ] **Step 7: Write Phase 1 retro**

Create `docs/superpowers/specs/2026-07-18-phase1-retro.md`:

```markdown
# Phase 1 Retro — 2026-07-18

**Outcome:** [PASS / PARTIAL / FAIL]

## What worked
- [list]

## What didn't
- [list]

## Metrics
- E2E run time: __s
- Tokens consumed: __
- LoC added: __
- Files created: __

## Lessons for Phase 2
- [list]

## Phase 2 readiness
- [ ] All 5 Worker Adapters stubbed
- [ ] Routing scales beyond 2 workers
- [ ] Error handling designed
```

- [ ] **Step 8: Commit**

```bash
git add tests/e2e_csv_to_report.py outputs/sample.csv docs/superpowers/specs/2026-07-18-phase1-retro.md
git commit -m "test(e2e): CSV-to-report end-to-end + Phase 1 retro"
```

---

## Self-Review Checklist (run before declaring done)

- [ ] **Spec coverage:** Every Phase 1 goal in spec §2 has a task. (LocalWorkerRegistry → Task 7, 2 Workers → Task 3+4, E2E → Task 9, etc.)
- [ ] **Placeholder scan:** No "TBD" / "TODO" / "fill in" / "similar to" remain.
- [ ] **Type consistency:** `Worker`, `SubTask`, `WorkerResult`, `HealthStatus`, `CapabilityRouter` names match across tasks.
- [ ] **Worker fields:** `name`, `capabilities` (set[str]), `execute`, `health_check` — match between test and impl.
- [ ] **CLI exit codes:** 0=success, 1=runtime failure, 2=usage error.
- [ ] **Outputs:** CLI writes to `outputs/<timestamp>/`, never to project root.
- [ ] **Coze-studio Tasks 6-7:** marked as research-driven (no fabricated Go code).

---

## Acceptance Criteria for Phase 1 Done

1. ✅ All unit tests pass (`pytest tests/ --ignore=tests/e2e_csv_to_report.py`)
2. ✅ E2E test passes when Workers reachable (`pytest tests/e2e_csv_to_report.py -m integration`)
3. ✅ Manual run produces a valid Markdown report in `outputs/<timestamp>/report.md`
4. ✅ Phase 1 retro written and committed
5. ✅ No commits contain secrets, large binaries, or `.venv/`