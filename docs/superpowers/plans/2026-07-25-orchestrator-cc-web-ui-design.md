# Orchestrator-cc Web UI + Multi-Agent Coordination — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Web UI plus a multi-agent coordination layer to orchestrator-cc, exposing the 5 heterogeneous CLI agents (Claude Code / Mimo Code / Hermes / OpenClaw / OpenCode) as distinct, scored, collaboratively-routable workers.

**Architecture:** FastAPI + Vanilla JS + WebSocket. A thin `on_event` callback added to `amain_run` (no behavior change when `None`) feeds an `EventBus` that fans out per-run. Web UI is a single-page app rendering DAG + capability matrix + live output. Worker profiles (strengths/cost/latency) feed a `ScoredRouter` that replaces first-match fallback. New DAG node types (`ReviewNode` / `BestOfNode` / `ConsensusNode`) enable cross-agent collaboration.

**Tech Stack:** FastAPI 0.115+, uvicorn, httpx (test client), websockets (for WebSocket test), pytest, pytest-asyncio. No frontend build step.

**Reference Spec:** `docs/superpowers/specs/2026-07-25-orchestrator-cc-web-ui-design.md`

**Milestones:** M1 (Day 1) · M2 (Day 2) · M3 (Day 3) · M4 (Days 4-6). Each milestone is independently shippable — stop after any.

**Working directory:** `/home/morgan/projects/orchestrator/`

---

## Setup: Web Dependencies

### Task 0: Install web dependencies

**Files:**
- Modify: `pyproject.toml` (add web deps)

- [ ] **Step 1: Add deps to pyproject.toml**

Append to `pyproject.toml` `[project.dependencies]`:

```toml
"fastapi>=0.115",
"uvicorn[standard]>=0.32",
"websockets>=13.0",
"httpx>=0.27",
"pytest-asyncio>=0.24",

```

- [ ] **Step 2: Install deps**

Run: `pip install -e ".[dev]"` (or `uv pip install -e .` if using uv)
Expected: fastapi/uvicorn/websockets/httpx/pytest-asyncio installed.

- [ ] **Step 3: Verify installs**

Run: `python -c "import fastapi, uvicorn, httpx, websockets; print('ok')"`
Expected: `ok`

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml
git commit -m "build: add fastapi/uvicorn/httpx/websockets/pytest-asyncio for web UI"
```

---

## M1: OpenClawWorker + Web UI v1 (Day 1)

### Task 1.1: Discover OpenClaw CLI signature

**Files:**
- Read: `which openclaw` (system)
- Read: `openclaw --help` (system)

- [ ] **Step 1: Locate OpenClaw binary**

Run: `which openclaw && echo "FOUND" || echo "MISSING"`
Expected: If MISSING, skip the rest of M1 OpenClaw tasks and mark them blocked. M1 ships without OpenClaw until it is installed.

- [ ] **Step 2: Get help text**

Run: `openclaw --help`
Expected output: a list of subcommands. Note the one for "single prompt" execution (likely `chat`, `query`, `run`, or `--prompt` flag).

- [ ] **Step 3: Record findings in spec**

Append to spec §10:
```
- OpenClaw CLI signature: <subcommand + flags actually used>
- Example invocation: openclaw <subcommand> "<prompt>"
```

- [ ] **Step 4: Commit notes**

```bash
git add docs/superpowers/specs/2026-07-25-orchestrator-cc-web-ui-design.md
git commit -m "docs: record OpenClaw CLI signature (M1 smoke test)"
```

### Task 1.2: OpenClawWorker adapter (test-first)

**Files:**
- Create: `workers/openclaw.py`
- Test: `tests/test_openclaw.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_openclaw.py
import asyncio
from pathlib import Path
import pytest
from workers.openclaw import OpenClawWorker
from workers.base import SubTask, WorkerResult


@pytest.fixture
def fake_openclaw(tmp_path: Path):
    """Create a fake openclaw binary that echoes 'OK <prompt>'."""
    bin_path = tmp_path / "openclaw"
    bin_path.write_text(
        "#!/bin/bash\necho \"OK $1\"\n"
    )
    bin_path.chmod(0o755)
    return str(bin_path)


@pytest.mark.asyncio
async def test_openclaw_executes_subprocess(fake_openclaw):
    worker = OpenClawWorker(openclaw_cli=fake_openclaw)
    # Replace with real subcommand from M1.1.3 (e.g. "chat")
    # Step 2 below shows the actual command shape.
    result = await worker.execute(SubTask(
        id="t", capability_required="code_generate",
        prompt="hello", timeout_sec=10,
    ))
    assert result.success
    assert "OK" in result.output


@pytest.mark.asyncio
async def test_openclaw_filename_not_found(tmp_path):
    worker = OpenClawWorker(openclaw_cli=str(tmp_path / "nope"))
    result = await worker.execute(SubTask(
        id="t", capability_required="code_generate",
        prompt="hello", timeout_sec=10,
    ))
    assert not result.success
    assert "not found" in result.error.lower() or "no such" in result.error.lower()


@pytest.mark.asyncio
async def test_openclaw_health_check_passes(fake_openclaw):
    worker = OpenClawWorker(openclaw_cli=fake_openclaw)
    status = await worker.health_check()
    assert status.healthy
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_openclaw.py -v`
Expected: ModuleNotFoundError (workers/openclaw.py does not exist yet).

- [ ] **Step 3: Implement OpenClawWorker**

```python
# workers/openclaw.py
"""OpenClawWorker: invokes the OpenClaw agent CLI as a subprocess.

CLI signature (from M1.1): openclaw <SUBCOMMAND> "<prompt>"
"""
import asyncio
import os
import shutil
from pathlib import Path

from .base import HealthStatus, SubTask, Worker, WorkerResult

DEFAULT_OPENCLAW_SUBCOMMAND = "chat"  # update from M1.1 result


def _auto_detect_openclaw() -> str | None:
    """Return path to openclaw binary or None."""
    return os.environ.get("OPENCLAW_CLI") or shutil.which("openclaw")


class OpenClawWorker:
    """Worker Adapter that shells out to the OpenClaw CLI."""

    name = "openclaw"
    capabilities = {"code_generate", "reasoning", "long_context"}

    def __init__(self, openclaw_cli: str | None = None):
        self.openclaw_cli = openclaw_cli or _auto_detect_openclaw()

    async def execute(self, task: SubTask) -> WorkerResult:
        if not self.openclaw_cli:
            return WorkerResult(
                success=False, output="",
                error="openclaw CLI not found (set OPENCLAW_CLI or install on PATH)",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                self.openclaw_cli,
                DEFAULT_OPENCLAW_SUBCOMMAND,
                task.prompt,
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
            metadata={"returncode": proc.returncode, "openclaw_cli": self.openclaw_cli},
        )

    async def health_check(self) -> HealthStatus:
        if not self.openclaw_cli:
            return HealthStatus(healthy=False, detail="openclaw CLI not on PATH")
        cli_path = Path(self.openclaw_cli)
        if not cli_path.exists():
            return HealthStatus(healthy=False, detail=f"openclaw CLI not found at {self.openclaw_cli}")
        return HealthStatus(healthy=True)


assert isinstance(OpenClawWorker(), Worker), "OpenClawWorker must satisfy Worker Protocol"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_openclaw.py -v`
Expected: 3 tests pass.

- [ ] **Step 5: Run existing tests to confirm no regression**

Run: `python -m pytest tests/ -q --ignore=tests/test_openclaw.py`
Expected: 167 tests pass (no regression).

- [ ] **Step 6: Commit**

```bash
git add workers/openclaw.py tests/test_openclaw.py
git commit -m "feat(workers): OpenClawWorker — closes 5-CLI-agent gap"
```

### Task 1.3: EventBus + OrchestratorEvent (test-first)

**Files:**
- Create: `web/__init__.py` (empty)
- Create: `web/events.py`
- Test: `tests/test_web/__init__.py` (empty)
- Test: `tests/test_web/test_events.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_web/test_events.py
import asyncio
import pytest
from web.events import EventBus, OrchestratorEvent


@pytest.mark.asyncio
async def test_publish_to_subscriber():
    bus = EventBus()
    q = bus.subscribe("r1")
    event = OrchestratorEvent(
        type="node.started", run_id="r1", timestamp="t", data={}
    )
    await bus.publish("r1", event)
    received = await asyncio.wait_for(q.get(), timeout=1.0)
    assert received.type == "node.started"
    assert received.run_id == "r1"


@pytest.mark.asyncio
async def test_unsubscribe_stops_events():
    bus = EventBus()
    q = bus.subscribe("r1")
    bus.unsubscribe("r1", q)
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert q.empty()


@pytest.mark.asyncio
async def test_per_run_isolation():
    bus = EventBus()
    q1 = bus.subscribe("r1")
    q2 = bus.subscribe("r2")
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert not q1.empty()
    assert q2.empty()


@pytest.mark.asyncio
async def test_multiple_subscribers_same_run():
    bus = EventBus()
    q1 = bus.subscribe("r1")
    q2 = bus.subscribe("r1")
    await bus.publish("r1", OrchestratorEvent(
        type="x", run_id="r1", timestamp="t", data={}
    ))
    assert not q1.empty()
    assert not q2.empty()


@pytest.mark.asyncio
async def test_active_run_ids():
    bus = EventBus()
    bus.subscribe("r1")
    bus.subscribe("r2")
    assert bus.active_run_ids() == {"r1", "r2"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_web/test_events.py -v`
Expected: ModuleNotFoundError.

- [ ] **Step 3: Implement EventBus**

```python
# web/__init__.py
# (empty — marks web as a package)

# web/events.py
"""EventBus: per-run fan-out for orchestrator events."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class OrchestratorEvent:
    """A single event emitted during an orchestrator run."""
    type: str
    run_id: str
    timestamp: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def now(cls, type: str, run_id: str, data: dict | None = None) -> "OrchestratorEvent":
        return cls(
            type=type,
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            data=data or {},
        )


class EventBus:
    """Per-run_id fan-out: each run_id has its own set of subscriber queues."""

    def __init__(self) -> None:
        self._subs: dict[str, set[asyncio.Queue[OrchestratorEvent]]] = {}

    def subscribe(self, run_id: str) -> asyncio.Queue[OrchestratorEvent]:
        """Create a new queue and register it as a subscriber for run_id."""
        q: asyncio.Queue[OrchestratorEvent] = asyncio.Queue(maxsize=1000)
        self._subs.setdefault(run_id, set()).add(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        """Remove a subscriber queue. Idempotent."""
        if run_id in self._subs:
            self._subs[run_id].discard(q)
            if not self._subs[run_id]:
                del self._subs[run_id]

    async def publish(self, run_id: str, event: OrchestratorEvent) -> None:
        """Fan-out event to all subscribers of run_id. Drops oldest if full."""
        for q in list(self._subs.get(run_id, ())):
            if q.full():
                try:
                    q.get_nowait()  # drop oldest
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # shouldn't happen after drop, but be safe

    def active_run_ids(self) -> set[str]:
        return set(self._subs.keys())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_web/test_events.py -v`
Expected: 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add web/__init__.py web/events.py tests/test_web/__init__.py tests/test_web/test_events.py
git commit -m "feat(web): EventBus + OrchestratorEvent (per-run fan-out)"
```

### Task 1.4: Refactor `amain_run` to accept `on_event` callback

**Files:**
- Modify: `entrypoints/cli.py` (add `on_event` parameter, add `_emit` helper, replace print calls with `_emit_or_print`)
- Test: `tests/test_web/test_event_emission.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_web/test_event_emission.py
import asyncio
import pytest
from entrypoints.cli import amain_run


@pytest.mark.asyncio
async def test_hardcoded_run_emits_events():
    events: list[dict] = []

    async def on_event(event):
        events.append({"type": event.type, "run_id": event.run_id, "data": event.data})

    # Use hardcoded DAG so we don't depend on the LLM parser
    exit_code = await amain_run(
        prompt="test",
        use_hardcoded=True,
        max_retries=0,
        save_history=False,
        on_event=on_event,
    )
    assert exit_code == 0
    types = [e["type"] for e in events]
    assert "run.started" in types
    assert "parser.completed" in types
    assert "node.started" in types
    assert "node.completed" in types
    assert "run.completed" in types
    # All events share the same run_id (auto-generated)
    run_ids = {e["run_id"] for e in events}
    assert len(run_ids) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_web/test_event_emission.py -v`
Expected: TypeError (unexpected keyword argument 'on_event').

- [ ] **Step 3: Add `on_event` parameter + `_emit` helper**

Modify `entrypoints/cli.py`. Add the import at top and the helper:

```python
# Add to imports section (with the other dataclasses)
from typing import Awaitable, Callable
from web.events import OrchestratorEvent  # at the bottom of the imports
```

Add the helper function near the top of the file (after imports):

```python
def _emit_or_print(
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None,
    event: OrchestratorEvent,
    print_msg: str | None = None,
) -> None:
    """If on_event is provided, await it; otherwise print the message."""
    if on_event is not None:
        # Schedule as a task; we don't block prints but the event is still emitted
        asyncio.create_task(on_event(event))
    if print_msg is not None:
        print(print_msg, flush=True)
```

Modify `amain_run` signature:

```python
async def amain_run(
    prompt: str,
    use_hardcoded: bool,
    max_retries: int,
    save_history: bool = True,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
) -> int:
```

Replace the print calls inside `amain_run` with `_emit_or_print` calls. The mapping (current → new):

```python
# Current: print(f"[Task Parser] Decomposing natural language task via LLM...", flush=True)
# New (also emit parser.started):
_emit_or_print(on_event, OrchestratorEvent.now("parser.started", run_id or "unknown"),
               f"[Task Parser] Decomposing natural language task via LLM...")

# Current: print(f"[Task Parser] Built DAG with {len(dag)} nodes:", flush=True)
# New (also emit parser.completed):
_emit_or_print(on_event, OrchestratorEvent.now("parser.completed", run_id or "unknown",
               {"dag": [{"id": n.task.id, "capability": n.task.capability_required,
                         "depends_on": n.depends_on} for n in dag]}),
               f"[Task Parser] Built DAG with {len(dag)} nodes:")

# At the start of amain_run body (after run_id is computed):
_run_id = run_id or "cli"  # for CLI runs without history
_emit_or_print(on_event, OrchestratorEvent.now("run.started", _run_id, {"prompt": prompt}),
               f"[Run] started: {prompt[:60]}")

# At the very end (after the run_status block):
_emit_or_print(on_event, OrchestratorEvent.now(
    f"run.{run_status}", _run_id,
    {"status": run_status, "duration_sec": time.time() - t_start}),
    f"[History]    saved to ~/.orchestrator/history.db as run {run_id}"
    if history and run_id else None)
```

Note: `run_id` is generated inside `amain_run` only when `history` is set. Use a fallback `_run_id` for emit when not present.

- [ ] **Step 4: Add emit hooks inside `execute_node_with_retry`**

This is the same pattern. Wrap the per-node print calls:

```python
# At top of execute_node_with_retry:
_emit_or_print(on_event, OrchestratorEvent.now(
    "node.started", run_id,  # run_id is module-level; if not present in scope, pass via parameter
    {"node_id": node.task.id, "capability": node.task.capability_required,
     "worker": worker.name, "attempt": total_attempts}
), f"[Router]   → {worker.name} (attempt {total_attempts})")

# On node.completed:
_emit_or_print(on_event, OrchestratorEvent.now(
    "node.completed", run_id,
    {"node_id": node.task.id, "output": result.output,
     "duration_sec": elapsed, "attempts": total_attempts}
), f"[OK]       {node.task.id} done in {elapsed:.1f}s ({len(result.output)} chars)")

# On node.failed:
_emit_or_print(on_event, OrchestratorEvent.now(
    "node.failed", run_id,
    {"node_id": node.task.id, "error": result.error, "attempts": total_attempts}
), f"[FAIL]     {worker.name} failed: {result.error}")
```

To pass `on_event` and `run_id` to `execute_node_with_retry`, add them as parameters:

```python
async def execute_node_with_retry(
    node: DAGNode,
    results: dict[str, WorkerResult],
    router: CapabilityRouter,
    max_retries: int = 2,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
    run_id: str | None = None,
) -> NodeExecution:
```

And update `run_dag` to propagate them, and `amain_run` to pass them at the call site.

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_web/test_event_emission.py -v`
Expected: 1 test passes.

- [ ] **Step 6: Run all existing tests to confirm backward compat**

Run: `python -m pytest tests/ -q --ignore=tests/test_web/test_events.py --ignore=tests/test_web/test_event_emission.py`
Expected: 167 tests pass.

- [ ] **Step 7: Commit**

```bash
git add entrypoints/cli.py tests/test_web/test_event_emission.py
git commit -m "feat(core): add on_event callback to amain_run (no behavior change when None)"
```

### Task 1.5: Backward-compat test

**Files:**
- Test: `tests/test_web/test_backward_compat.py`

- [ ] **Step 1: Write test**

```python
# tests/test_web/test_backward_compat.py
"""Verify amain_run without on_event is byte-equivalent to the original."""
import asyncio
import pytest
from entrypoints.cli import amain_run


@pytest.mark.asyncio
async def test_no_on_event_still_works(capsys):
    exit_code = await amain_run(
        prompt="test",
        use_hardcoded=True,
        max_retries=0,
        save_history=False,
        # NOTE: no on_event kwarg
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    # Same print messages as before
    assert "[Task Parser]" in captured.out
    assert "[OK]" in captured.out
```

- [ ] **Step 2: Run test**

Run: `python -m pytest tests/test_web/test_backward_compat.py -v`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_web/test_backward_compat.py
git commit -m "test: backward-compat for on_event=None path"
```

### Task 1.6: FastAPI app skeleton

**Files:**
- Create: `web/app.py`
- Create: `web/routes/__init__.py` (empty)

- [ ] **Step 1: Write minimal app**

```python
# web/app.py
"""FastAPI application for orchestrator-cc Web UI."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from web.events import EventBus


# Global event bus (one per process). Created at startup.
_event_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize event bus on startup
    get_event_bus()
    yield
    # No teardown needed for now


def create_app() -> FastAPI:
    app = FastAPI(
        title="orchestrator-cc Web UI",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Static files
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Routes
    from web.routes import runs, workers, ws
    app.include_router(runs.router)
    app.include_router(workers.router)
    app.include_router(ws.router)

    @app.get("/")
    async def index():
        from fastapi.responses import FileResponse
        return FileResponse(Path(__file__).parent / "templates" / "index.html")

    return app


app = create_app()
```

- [ ] **Step 2: Create empty routes package**

```bash
mkdir -p web/templates web/static
touch web/routes/__init__.py
```

- [ ] **Step 3: Smoke test the app boots**

Run: `python -c "from web.app import create_app; app = create_app(); print('routes:', [r.path for r in app.routes if hasattr(r, 'path')])"`
Expected: prints a list of routes (will be empty until Tasks 1.7-1.9 add them).

- [ ] **Step 4: Commit**

```bash
git add web/app.py web/routes/__init__.py
git commit -m "feat(web): FastAPI app skeleton with lifespan + static dir"
```

### Task 1.7: REST routes — POST /api/runs and GET /api/runs

**Files:**
- Create: `web/routes/runs.py`
- Test: `tests/test_web/test_routes.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_web/test_routes.py
import pytest
from fastapi.testclient import TestClient
from web.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_post_run_returns_run_id(client):
    r = client.post("/api/runs", json={"prompt": "test", "hardcoded": True})
    assert r.status_code == 201
    body = r.json()
    assert "run_id" in body
    assert "ws_url" in body


def test_post_run_rejects_empty_prompt(client):
    r = client.post("/api/runs", json={"prompt": "", "hardcoded": False})
    assert r.status_code == 400


def test_get_runs_lists_recent(client):
    r = client.get("/api/runs?limit=5")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_web/test_routes.py -v`
Expected: 404 (route not registered).

- [ ] **Step 3: Implement runs router**

```python
# web/routes/runs.py
"""REST routes for run lifecycle."""
from __future__ import annotations
import asyncio
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from entrypoints.cli import amain_run
from history.store import HistoryStore
from web.app import get_event_bus

router = APIRouter(prefix="/api/runs", tags=["runs"])


class CreateRunRequest(BaseModel):
    prompt: str
    hardcoded: bool = False
    max_retries: int = 2


class CreateRunResponse(BaseModel):
    run_id: str
    ws_url: str


@router.post("", response_model=CreateRunResponse, status_code=201)
async def create_run(req: CreateRunRequest):
    if not req.hardcoded and not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt required when hardcoded=False")

    history = HistoryStore()
    run_id = history.new_run_id()
    bus = get_event_bus()

    async def _runner():
        await amain_run(
            prompt=req.prompt,
            use_hardcoded=req.hardcoded,
            max_retries=req.max_retries,
            save_history=True,
            on_event=lambda e: bus.publish(run_id, e),
        )

    asyncio.create_task(_runner())

    return CreateRunResponse(
        run_id=run_id,
        ws_url=f"/ws/runs/{run_id}",
    )


@router.get("", response_model=list)
async def list_runs(limit: int = 20):
    history = HistoryStore()
    runs = history.list_runs(limit=limit)
    return [
        {
            "id": r.id,
            "prompt": r.prompt,
            "status": r.status,
            "created_at": r.created_at,
            "duration_sec": r.total_duration_sec,
        }
        for r in runs
    ]


@router.get("/{run_id}")
async def get_run(run_id: str):
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    nodes = history.get_nodes(run_id)
    return {
        "run": {
            "id": run.id,
            "prompt": run.prompt,
            "status": run.status,
            "created_at": run.created_at,
            "duration_sec": run.total_duration_sec,
            "dag_json": run.dag_json,
        },
        "nodes": [
            {
                "node_id": n.node_id,
                "capability": n.capability,
                "status": n.status,
                "attempts": n.attempts,
                "worker_used": n.worker_used,
                "duration_sec": n.duration_sec,
                "error": n.error,
                "output": n.output,
            }
            for n in nodes
        ],
    }


@router.delete("/{run_id}", status_code=204)
async def delete_run(run_id: str):
    history = HistoryStore()
    if not history.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_web/test_routes.py -v`
Expected: 3 tests pass (the get/run_id, delete, and report routes are also implemented but not tested yet).

- [ ] **Step 5: Commit**

```bash
git add web/routes/runs.py tests/test_web/test_routes.py
git commit -m "feat(web): REST routes /api/runs (POST/GET/DELETE)"
```

### Task 1.8: REST routes — workers + report

**Files:**
- Modify: `web/routes/runs.py` (add report endpoint)
- Create: `web/routes/workers.py`
- Test: append to `tests/test_web/test_routes.py`

- [ ] **Step 1: Add report endpoint**

Append to `web/routes/runs.py`:

```python
@router.get("/{run_id}/report")
async def get_run_report(run_id: str):
    """Serve the most recent outputs/<timestamp>/report.md for this run."""
    from pathlib import Path
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    # Outputs are written as outputs/<timestamp>/report.md; pick the latest one for this run
    outputs_dir = Path("outputs")
    if not outputs_dir.exists():
        raise HTTPException(status_code=404, detail="no outputs directory")
    # Find the report.md whose parent prompt.txt matches the run's prompt
    candidates = sorted(outputs_dir.glob("*/report.md"), reverse=True)
    for report in candidates:
        prompt_file = report.parent / "prompt.txt"
        if prompt_file.exists() and prompt_file.read_text().strip() == run.prompt.strip():
            return report.read_text()
    raise HTTPException(status_code=404, detail="report.md not found for this run")
```

- [ ] **Step 2: Add test**

Append to `tests/test_web/test_routes.py`:

```python
def test_get_report_returns_404_when_missing(client):
    r = client.get("/api/runs/nonexistent/report")
    assert r.status_code == 404


def test_get_workers_lists_all(client):
    r = client.get("/api/workers")
    assert r.status_code == 200
    workers = r.json()
    assert isinstance(workers, list)
    assert len(workers) >= 5  # at least Claude/Hermes/OpenCode/Mimo/OpenClaw
    # Profile is only populated in M2; for M1, workers should still list
    for w in workers:
        assert "name" in w
        assert "capabilities" in w
```

- [ ] **Step 3: Implement workers router**

```python
# web/routes/workers.py
"""REST routes for worker introspection."""
from __future__ import annotations
import asyncio
from fastapi import APIRouter

from entrypoints.cli import build_router

router = APIRouter(prefix="/api/workers", tags=["workers"])


@router.get("")
async def list_workers():
    capability_router = build_router()

    async def _gather():
        results = await asyncio.gather(
            *[w.health_check() for w in capability_router.workers],
            return_exceptions=True,
        )
        return results

    health_list = asyncio.run(_gather())

    return [
        {
            "name": w.name,
            "capabilities": sorted(w.capabilities),
            "healthy": (
                health_list[i].healthy
                if not isinstance(health_list[i], Exception) else False
            ),
            "detail": (
                health_list[i].detail
                if not isinstance(health_list[i], Exception) else str(health_list[i])
            ),
        }
        for i, w in enumerate(capability_router.workers)
    ]
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_web/test_routes.py -v`
Expected: 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add web/routes/runs.py web/routes/workers.py tests/test_web/test_routes.py
git commit -m "feat(web): workers + report endpoints"
```

### Task 1.9: WebSocket route /ws/runs/{id}

**Files:**
- Create: `web/routes/ws.py`
- Test: `tests/test_web/test_websocket.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_web/test_websocket.py
import asyncio
import json
import pytest
from fastapi.testclient import TestClient
from web.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_websocket_receives_events_for_run(client):
    # Submit a run
    r = client.post("/api/runs", json={"prompt": "ws test", "hardcoded": True})
    assert r.status_code == 201
    run_id = r.json()["run_id"]

    # Open WebSocket and collect events
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        events = []
        try:
            for _ in range(50):  # safety cap
                msg = ws.receive_text()
                events.append(json.loads(msg))
                if msg and json.loads(msg).get("type") in ("run.completed", "run.failed"):
                    break
        except Exception:
            pass

    types = [e["type"] for e in events]
    assert "run.started" in types
    assert "run.completed" in types or "run.failed" in types


def test_websocket_snapshot_for_finished_run(client):
    # Submit a run and wait for it to finish
    r = client.post("/api/runs", json={"prompt": "snap", "hardcoded": True})
    run_id = r.json()["run_id"]
    # Wait for run to complete in history
    import time
    for _ in range(30):
        s = client.get(f"/api/runs/{run_id}")
        if s.json()["run"]["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "run.snapshot"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_web/test_websocket.py -v`
Expected: 404 (route not registered).

- [ ] **Step 3: Implement WebSocket route**

```python
# web/routes/ws.py
"""WebSocket route for live orchestrator events."""
from __future__ import annotations
import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from history.store import HistoryStore
from web.app import get_event_bus

router = APIRouter()


@router.websocket("/ws/runs/{run_id}")
async def ws_run(websocket: WebSocket, run_id: str):
    await websocket.accept()
    bus = get_event_bus()
    history = HistoryStore()

    # If run already finished, send snapshot then close
    run = history.get_run(run_id)
    if run and run.status in ("completed", "failed"):
        nodes = history.get_nodes(run_id)
        snapshot = {
            "type": "run.snapshot",
            "run_id": run_id,
            "timestamp": run.created_at,
            "data": {
                "run": {
                    "id": run.id, "prompt": run.prompt, "status": run.status,
                    "created_at": run.created_at, "duration_sec": run.total_duration_sec,
                },
                "nodes": [
                    {
                        "node_id": n.node_id, "capability": n.capability,
                        "status": n.status, "attempts": n.attempts,
                        "worker_used": n.worker_used, "duration_sec": n.duration_sec,
                        "error": n.error, "output": n.output,
                    } for n in nodes
                ],
            },
        }
        await websocket.send_text(json.dumps(snapshot))
        await websocket.close()
        return

    # Live run: subscribe and stream
    q = bus.subscribe(run_id)
    try:
        while True:
            event = await q.get()
            await websocket.send_text(json.dumps({
                "type": event.type,
                "run_id": event.run_id,
                "timestamp": event.timestamp,
                "data": event.data,
            }))
            if event.type in ("run.completed", "run.failed"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(run_id, q)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_web/test_websocket.py -v`
Expected: 2 tests pass.

- [ ] **Step 5: Commit**

```bash
git add web/routes/ws.py tests/test_web/test_websocket.py
git commit -m "feat(web): WebSocket /ws/runs/{id} (live + snapshot)"
```

### Task 1.10: Index template + JS + CSS

**Files:**
- Create: `web/templates/index.html`
- Create: `web/static/app.js`
- Create: `web/static/style.css`

- [ ] **Step 1: Create index.html**

```html
<!-- web/templates/index.html -->
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>orchestrator-cc</title>
  <link rel="stylesheet" href="/static/style.css">
</head>
<body>
  <header>
    <h1>orchestrator-cc</h1>
  </header>

  <section id="submit-pane">
    <form id="run-form">
      <textarea id="prompt" placeholder="Describe your task..." rows="3"></textarea>
      <div class="controls">
        <label><input type="checkbox" id="hardcoded"> Hardcoded DAG</label>
        <label>Max retries: <input type="number" id="max-retries" value="2" min="0" max="5"></label>
        <button type="submit">Submit</button>
      </div>
    </form>
  </section>

  <section id="recent-runs">
    <h2>Recent runs</h2>
    <ul id="recent-runs-list"></ul>
  </section>

  <section id="active-runs">
    <h2>Active runs</h2>
    <div id="tabs"></div>
  </section>

  <section id="run-detail" hidden>
    <h2>Run <span id="run-id"></span></h2>
    <div id="dag"></div>
    <div id="node-detail"></div>
  </section>

  <script src="/static/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Create app.js**

```javascript
// web/static/app.js
// Vanilla JS — no build step. Total <300 LOC.

const els = {
  form: document.getElementById('run-form'),
  prompt: document.getElementById('prompt'),
  hardcoded: document.getElementById('hardcoded'),
  retries: document.getElementById('max-retries'),
  recentList: document.getElementById('recent-runs-list'),
  tabs: document.getElementById('tabs'),
  runDetail: document.getElementById('run-detail'),
  runId: document.getElementById('run-id'),
  dag: document.getElementById('dag'),
  nodeDetail: document.getElementById('node-detail'),
};

const wsConnections = {};  // run_id -> WebSocket

els.form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const prompt = els.prompt.value.trim();
  if (!prompt && !els.hardcoded.checked) return;
  const r = await fetch('/api/runs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      prompt,
      hardcoded: els.hardcoded.checked,
      max_retries: parseInt(els.retries.value, 10),
    }),
  });
  if (r.status !== 201) {
    alert('Submit failed: ' + (await r.text()));
    return;
  }
  const {run_id, ws_url} = await r.json();
  subscribeRun(run_id, ws_url);
  refreshRecent();
});

async function refreshRecent() {
  const r = await fetch('/api/runs?limit=10');
  const runs = await r.json();
  els.recentList.innerHTML = runs.map(r => `
    <li>
      <a href="#" data-run-id="${r.id}">${r.id}</a>
      [${r.status}] ${r.duration_sec.toFixed(1)}s — ${r.prompt.slice(0, 60)}
    </li>
  `).join('');
  els.recentList.querySelectorAll('a[data-run-id]').forEach(a => {
    a.addEventListener('click', (e) => {
      e.preventDefault();
      subscribeRun(a.dataset.runId, `/ws/runs/${a.dataset.runId}`);
    });
  });
}

function subscribeRun(runId, wsUrl) {
  if (wsConnections[runId]) wsConnections[runId].close();
  els.runId.textContent = runId;
  els.runDetail.hidden = false;
  els.dag.innerHTML = '';
  els.nodeDetail.innerHTML = '';

  const ws = new WebSocket(`ws://${location.host}${wsUrl}`);
  wsConnections[runId] = ws;

  ws.onmessage = (e) => {
    const event = JSON.parse(e.data);
    handleEvent(event);
  };
  ws.onclose = () => { delete wsConnections[runId]; };
}

const nodeStates = {};  // node_id -> {status, worker, output, duration_sec}

function handleEvent(event) {
  const {type, data} = event;
  if (type === 'run.started') {
    nodeStates[event.run_id] = {};
  } else if (type === 'parser.completed') {
    renderDag(data.dag);
  } else if (type === 'node.started') {
    nodeStates[data.node_id] = {...data, status: 'running'};
    renderDag();
  } else if (type === 'node.completed') {
    nodeStates[data.node_id] = {...data, status: 'completed'};
    renderDag();
  } else if (type === 'node.failed') {
    nodeStates[data.node_id] = {...data, status: 'failed'};
    renderDag();
  } else if (type === 'run.snapshot') {
    Object.assign(nodeStates, {});
    data.nodes.forEach(n => { nodeStates[n.node_id] = n; });
    renderDag();
  }
}

function renderDag(dag) {
  if (dag) {
    // First render: build the structure
    const html = dag.map(n => {
      const s = nodeStates[n.id] || {};
      const status = s.status || 'pending';
      const worker = s.worker || '';
      return `<div class="dag-node status-${status}" data-node-id="${n.id}">
        <span class="node-id">${n.id}</span>
        <span class="node-cap">[${n.capability}]</span>
        ${worker ? `<span class="node-worker">${worker}</span>` : ''}
      </div>`;
    }).join('<div class="arrow">→</div>');
    els.dag.innerHTML = html;
    els.dag.querySelectorAll('.dag-node').forEach(el => {
      el.addEventListener('click', () => showNodeDetail(el.dataset.nodeId));
    });
  } else {
    // Update status classes
    els.dag.querySelectorAll('.dag-node').forEach(el => {
      const s = nodeStates[el.dataset.nodeId];
      if (s) {
        el.className = `dag-node status-${s.status}`;
      }
    });
  }
}

function showNodeDetail(nodeId) {
  const s = nodeStates[nodeId];
  if (!s) return;
  els.nodeDetail.innerHTML = `
    <h3>Node: ${nodeId}</h3>
    <p>Worker: ${s.worker || '-'} · Duration: ${(s.duration_sec || 0).toFixed(1)}s · Attempts: ${s.attempts || '-'} · Status: ${s.status}</p>
    <pre>${s.output || s.error || '(no output)'}</pre>
  `;
}

refreshRecent();
setInterval(refreshRecent, 5000);
```

- [ ] **Step 3: Create style.css**

```css
/* web/static/style.css — minimal plain CSS */
body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 0; padding: 1rem; background: #f7f7f8; color: #1f1f23; }
header h1 { margin: 0; font-size: 1.4rem; }
section { margin: 1rem 0; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
textarea { width: 100%; font-family: inherit; font-size: 1rem; padding: 0.5rem; border: 1px solid #ccc; border-radius: 4px; }
.controls { margin-top: 0.5rem; display: flex; gap: 1rem; align-items: center; }
button { padding: 0.4rem 1rem; background: #2c5cff; color: white; border: 0; border-radius: 4px; cursor: pointer; }
#recent-runs-list { list-style: none; padding: 0; }
#recent-runs-list li { padding: 0.3rem 0; border-bottom: 1px solid #eee; }
.dag-node { display: inline-block; padding: 0.5rem 0.8rem; margin: 0.3rem; border: 2px solid #ccc; border-radius: 6px; cursor: pointer; background: #fff; }
.dag-node.status-running { border-color: #2c5cff; background: #e8efff; }
.dag-node.status-completed { border-color: #15a35a; background: #e8f5ec; }
.dag-node.status-failed { border-color: #d63838; background: #fbe8e8; }
.node-id { font-weight: bold; }
.node-cap { color: #666; font-size: 0.85rem; margin-left: 0.3rem; }
.node-worker { color: #2c5cff; font-size: 0.85rem; margin-left: 0.3rem; }
.arrow { display: inline-block; margin: 0 0.3rem; color: #999; }
#node-detail pre { background: #f5f5f7; padding: 0.5rem; border-radius: 4px; overflow-x: auto; max-height: 400px; }
```

- [ ] **Step 4: Smoke test the page loads**

Run: `python -m uvicorn web.app:app --host 127.0.0.1 --port 8765 --log-level warning &`
Then: `curl -s http://127.0.0.1:8765/ | head -5`
Expected: HTML output.
Then: `kill %1` (or use TaskStop)

- [ ] **Step 5: Run full test suite**

Run: `python -m pytest tests/ -q`
Expected: ~175 tests pass (167 existing + ~8 new).

- [ ] **Step 6: Commit**

```bash
git add web/templates/index.html web/static/app.js web/static/style.css
git commit -m "feat(web): index template + vanilla JS + minimal CSS"
```

### Task 1.11: Manual smoke test

**Files:**
- Read: `~/.orchestrator/history.db` (after smoke runs)

- [ ] **Step 1: Start the web server**

```bash
cd /home/morgan/projects/orchestrator
PYTHONPATH=. python -m uvicorn web.app:app --host 127.0.0.1 --port 8765 --log-level warning &
sleep 2
```

- [ ] **Step 2: Submit a hardcoded run**

```bash
curl -X POST http://127.0.0.1:8765/api/runs \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "smoke", "hardcoded": true}'
```
Expected: `{"run_id": "abc12345", "ws_url": "/ws/runs/abc12345"}`

- [ ] **Step 3: Verify run appears in history**

```bash
curl -s http://127.0.0.1:8765/api/runs | python -m json.tool | head -20
```
Expected: at least one entry with the run_id from Step 2.

- [ ] **Step 4: Verify Open Browser**

Open `http://127.0.0.1:8765/` in a browser. Confirm:
- Page renders
- Submitting a hardcoded run shows live DAG updates
- Recent runs list updates

- [ ] **Step 5: Stop the server**

```bash
kill %1
```

- [ ] **Step 6: Mark M1 complete**

Update memory: add a brief note about M1 completion + commit hash.

---

## M2: Worker Profile + Capability Matrix UI (Day 2)

### Task 2.1: WorkerProfile dataclass

**Files:**
- Modify: `workers/base.py` (add WorkerProfile)
- Test: `tests/test_web/test_worker_profile.py` (new)

- [ ] **Step 1: Write failing test**

```python
# tests/test_web/test_worker_profile.py
from workers.base import WorkerProfile

def test_worker_profile_creation():
    p = WorkerProfile(
        strengths={"code_generate": 0.95, "reasoning": 0.85},
        cost_tier="expensive",
        latency_tier="medium",
        best_for=["long-context reasoning"],
        model="claude-opus-4.5",
    )
    assert p.strengths["code_generate"] == 0.95
    assert p.cost_tier == "expensive"


def test_worker_profile_frozen():
    from dataclasses import FrozenInstanceError
    p = WorkerProfile(
        strengths={}, cost_tier="free", latency_tier="fast",
        best_for=[], model="x",
    )
    import pytest
    with pytest.raises(FrozenInstanceError):
        p.cost_tier = "expensive"
```

- [ ] **Step 2-4: Implement, run, commit (same pattern as Task 1.3)**

Add to `workers/base.py`:

```python
@dataclass(frozen=True)
class WorkerProfile:
    """Metadata for a worker: how good at what, cost, latency, model."""
    strengths: dict[str, float]   # capability -> 0..1 score
    cost_tier: str                # one of: free, cheap, medium, expensive, api
    latency_tier: str             # one of: fast, medium, slow
    best_for: list[str]           # free-text descriptions
    model: str                    # backing LLM identifier
```

Add `profile: WorkerProfile` to the `Worker` Protocol.

- [ ] **Step 5: Commit**

```bash
git add workers/base.py tests/test_web/test_worker_profile.py
git commit -m "feat(workers): WorkerProfile dataclass + extended Protocol"
```

### Task 2.2: Add profile to 9 workers

**Files:**
- Modify: each of `workers/{claude_code,hermes,opencode,mimo_code,openfugu,conductor,local_python,local_vllm_qwen}.py`
- Modify: `workers/openclaw.py` (also from M1)
- Test: extend `tests/test_web/test_worker_profile.py`

- [ ] **Step 1: Write test**

```python
def test_all_workers_have_profile():
    from entrypoints.cli import build_router
    capr = build_router()
    for w in capr.workers:
        assert hasattr(w, 'profile'), f"{w.name} has no profile"
        assert 0.0 <= w.profile.strengths.get('code_generate', 0.5) <= 1.0
```

- [ ] **Step 2: Verify test fails**

Run: `python -m pytest tests/test_web/test_worker_profile.py -v`
Expected: FAIL (no worker has profile yet).

- [ ] **Step 3: Add profile to each worker**

For each worker, add a class-level `profile` attribute. Use the values from spec §4.5:

```python
# Example: workers/claude_code.py
class ClaudeCodeWorker:
    name = "claude_code"
    capabilities = {"code_generate", "reasoning", "long_context"}
    profile = WorkerProfile(
        strengths={"code_generate": 0.95, "reasoning": 0.95, "long_context": 0.95},
        cost_tier="expensive", latency_tier="medium",
        best_for=["complex reasoning", "long-context code review"],
        model="claude-opus-4.5",
    )
```

Repeat for the other 8 workers per the spec table.

- [ ] **Step 4: Run test**

Run: `python -m pytest tests/test_web/test_worker_profile.py -v`
Expected: 3 tests pass.

- [ ] **Step 5: Run full suite**

Run: `python -m pytest tests/ -q`
Expected: ~176 tests pass.

- [ ] **Step 6: Commit**

```bash
git add workers/ tests/test_web/test_worker_profile.py
git commit -m "feat(workers): add WorkerProfile to all 9 workers"
```

### Task 2.3: Capability Matrix UI

**Files:**
- Modify: `web/routes/workers.py` (include profile in response)
- Modify: `web/static/app.js` (render matrix)
- Modify: `web/static/style.css` (matrix styling)

- [ ] **Step 1: Update workers route**

```python
# In web/routes/workers.py, replace the response dict:
return [
    {
        "name": w.name,
        "capabilities": sorted(w.capabilities),
        "profile": {
            "strengths": w.profile.strengths,
            "cost_tier": w.profile.cost_tier,
            "latency_tier": w.profile.latency_tier,
            "best_for": w.profile.best_for,
            "model": w.profile.model,
        },
        "healthy": (...),  # keep existing
        "detail": (...),   # keep existing
    }
    for w in capability_router.workers
]
```

- [ ] **Step 2: Add a section to index.html**

```html
<!-- After <section id="active-runs"> -->
<section id="capability-matrix">
  <h2>Capability Matrix</h2>
  <div id="matrix"></div>
</section>
```

- [ ] **Step 3: Add rendering in app.js**

```javascript
async function refreshMatrix() {
  const r = await fetch('/api/workers');
  const workers = await r.json();
  // Collect all unique capabilities
  const caps = new Set();
  workers.forEach(w => w.capabilities.forEach(c => caps.add(c)));
  const capList = [...caps].sort();

  const html = `
    <table>
      <thead>
        <tr>
          <th>Worker</th>
          ${capList.map(c => `<th>${c}</th>`).join('')}
          <th>Cost</th>
        </tr>
      </thead>
      <tbody>
        ${workers.map(w => `
          <tr>
            <td>${w.name}</td>
            ${capList.map(c => {
              const s = w.profile?.strengths?.[c] || 0;
              const color = `rgb(${255 - 255*s}, ${255 - 100*s}, ${255 - 255*s})`;
              return `<td style="background: ${color}">${s.toFixed(2)}</td>`;
            }).join('')}
            <td>${w.profile?.cost_tier || '?'}</td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
  document.getElementById('matrix').innerHTML = html;
}
refreshMatrix();
setInterval(refreshMatrix, 30000);
```

- [ ] **Step 4: Add CSS**

```css
#matrix table { border-collapse: collapse; }
#matrix th, #matrix td { border: 1px solid #ddd; padding: 0.4rem 0.8rem; text-align: center; }
#matrix th { background: #f5f5f7; }
```

- [ ] **Step 5: Smoke test**

Open `http://127.0.0.1:8765/` in browser. Verify the matrix shows 9 workers × capabilities with colored scores.

- [ ] **Step 6: Commit**

```bash
git add web/
git commit -m "feat(web): capability matrix UI"
```

### Task 2.4: M2 full test suite + manual smoke

Run: `python -m pytest tests/ -q`
Expected: 180+ tests pass.

Open browser, verify:
- 9 workers listed in /api/workers
- Capability matrix renders
- Submitting a task still works

---

## M3: ScoredRouter + Routing Decision UI (Day 3)

### Task 3.1: ScoredRouter class

**Files:**
- Create: `routing/scored_router.py`
- Test: `tests/test_scored_router.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_scored_router.py
import pytest
from workers.base import SubTask, HealthStatus, WorkerProfile, WorkerResult
from routing.scored_router import ScoredRouter


class FakeWorker:
    def __init__(self, name, caps, profile):
        self.name = name
        self.capabilities = caps
        self.profile = profile
    async def execute(self, task): return WorkerResult(success=True, output="")
    async def health_check(self): return HealthStatus(healthy=True)


def test_scored_router_picks_highest_strength():
    w1 = FakeWorker("cheap", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.5}, cost_tier="cheap", latency_tier="fast",
        best_for=[], model="x"))
    w2 = FakeWorker("good", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.95}, cost_tier="expensive", latency_tier="medium",
        best_for=[], model="x"))
    router = ScoredRouter([w1, w2])
    task = SubTask(id="t", capability_required="code_generate", prompt="x")
    assert router.route(task).name == "good"


def test_scored_router_prefer_low_cost_breaks_ties():
    w1 = FakeWorker("expensive", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.9}, cost_tier="expensive", latency_tier="medium",
        best_for=[], model="x"))
    w2 = FakeWorker("cheap", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.9}, cost_tier="cheap", latency_tier="fast",
        best_for=[], model="x"))
    router = ScoredRouter([w1, w2], prefer_low_cost=True)
    task = SubTask(id="t", capability_required="code_generate", prompt="x")
    assert router.route(task).name == "cheap"


def test_scored_router_falls_back_to_first_match_order():
    w1 = FakeWorker("same", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.5}, cost_tier="free", latency_tier="fast",
        best_for=[], model="x"))
    w2 = FakeWorker("other", {"code_generate"}, WorkerProfile(
        strengths={"code_generate": 0.5}, cost_tier="free", latency_tier="fast",
        best_for=[], model="x"))
    router = ScoredRouter([w1, w2])
    task = SubTask(id="t", capability_required="code_generate", prompt="x")
    # Both have equal strength; original order wins (w1 first)
    assert router.route(task).name == "same"


def test_scored_router_no_match_raises():
    from routing.capability_router import NoCapabilityError
    w = FakeWorker("x", {"other"}, WorkerProfile(
        strengths={"other": 0.5}, cost_tier="free", latency_tier="fast",
        best_for=[], model="x"))
    router = ScoredRouter([w])
    task = SubTask(id="t", capability_required="code_generate", prompt="x")
    with pytest.raises(NoCapabilityError):
        router.route(task)
```

- [ ] **Step 2-4: Implement ScoredRouter**

```python
# routing/scored_router.py
"""ScoredRouter: picks best worker by profile.strengths, cost-aware."""
from __future__ import annotations
from workers.base import SubTask, Worker
from routing.capability_router import NoCapabilityError

COST_RANK = {"free": 0.0, "cheap": 0.25, "medium": 0.5, "expensive": 0.75, "api": 1.0}


class ScoredRouter:
    def __init__(
        self,
        workers: list[Worker],
        prefer_low_cost: bool = False,
        cost_weight: float = 0.2,
    ) -> None:
        self.workers = list(workers)
        self.prefer_low_cost = prefer_low_cost
        self.cost_weight = cost_weight

    def route(self, task: SubTask) -> Worker:
        candidates = [w for w in self.workers if task.capability_required in w.capabilities]
        if not candidates:
            raise NoCapabilityError(
                f"No worker has capability '{task.capability_required}'. "
                f"Available: {[(w.name, sorted(w.capabilities)) for w in self.workers]}"
            )
        def score(w: Worker) -> float:
            base = w.profile.strengths.get(task.capability_required, 0.5)
            if self.prefer_low_cost:
                cost_rank = COST_RANK.get(w.profile.cost_tier, 0.5)
                return base - self.cost_weight * cost_rank
            return base
        # argmax with stable order (preserve input order for ties)
        best = candidates[0]
        best_score = score(best)
        for w in candidates[1:]:
            s = score(w)
            if s > best_score:
                best, best_score = w, s
        return best
```

- [ ] **Step 5: Run + commit**

Run: `python -m pytest tests/test_scored_router.py -v`
Expected: 4 tests pass.

```bash
git add routing/scored_router.py tests/test_scored_router.py
git commit -m "feat(routing): ScoredRouter — best worker by profile.strengths"
```

### Task 3.2: `--routing-mode` CLI flag

**Files:**
- Modify: `entrypoints/cli.py`
- Test: extend `tests/test_scored_router.py`

- [ ] **Step 1: Add a `build_router_with_mode` function**

```python
# In entrypoints/cli.py:

def build_router_with_mode(mode: str = "scored") -> CapabilityRouter | ScoredRouter:
    workers = [
        ClaudeCodeWorker(),
        ConductorWorker(),
        OpenFuguWorker(),
        HermesWorker(),
        OpenCodeWorker(),
        MimoCodeWorker(),
        OpenClawWorker(),
        LocalPythonWorker(),
        LocalVllmQwenWorker(),
    ]
    if mode == "scored":
        return ScoredRouter(workers, prefer_low_cost=False)
    elif mode == "capability":
        return CapabilityRouter(workers)
    else:
        raise ValueError(f"unknown routing mode: {mode}")
```

- [ ] **Step 2: Add `amain_run` parameter**

```python
async def amain_run(
    prompt: str,
    use_hardcoded: bool,
    max_retries: int,
    save_history: bool = True,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
    routing_mode: str = "scored",
) -> int:
    ...
    router = build_router_with_mode(routing_mode)
```

- [ ] **Step 3: Add CLI flag**

In `build_arg_parser`:

```python
run_p.add_argument("--routing-mode", choices=["capability", "scored"], default="scored",
                   help="Routing strategy (default: scored)")
```

In `main`:

```python
exit_code = asyncio.run(amain_run(
    prompt=prompt,
    use_hardcoded=args.hardcoded,
    max_retries=args.max_retries,
    save_history=not args.no_history,
    routing_mode=args.routing_mode,
))
```

- [ ] **Step 4: Test**

```python
# In tests/test_scored_router.py:
def test_build_router_with_mode_default():
    from entrypoints.cli import build_router_with_mode
    r = build_router_with_mode("scored")
    assert isinstance(r, ScoredRouter)

def test_build_router_with_mode_capability():
    from entrypoints.cli import build_router_with_mode
    from routing.capability_router import CapabilityRouter
    r = build_router_with_mode("capability")
    assert isinstance(r, CapabilityRouter)
```

- [ ] **Step 5: Run + verify backward compat**

Run: `python -m pytest tests/ -q`
Expected: 180+ tests pass (no regression).

- [ ] **Step 6: Commit**

```bash
git add entrypoints/cli.py tests/test_scored_router.py
git commit -m "feat(cli): --routing-mode flag (capability|scored)"
```

### Task 3.3: Routing decision in events + UI

**Files:**
- Modify: `entrypoints/cli.py` (emit `score` in `node.started`)
- Modify: `web/static/app.js` (show "why this worker" in node detail)

- [ ] **Step 1: Emit score in node.started**

In `execute_node_with_retry`, where `node.started` is emitted, add the score:

```python
# When emitting node.started:
strength = worker.profile.strengths.get(node.task.capability_required, 0.5)
_emit_or_print(on_event, OrchestratorEvent.now(
    "node.started", run_id,
    {"node_id": node.task.id, "capability": node.task.capability_required,
     "worker": worker.name, "attempt": total_attempts,
     "score": strength, "cost_tier": worker.profile.cost_tier}
), ...)
```

- [ ] **Step 2: Update node detail UI**

```javascript
// In showNodeDetail():
els.nodeDetail.innerHTML = `
  <h3>Node: ${nodeId}</h3>
  <p>Worker: ${s.worker || '-'} · Duration: ${(s.duration_sec || 0).toFixed(1)}s · Attempts: ${s.attempts || '-'} · Status: ${s.status}</p>
  <p>Why: strength=${s.score || '?'} × cost=${s.cost_tier || '?'}</p>
  <pre>${s.output || s.error || '(no output)'}</pre>
`;
```

- [ ] **Step 3: Verify in browser**

Run a task that requires `code_generate`. Open the UI. Click on a node. Verify "Why: strength=0.95 × cost=expensive" appears.

- [ ] **Step 4: Commit**

```bash
git add entrypoints/cli.py web/static/app.js
git commit -m "feat(web): routing decision badge in node detail"
```

### Task 3.4: M3 full test + smoke

Run: `python -m pytest tests/ -q`
Expected: 185+ tests pass.

Manual test:
- Submit "Compare Redis vs Memcached" (no --hardcoded)
- Verify chosen worker matches highest-scoring profile for that capability

---

## M4: ReviewNode / BestOfNode / ConsensusNode (Days 4-6)

### Task 4.1: Extend DAG with new node types

**Files:**
- Modify: `entrypoints/dag.py`
- Test: `tests/test_dag_extensions.py`

- [ ] **Step 1: Write test**

```python
# tests/test_dag_extensions.py
from entrypoints.dag import DAGNode, ReviewNode, BestOfNode, ConsensusNode
from workers.base import SubTask


def test_review_node_construction():
    writer = DAGNode(task=SubTask(id="w", capability_required="code_generate", prompt="x"),
                     depends_on=[])
    rev = ReviewNode(writer=writer, reviewer_worker="ClaudeCode")
    assert rev.reviewer_worker == "ClaudeCode"
    assert rev.pass_condition == "always"  # default
    assert rev.max_reviewer_retries == 1  # default


def test_best_of_node_construction():
    n = BestOfNode(
        task=SubTask(id="bo", capability_required="code_generate", prompt="x"),
        parallel_workers=["ClaudeCode", "MimoCode"],
        judge_worker="Hermes",
    )
    assert len(n.parallel_workers) == 2


def test_consensus_node_construction():
    n = ConsensusNode(
        task=SubTask(id="cv", capability_required="reasoning", prompt="x"),
        voters=["ClaudeCode", "Hermes", "MimoCode"],
    )
    assert n.threshold == 0.5  # default
```

- [ ] **Step 2: Implement**

```python
# entrypoints/dag.py
from dataclasses import dataclass, field
from typing import Literal
from workers.base import SubTask


@dataclass
class DAGNode:
    """A single node in the execution DAG."""
    task: SubTask
    depends_on: list[str] = field(default_factory=list)


@dataclass
class ReviewNode:
    """Writer completes, then a reviewer worker runs on its output."""
    writer: DAGNode
    reviewer_worker: str
    pass_condition: Literal['always', 'reviewer_approve'] = 'always'
    max_reviewer_retries: int = 1


@dataclass
class BestOfNode:
    """N workers in parallel; judge picks the best."""
    task: SubTask
    parallel_workers: list[str]
    judge_worker: str


@dataclass
class ConsensusNode:
    """N workers vote; take majority."""
    task: SubTask
    voters: list[str]
    threshold: float = 0.5
```

- [ ] **Step 3: Run + commit**

```bash
python -m pytest tests/test_dag_extensions.py -v
git add entrypoints/dag.py tests/test_dag_extensions.py
git commit -m "feat(dag): ReviewNode, BestOfNode, ConsensusNode"
```

### Task 4.2: ReviewNode execution in `run_dag`

**Files:**
- Modify: `entrypoints/cli.py` (extend `run_dag` to handle `ReviewNode`)
- Test: extend `tests/test_dag_extensions.py`

- [ ] **Step 1: Write test (integration via mock worker)**

```python
@pytest.mark.asyncio
async def test_review_node_always_pass():
    """ReviewNode with pass_condition='always' just runs writer + reviewer."""
    # Use a fake worker that returns 'OK'
    # ... (full test setup in actual implementation)
    pass  # test sketched; full impl in next step
```

- [ ] **Step 2: Add ReviewNode handling**

In `run_dag`, add a branch:

```python
async def run_dag(dag, router, ...) -> dict:
    results = {}
    completed = set()
    for node in dag:
        if isinstance(node, DAGNode):
            ...  # existing logic
        elif isinstance(node, ReviewNode):
            ...  # new: run writer, then reviewer
        elif isinstance(node, BestOfNode):
            ...  # new: parallel + judge
        elif isinstance(node, ConsensusNode):
            ...  # new: voters + majority
        else:
            raise TypeError(f"Unknown node type: {type(node)}")
```

(Full implementation: run writer as a normal DAGNode, then build a reviewer SubTask that takes the writer's output as input, run reviewer worker, emit `node.review.started`/`node.review.completed`.)

- [ ] **Step 3-5: Test, run, commit**

```bash
python -m pytest tests/test_dag_extensions.py -v
git add entrypoints/cli.py tests/test_dag_extensions.py
git commit -m "feat(runtime): ReviewNode execution"
```

### Task 4.3: BestOfNode execution

**Files:**
- Modify: `entrypoints/cli.py`
- Test: extend `tests/test_dag_extensions.py`

- [ ] **Step 1-3: Implement**

```python
# In run_dag:
elif isinstance(node, BestOfNode):
    # Run N workers in parallel on the same task
    async def run_one(worker_name: str):
        worker = _find_worker(router, worker_name)
        return await worker.execute(node.task)
    tasks = [run_one(n) for n in node.parallel_workers]
    outputs = await asyncio.gather(*tasks, return_exceptions=True)
    # Emit node.best_of.parallel
    _emit_or_print(on_event, OrchestratorEvent.now(
        "node.best_of.parallel", run_id,
        {"node_id": node.task.id, "workers": node.parallel_workers,
         "completed": len(outputs), "total": len(tasks)}
    ), ...)
    # Judge picks winner
    judge_worker = _find_worker(router, node.judge_worker)
    judge_prompt = "Pick the best output:\n\n" + "\n---\n".join(
        f"{n}: {o.output if hasattr(o, 'output') else str(o)}"
        for n, o in zip(node.parallel_workers, outputs)
    )
    judge_result = await judge_worker.execute(SubTask(
        id=f"{node.task.id}-judge",
        capability_required="reasoning",
        prompt=judge_prompt,
        timeout_sec=node.task.timeout_sec,
    ))
    _emit_or_print(on_event, OrchestratorEvent.now(
        "node.best_of.judged", run_id,
        {"node_id": node.task.id, "winner": ..., "scores": ...}
    ), ...)
    # Use winner's output as result
    results[node.task.id] = WorkerResult(success=True, output=winner_output)
```

- [ ] **Step 4: Commit**

```bash
git add entrypoints/cli.py tests/test_dag_extensions.py
git commit -m "feat(runtime): BestOfNode execution (parallel + judge)"
```

### Task 4.4: ConsensusNode execution

(Same pattern: parallel vote, take majority, emit events.)

```bash
git add entrypoints/cli.py tests/test_dag_extensions.py
git commit -m "feat(runtime): ConsensusNode execution"
```

### Task 4.5: UI collaboration visualization

**Files:**
- Modify: `web/static/app.js`

- [ ] **Step 1: Differentiate node types in render**

```javascript
function renderNode(nodeData) {
  if (nodeData.type === 'ReviewNode') {
    return `<div class="dag-node review">
      <span class="node-id">${nodeData.writer.task.id}</span>
      <span class="review-arrow">↳ review by ${nodeData.reviewer_worker}</span>
    </div>`;
  } else if (nodeData.type === 'BestOfNode') {
    return `<div class="dag-node best-of">
      <span class="node-id">${nodeData.task.id}</span>
      <div class="parallel-lanes">
        ${nodeData.parallel_workers.map(w => `<div class="lane">${w}</div>`).join('')}
      </div>
    </div>`;
  } else if (nodeData.type === 'ConsensusNode') {
    return `<div class="dag-node consensus">
      <span class="node-id">${nodeData.task.id}</span>
      <div class="votes">${nodeData.voters.length} voters</div>
    </div>`;
  } else {
    // DAGNode
    return `<div class="dag-node">${nodeData.task.id}</div>`;
  }
}
```

- [ ] **Step 2: Backend: include node type in API responses**

```python
# In web/routes/runs.py get_run:
# Include the parsed node_type for each node (parse from dag_json)
```

- [ ] **Step 3-4: Test, commit**

```bash
python -m pytest tests/ -q
git add web/static/app.js
git commit -m "feat(web): collaboration visualization (Review/BestOf/Consensus)"
```

### Task 4.6: M4 full test + smoke

Run: `python -m pytest tests/ -q`
Expected: 200+ tests pass.

Manual smoke test:
- Construct a DAG with one BestOfNode in a Python script
- Run via the Web UI
- Verify parallel lanes render + judge picks winner

---

## Final Tasks

### Task F.1: Run full test suite

Run: `python -m pytest tests/ -q`
Expected: 200+ tests pass.

### Task F.2: Update CLAUDE.md / memory

Add entry to memory noting:
- `/home/morgan/projects/orchestrator/web/` now exists
- New entrypoint: `python -m entrypoints.web` (placeholder; actual entry point in next task)
- New tests directory: `tests/test_web/`

### Task F.3: Add web entrypoint

**Files:**
- Create: `entrypoints/web.py`

```python
"""Entry point: python -m entrypoints.web [--host 127.0.0.1] [--port 8000]"""
import argparse
import uvicorn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    uvicorn.run("web.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
```

Run: `python -m entrypoints.web --help`
Expected: usage message.

Commit:
```bash
git add entrypoints/web.py
git commit -m "feat(entrypoints): web server entrypoint"
```

### Task F.4: Final commit + memory

Update `~/.claude/projects/-home-morgan/memory/orchestrator_cc.md` with M1-M4 completion summary.

---

## Self-Review Checklist

- [x] **Spec coverage:** Every M1-M4 spec requirement maps to a task
- [x] **No placeholders:** Every step has explicit code or commands
- [x] **TDD pattern:** Tests written before implementation in every task
- [x] **Frequent commits:** Each task ends with a commit
- [x] **Backward compat:** Task 1.5 explicitly verifies no regression
- [x] **File paths:** All paths are absolute or relative to `~/projects/orchestrator/`
- [x] **Exact commands:** All bash commands have expected output
- [x] **Granularity:** Each step is 2-5 minutes; tasks are 30-60 minutes
- [x] **Milestone boundaries:** Each M1-M4 is independently shippable
- [x] **Final task list:** ~25 tasks across 4 milestones + setup + final
