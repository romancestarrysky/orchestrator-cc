# Orchestrator-cc Web UI + Multi-Agent Coordination — Design Spec

**Date**: 2026-07-25
**Author**: Morgan (via brainstorming with Claude)
**Status**: Draft (awaiting user review)
**Project location**: `/home/morgan/projects/orchestrator/`
**Supersedes**: n/a (this is a new feature on top of orchestrator-cc Phase 1-7)

---

## 1. Motivation

orchestrator-cc (Phases 1-7) currently exposes only a CLI (`entrypoints/cli.py`) and a REPL (`entrypoints/shell.py`). Morgan runs 5 independent external AI Agent programs (Claude Code / Mimo Code / Hermes / OpenClaw / OpenCode), each connected to a different LLM API, with materially different strengths, costs, and latency. Today:

- **OpenClawWorker is missing** — only 4 of the 5 CLI agents have a Worker Adapter.
- **The 4 CLI workers all declare the same capability set** (`{code_generate, reasoning, long_context}`), so `CapabilityRouter` treats them as identical fallback candidates instead of distinct tools.
- **The closest view into a live run is REPL stdout** — there is no way to see which worker handled which node, no streaming pipeline, no run timeline.
- **No cross-agent collaboration patterns** — the DAG only models linear `depends_on`; there is no notion of "Agent A writes, Agent B reviews, Agent C revises".

This spec delivers a **Web UI for orchestrator-cc** plus a **multi-agent coordination layer** that makes the 5 heterogeneous agents visibly distinct and routeable, and lets DAGs compose them in collaboration patterns (review, best-of, consensus).

---

## 2. Goals & Non-Goals

### v1 Goals (Web UI — M1/M2)

- Provide a Web UI for submitting natural-language tasks and watching them execute in real time.
- Surface a per-worker "Capability Matrix" so users can see which agent is best at which task.
- Subscribe to a per-run WebSocket stream and render DAG node status, worker choice, retries, and live output.
- Add `OpenClawWorker` so all 5 CLI agents appear in the UI.
- Keep zero impact on existing 167 tests when `on_event=None` is passed.

### v2 Goals (Multi-Agent Coordination — M3/M4)

- Extend `Worker` Protocol with `profile: WorkerProfile` (strengths, cost_tier, latency_tier, best_for, model).
- Add `ScoredRouter` that picks the best worker by `strengths[capability]`, cost-aware if requested.
- Add three collaboration node types: `ReviewNode`, `BestOfNode`, `ConsensusNode`.
- Make routing decisions visible in the UI (per-node "why this worker" rationale).

### Non-Goals

- Multi-user auth / RBAC / LAN exposure (127.0.0.1 only).
- Coze-studio / Paseo / Herdr integration as alternate orchestrator backends.
- Streaming partial LLM tokens during a single node (only full-node output is pushed).
- Federated / remote worker registration (only local CLI workers).
- Migrating the existing hardcoded CSV_REPORT_DAG onto the new node types (only new runs use them).

---

## 3. Architecture

### 3.1 Process Model

```
┌────────────────────────────────────────────────────────────────────┐
│  Browser  (vanilla JS, ~300 LOC)                                    │
│  - Index page: prompt + recent runs                                │
│  - Run page: live DAG + per-node output + capability matrix        │
└────────────────────────────┬───────────────────────────────────────┘
                             │ WebSocket + REST
┌────────────────────────────▼───────────────────────────────────────┐
│  FastAPI app  (entrypoints/web.py)  — 127.0.0.1:8000               │
│  ┌─────────────────────┐  ┌──────────────────────────────────────┐ │
│  │ REST routes         │  │ WebSocket route /ws/runs/{id}        │ │
│  │ POST /api/runs      │  │ - subscribes to EventBus for run_id │ │
│  │ GET  /api/runs      │  │ - emits OrchestratorEvent frames    │ │
│  │ GET  /api/runs/{id} │  │ - accepts {type:"cancel"} client→   │ │
│  │ DELETE /api/runs/{id} │  server (v2 only)                    │ │
│  └──────────┬──────────┘  └──────────┬───────────────────────────┘ │
│             │                         │                             │
│  ┌──────────▼─────────────────────────▼───────────────────────────┐ │
│  │ EventBus (web/events.py)                                       │ │
│  │   run_id → set[WebSocket] : publish() fan-out                  │ │
│  └──────────────┬──────────────────────────────────────────────────┘ │
│                 │ asyncio.create_task                                │
│  ┌──────────────▼──────────────────────────────────────────────────┐ │
│  │ orchestrator-cc core (existing, refactored)                     │ │
│  │  - amain_run(prompt, on_event=bus)                              │ │
│  │  - HistoryStore (SQLite at ~/.orchestrator/history.db)          │ │
│  │  - CapabilityRouter (existing first-match)                      │ │
│  │  - ScoredRouter (NEW, additive)                                 │ │
│  │  - Workers: ClaudeCode, Hermes, OpenCode, MimoCode, OpenClaw,  │ │
│  │             OpenFugu, Conductor, LocalPython, LocalVllmQwen     │ │
│  └─────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────┘
```

The CLI and REPL entrypoints (`entrypoints/cli.py`, `entrypoints/shell.py`) are **unchanged** and remain canonical. The Web UI is a new optional entrypoint.

### 3.2 Scope Layers

The work is split into five concerns:

| Layer | Responsibility | Example files | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|---|
| **A. Worker Adapter** | Wrap one external CLI as a Worker | `workers/openclaw.py` | ✅ |   |   |   |
| **A+. Callback refactor** | Add `on_event` to `amain_run` (no functional change) | `entrypoints/cli.py` | ✅ |   |   |   |
| **B. Worker Profile** | Declare strengths, cost, latency per worker | `workers/base.py` (extended) |   | ✅ |   |   |
| **B+. Profile population** | Add `profile` attribute to all 9 Workers | all `workers/*.py` |   | ✅ |   |   |
| **C. Router** | Pick the best worker for a task | `routing/scored_router.py` |   |   | ✅ |   |
| **D. DAG Node Types** | Collaboration patterns beyond linear flow | `entrypoints/dag.py` (extended) |   |   |   | ✅ |
| **Web UI** | Frontend + FastAPI server + EventBus | `web/` directory | base | capability matrix | routing decision | collab viz |

---

## 4. Components

### 4.1 EventBus (`web/events.py`, ~80 LOC)

```python
@dataclass(frozen=True)
class OrchestratorEvent:
    type: str         # e.g. "node.started"
    run_id: str
    timestamp: str    # ISO8601
    data: dict        # payload

class EventBus:
    """Per-run fan-out: each run_id has its own set of subscriber queues."""
    def __init__(self) -> None: ...
    def subscribe(self, run_id: str) -> asyncio.Queue[OrchestratorEvent]: ...
    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None: ...
    async def publish(self, run_id: str, event: OrchestratorEvent) -> None: ...
    def active_run_ids(self) -> set[str]: ...
```

### 4.2 `amain_run` signature change (`entrypoints/cli.py`)

```python
async def amain_run(
    prompt: str,
    use_hardcoded: bool,
    max_retries: int,
    save_history: bool = True,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
) -> int:
```

When `on_event is None`, behavior is identical to today (existing 167 tests unaffected). When set, an internal `_emit(event: OrchestratorEvent)` helper awaits `on_event(event)` before/after every place that today does `print(...)`: parser start/end, DAG node start/end/fail/retry, runner choice, run end.

### 4.3 FastAPI routes (`web/app.py` + `web/routes/*.py`)

```
POST   /api/runs                  {prompt, hardcoded?, max_retries?} → 201 {run_id, ws_url}
GET    /api/runs?limit=20         [{id, prompt, status, created_at, duration_sec}]
GET    /api/runs/{id}             {run + nodes[]}
GET    /api/runs/{id}/report      text/markdown (the final report.md)
DELETE /api/runs/{id}             204 (cascades in HistoryStore)
GET    /api/workers               [{name, capabilities, profile, healthy}]

WS     /ws/runs/{id}              bidirectional, server pushes events, client may send {type:"cancel"}

GET    /                          static index.html
```

### 4.4 Worker Adapters (`workers/*.py`)

Each worker has a sibling `WorkerProfile` (see §4.5). New `OpenClawWorker` is added in `workers/openclaw.py` following the existing `claude_code.py` / `hermes.py` template. CLI auto-detection order: `$OPENCLAW_CLI` env → `~/bin/openclaw` → `which openclaw`. The actual subcommand/flag is verified by the M1 smoke test (recorded in the spec appendix).

### 4.5 Worker Profile (`workers/base.py`)

```python
@dataclass(frozen=True)
class WorkerProfile:
    strengths: dict[str, float]   # capability → 0..1 score
    cost_tier: str                # 'free' | 'cheap' | 'medium' | 'expensive' | 'api'
    latency_tier: str             # 'fast' | 'medium' | 'slow'
    best_for: list[str]           # free-text descriptions
    model: str                    # underlying LLM identifier

class Worker(Protocol):
    name: str
    capabilities: set[str]
    profile: WorkerProfile        # NEW field
    async def execute(self, task: SubTask) -> WorkerResult: ...
    async def health_check(self) -> HealthStatus: ...
```

Default profiles (v1, manually curated; v2 may auto-calibrate from execution history):

| Worker | strengths | cost | latency | model |
|---|---|---|---|---|
| ClaudeCode | code_generate:0.95, reasoning:0.95, long_context:0.95 | expensive | medium | claude-opus-4.5 |
| Hermes | code_generate:0.70, reasoning:0.65, long_context:0.85 | medium | medium | gpt-4.1 |
| OpenCode | code_generate:0.80, reasoning:0.75, long_context:0.70 | free | fast | qwen2.5-coder-7b |
| MimoCode | code_generate:0.85, reasoning:0.80, long_context:0.60 | cheap | fast | mimo-7b |
| OpenClaw | code_generate:0.75, reasoning:0.70, long_context:0.75 | cheap | medium | agnes / various |
| OpenFugu | multi_agent_orchestration:0.85 | free | medium | trinity-router-0.6b |
| Conductor | workflow_dag_generation:0.90, reasoning:0.60, multi_agent_orchestration:0.50 | free | medium | qwen2.5:7b |
| LocalPython | code_execute:0.90 | free | fast | sandbox |
| LocalVllmQwen | reasoning:0.70 | free | medium | qwen2.5-7b |

### 4.6 ScoredRouter (`routing/scored_router.py`, ~70 LOC)

```python
class ScoredRouter:
    """Additive to CapabilityRouter: scores by profile.strengths."""

    def __init__(
        self,
        workers: list[Worker],
        prefer_low_cost: bool = False,
        cost_weight: float = 0.2,
    ) -> None: ...

    def route(self, task: SubTask) -> Worker:
        """Score each worker matching capability, return argmax."""
        ...
```

Scoring formula: `score = profile.strengths.get(capability, 0.5)`
With `prefer_low_cost=True`: `score = score - cost_weight * cost_rank` where `cost_rank` is `{'free':0, 'cheap':0.25, 'medium':0.5, 'expensive':0.75, 'api':1.0}`.

`cli.py` exposes `--routing-mode {capability, scored}` default `scored`. Default `build_router()` keeps `CapabilityRouter` for backward compat; Web UI uses `ScoredRouter`.

### 4.7 DAG extensions (`entrypoints/dag.py`)

```python
@dataclass
class DAGNode:
    """Existing: linear node."""
    task: SubTask
    depends_on: list[str]

@dataclass
class ReviewNode:
    """Writer completes, then a reviewer worker runs on its output."""
    writer: DAGNode
    reviewer_worker: str                # 'ClaudeCode' / 'Hermes' / ...
    pass_condition: Literal['always', 'reviewer_approve'] = 'always'
    max_reviewer_retries: int = 1

@dataclass
class BestOfNode:
    """N workers in parallel, judge picks the best."""
    task: SubTask
    parallel_workers: list[str]          # ≥ 2
    judge_worker: str

@dataclass
class ConsensusNode:
    """N workers vote, take majority."""
    task: SubTask
    voters: list[str]                    # ≥ 3
    threshold: float = 0.5
```

`run_dag()` (in `entrypoints/cli.py`) is extended to handle these node types — emitting additional events (`node.review.started`, `node.best_of.parallel`, `node.best_of.judged`, `node.consensus.voting`, `node.consensus.completed`) and respecting their retries/fallbacks.

### 4.8 Web UI (`web/templates/index.html`, `web/static/app.js`, `web/static/style.css`)

Single-page layout:

```
┌──────────────────────────────────────────────────────────────────────┐
│  ┌─────────────────────────────────────────┐  ┌────────────────────┐│
│  │ Prompt: [____________________________]  │  │ Recent Runs        ││
│  │ [Submit]  [Hardcoded]  [Retries: 2]    │  │ ─────────────      ││
│  └─────────────────────────────────────────┘  │ abc12345 ✓ 3m ago  ││
│                                                │ def67890 ⟳ 1m ago  ││
│  ┌─ Active runs (tabs) ──────────────────────┐ │ ...                ││
│  │ [abc12345 ✓] [def67890 ⟳] [+]             │ │                    ││
│  └───────────────────────────────────────────┘ └────────────────────┘│
│  ┌─ Capability Matrix ───────────────┐  ┌─ DAG (selected run) ─────┐│
│  │ Worker     | code | reas | long  │  │  ┌─────┐  ┌─────┐         ││
│  │ ClaudeCode |  0.95| 0.95| 0.95   │  │  │write│─→│exec │         ││
│  │ Hermes     |  0.70| 0.65| 0.85   │  │  │ ✓   │  │ ⟳   │         ││
│  │ OpenCode   |  0.80| 0.75| 0.70   │  │  └─────┘  └─────┘         ││
│  │ MimoCode   |  0.85| 0.80| 0.60   │  │        ↘  ┌──────┐        ││
│  │ OpenClaw   |  0.75| 0.70| 0.75   │  │           │format│        ││
│  └────────────────────────────────────┘  │           │ ✓    │        ││
│  ┌─ Selected node detail ─────────────────┐└───────────┴──────┘────────┘│
│  │ Node: write_script                       │                            │
│  │ Worker: ClaudeCode · 12.3s · 1 tries     │                            │
│  │ Why: strength=0.95 × cost=expensive      │                            │
│  │ ────────── output ──────────             │                            │
│  │ print("hello")                           │                            │
│  │ ...                                      │                            │
│  └──────────────────────────────────────────┘                            │
└──────────────────────────────────────────────────────────────────────┘
```

DAG rendering uses inline SVG (no graph library dependency; ~50 lines). `ReviewNode` shows a check-mark arrow with reviewer label; `BestOfNode` shows N parallel lanes; `ConsensusNode` shows N votes with a tally counter.

---

## 5. Data Flow

### 5.1 Event Types (WebSocket frames)

```json
{"type": "run.started",      "run_id": "abc12345", "ts": "...", "data": {"prompt": "..."}}
{"type": "parser.started",   "run_id": "abc12345", "ts": "...", "data": {}}
{"type": "parser.completed", "run_id": "abc12345", "ts": "...", "data": {"dag": [...]}}
{"type": "parser.failed",    "run_id": "abc12345", "ts": "...", "data": {"error": "..."}}
{"type": "node.started",     "run_id": "abc12345", "ts": "...", "data": {"node_id": "write_script", "capability": "code_generate", "worker": "ClaudeCode", "score": 0.95}}
{"type": "node.retry",       "run_id": "abc12345", "ts": "...", "data": {"node_id": "...", "attempt": 2, "error": "..."}}
{"type": "node.completed",   "run_id": "abc12345", "ts": "...", "data": {"node_id": "...", "output": "...", "duration_sec": 12.3, "attempts": 1}}
{"type": "node.failed",      "run_id": "abc12345", "ts": "...", "data": {"node_id": "...", "error": "...", "attempts": 3}}
{"type": "node.review.started",   "run_id": "...", "ts": "...", "data": {"node_id": "...", "reviewer": "Hermes"}}
{"type": "node.review.completed", "run_id": "...", "ts": "...", "data": {"node_id": "...", "decision": "approve|reject"}}
{"type": "node.best_of.parallel", "run_id": "...", "ts": "...", "data": {"node_id": "...", "workers": ["ClaudeCode", "MimoCode"], "completed": 1, "total": 2}}
{"type": "node.best_of.judged",   "run_id": "...", "ts": "...", "data": {"node_id": "...", "winner": "ClaudeCode", "scores": {...}}}
{"type": "node.consensus.voting", "run_id": "...", "ts": "...", "data": {"node_id": "...", "votes": {...}, "tally": {...}}}
{"type": "node.consensus.completed", "run_id": "...", "ts": "...", "data": {"node_id": "...", "majority_output": "..."}}
{"type": "run.completed",    "run_id": "abc12345", "ts": "...", "data": {"status": "completed", "duration_sec": 87.2}}
{"type": "run.failed",       "run_id": "abc12345", "ts": "...", "data": {"status": "failed", "error": "..."}}
{"type": "run.snapshot",     "run_id": "abc12345", "ts": "...", "data": {"run": {...}, "nodes": [...]}}  // sent when a WebSocket connects to a finished run
```

### 5.2 Run Lifecycle

```
POST /api/runs
  → handler creates new RunRecord (status="in_progress")
  → handler registers run_id in EventBus
  → handler asyncio.create_task(amain_run(prompt, on_event=bus.publish))
  → 201 {run_id, ws_url}

GET  /ws/runs/{run_id}
  → handler subscribes to EventBus
  → for event in queue: yield JSON frame
  → on disconnect: unsubscribe

In parallel:
  → amain_run executes, emitting events via on_event
  → bus.publish fans out to all active subscribers
  → HistoryStore stays as single source of truth (writes happen regardless of UI)
```

UI reconnection to a finished run is supported: the WebSocket handler reads the run's `RunRecord` + `NodeRecord`s from `HistoryStore` on connect, emits a single `run.snapshot` event with the full state, then emits `run.completed`/`run.failed` if the run is in a terminal state, and closes the socket.

---

## 6. Error Handling

| Scenario | Handling |
|---|---|
| WebSocket client disconnect | `EventBus.unsubscribe`; the run continues unaffected. |
| WebSocket connects to a finished run | Send final cached state + `run.completed`/`run.failed` event, then close. |
| Run fails (parser or node) | emit `parser.failed` / `node.failed` → `run.failed`; UI red-highlights. |
| FastAPI process crash | In-flight runs lose their event stream but `HistoryStore` retains records; UI shows DB state on next start. |
| Worker CLI not on PATH (e.g. `openclaw` missing) | `health_check` returns 503-equivalent; UI shows gray worker; click-to-skip. |
| OpenClaw CLI signature mismatch | `OpenClawWorker.execute()` returns clear error in `WorkerResult.error`; UI shows it on the node; M1 task is to verify the real signature. |
| Reviewer rejects (v2) | Retry writer node up to `max_reviewer_retries`; after that, surface `run.failed` with reason. |
| BestOf: all N workers fail | Fall back to `ConsensusNode` with the same voters (if ≥3) OR fail. Default: fail with all error messages. |
| Consensus: tie / no majority | Fail with `error="no majority; votes: {...}"`. |
| Large output (multi-MB) | Send full frame; v2 may add chunking (not in v1). |
| CSRF / cross-origin | Bound to 127.0.0.1; no CORS; not exposed to LAN. |

---

## 7. Testing

| Test file | Coverage target |
|---|---|
| `tests/test_web/test_events.py` | EventBus subscribe/unsubscribe/publish, per-run isolation, queue size limit |
| `tests/test_web/test_event_emission.py` | `amain_run` with `on_event=recorder` emits complete event sequence (use hardcoded DAG) |
| `tests/test_web/test_routes.py` | FastAPI TestClient: POST/GET/DELETE endpoints, 4xx/5xx mapping |
| `tests/test_web/test_websocket.py` | WS endpoint: connects → receives run.started → node.* → run.completed in order |
| `tests/test_web/test_backward_compat.py` | Assert `amain_run` without `on_event` produces identical output (caplog, stdout capture) |
| `tests/test_scored_router.py` | Scoring, ties, cost-weighted scoring, ties across capability |
| `tests/test_dag_extensions.py` | `ReviewNode`, `BestOfNode`, `ConsensusNode` execution paths + failure modes |
| `tests/test_openclaw.py` | OpenClawWorker execute/health_check happy & error paths |
| All existing tests | Must continue passing (167 currently) |

Coverage target: ≥ 80% for new code (per `~/.claude/rules/ecc/common/testing.md`).

Tests are isolated: WebSocket tests use `httpx.AsyncClient` + FastAPI TestClient; no real network. `OpenClawWorker` tests use a fake `openclaw` binary in `tmp_path`.

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| OpenClaw CLI signature unknown | M1 smoke test as the first step captures the real signature; spec appendix updated |
| Worker profile is hand-tuned and may be inaccurate | v2: collect execution history + let user override; expose `--profile-override` CLI flag |
| `BestOfNode` cost multiplies by N | Default N=2, configurable; cost displayed in UI estimate |
| `ReviewNode` retry policy unclear | Default: 1 retry; configurable; UI shows retry count |
| `EventBus` memory leak if a run never ends | Queue has a 1000-event cap; if exceeded, drop oldest + log warning |
| FastAPI startup accidentally binds 0.0.0.0 | Default `127.0.0.1:8000`; explicit `--host` flag with safety check |
| Concurrent runs overloading hosts | Per-worker lock in `ScoredRouter`; no Rust-level limits (best-effort) |
| Backward compat: changing `amain_run` signature breaks 167 tests | `on_event` is keyword-only with default `None`; tests calling positional args unaffected |
| Web UI accumulates tech debt | Plain HTML/CSS/JS — no React, no build step, no `node_modules`. Total frontend ≤ 500 LOC. |

---

## 9. Milestones

| Milestone | Deliverable | Size |
|---|---|---|
| **M1** | (A) OpenClawWorker + smoke test + (A+) `amain_run` `on_event` callback refactor + Web UI v1 (FastAPI + index.html + WebSocket event stream) — 5 workers healthy, DAG runtime visible, but routing still falls back to first-match | 1 day |
| **M2** | (B) WorkerProfile + Capability Matrix UI panel; `Worker` Protocol extended | 1 day |
| **M3** | (C) ScoredRouter + `--routing-mode` CLI flag + per-node "why this worker" UI badge | 1 day |
| **M4** | (D) ReviewNode + BestOfNode + ConsensusNode execution paths + UI collaboration visualization | 2-3 days |

Total: ~5-6 working days. Each milestone is independently shippable.

---

## 10. Open Questions (to resolve during M1)

- Actual OpenClaw CLI invocation pattern (resolved by M1 smoke test).
  - OpenClaw CLI signature: `openclaw infer model run --model <provider/model> --prompt <text> [--thinking <level>] [--json] [--local|--gateway]`
  - Example invocation (single-shot, local provider keys): `openclaw infer model run --model anthropic/claude-opus-4 --prompt "Summarize the README"`
  - Example invocation (JSON output for parsing): `openclaw infer model run --model anthropic/claude-opus-4 --prompt "Summarize" --json --local`
  - Binary path on this host: `/home/morgan/.npm-global/bin/openclaw` (OpenClaw 2026.7.1-2, commit 0790d9f).
  - Other candidate subcommands examined and rejected for the single-prompt worker use case:
    - `openclaw agent --message <text> --local` — runs an agent **turn** via the Gateway (heavier; needs session routing, supports delivery channels like telegram/slack; not a clean one-shot).
    - `openclaw chat` / `openclaw tui` / `openclaw terminal` — interactive TUIs, not scriptable.
  - Notes for the OpenClawWorker adapter (M1 task 1.2):
    - `--local` requires model-provider API keys in shell env (no Gateway relay).
    - `--gateway` requires a running Gateway (`openclaw gateway run`).
    - `--thinking` levels: `off|minimal|low|medium|high|xhigh|adaptive|max` where supported.
    - `--json` is the preferred output flag for parsing the response.
- DAG parser for `ReviewNode`/`BestOfNode`/`ConsensusNode` — M4 only adds the runtime support; the LLM-based `TaskParser` is **not** extended in M4. Triggers must come from programmatic DAG construction (e.g. via REPL `run <custom-dag-py>` or a future `run --dag-file foo.json` flag). Extending the parser to emit these node types is a future project (M5+).
- Web UI styling direction — pick from: (a) plain CSS, (b) shadcn-like, (c) editorial. (M1 default: plain, minimal.)

---

## Appendix A — File Layout

```
orchestrator/
├── web/                           # NEW
│   ├── __init__.py
│   ├── app.py                     # FastAPI instance, mount routes
│   ├── events.py                  # EventBus + OrchestratorEvent
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── runs.py                # REST: /api/runs/*
│   │   ├── workers.py             # REST: /api/workers
│   │   └── ws.py                  # WebSocket: /ws/runs/{id}
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── app.js
│       └── style.css
├── workers/
│   ├── base.py                    # EXTENDED in M2 (WorkerProfile added)
│   ├── openclaw.py                # NEW (M1)
│   ├── claude_code.py             # EXTENDED in M2 (added profile attribute)
│   ├── hermes.py                  # EXTENDED in M2 (added profile attribute)
│   ├── opencode.py                # EXTENDED in M2 (added profile attribute)
│   ├── mimo_code.py               # EXTENDED in M2 (added profile attribute)
│   ├── openfugu.py                # EXTENDED in M2 (added profile attribute)
│   ├── conductor.py               # EXTENDED in M2 (added profile attribute)
│   ├── local_python.py            # EXTENDED in M2 (added profile attribute)
│   └── local_vllm_qwen.py         # EXTENDED in M2 (added profile attribute)
├── routing/
│   ├── capability_router.py       # unchanged (legacy)
│   └── scored_router.py           # NEW (M3)
├── entrypoints/
│   ├── cli.py                     # EXTENDED (on_event param, --routing-mode)
│   ├── dag.py                     # EXTENDED (ReviewNode, BestOfNode, ConsensusNode)
│   ├── web.py                     # NEW (entrypoint: `python -m entrypoints.web`)
│   └── shell.py                   # unchanged
├── tests/
│   ├── test_web/                  # NEW
│   ├── test_scored_router.py      # NEW (M3)
│   ├── test_dag_extensions.py     # NEW (M4)
│   ├── test_openclaw.py           # NEW (M1)
│   └── ... existing tests         # unchanged, must all pass
└── docs/superpowers/specs/
    └── 2026-07-25-orchestrator-cc-web-ui-design.md  # THIS FILE
```

---

## Appendix B — Spec Self-Review Checklist

- [x] No placeholders, TBDs, or vague requirements
- [x] No internal contradictions (architecture matches features)
- [x] Scope is focused — single implementation plan can cover it
- [x] No ambiguous requirements (each event type has explicit JSON shape)
- [x] Backward compatibility is explicit (on_event=None path)
- [x] All 5 CLI workers are covered; OpenClaw is explicitly added
- [x] Each milestone is independently shippable
- [x] Error handling enumerated for every failure mode mentioned
- [x] Risks are concrete with mitigations
