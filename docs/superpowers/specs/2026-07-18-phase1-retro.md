# Phase 1 Retro — 2026-07-19

**Outcome:** PARTIAL — orchestrator mechanics fully proven, Worker abstraction needs expansion for real execution.

## What worked
- TDD workflow caught a critical bug in Task 8 (copy.replace → dataclasses.replace) before runtime
- Workers (ClaudeCodeWorker, LocalVllmQwenWorker) cleanly separated by Protocol contract
- CapabilityRouter first-match strategy is simple and predictable
- Plan/spec structure allowed deferring coze-studio to Phase 2 without breaking other tasks
- **E2E orchestrator mechanics VERIFIED 2026-07-19**:
  - 3/3 nodes completed via Claude in 30.6s (write_script 6.2s → execute_script 9.6s → format_report 14.8s)
  - DAG parsing, routing, sequential execution, prompt interpolation all work
  - Output: `outputs/2026-07-19T00-31-17-e2e/report.md`

## What didn't
- Coze-studio integration (Task 7) revealed fundamental architecture mismatch: no Worker type exists, its analog is tool.Invocation. Deferring was the right call.
- 5-hour token plan limit hit during Task 6 — paused execution, resumed after refresh
- **CRITICAL FINDING from E2E (2026-07-19)**: ClaudeCodeWorker can't actually *execute* code. Claude CLI in `-p` mode refuses to run arbitrary `/tmp/*.py` ("security rules tell me to avoid"). It writes code well but won't run it. This breaks the "write → execute → format" DAG pattern.
- vLLM not running on localhost:8000 during E2E — LocalVllmQwenWorker unreachable (Phase 2 fix: env var for vLLM URL)

## Metrics
- E2E run time: 30.6s for 3 nodes (Claude-only mode); partial with vLLM unreachable
- Tokens consumed: ~35 subagent invocations across 9 tasks + E2E
- LoC added: ~500 Python
- Files created: ~14 (incl. outputs/)

## Lessons for Phase 2
- **Need an execution-capable Worker.** E.g., `LocalPythonWorker` that takes script content + executes via subprocess (with safety check). Or `ShellWorker` for arbitrary shell commands. The current "all execution goes through Claude" assumption is wrong.
- **Claude is good at generation, bad at execution.** Architecture should treat them as different capability buckets: `code_generation` (Claude), `code_execution` (local Python), `general_reasoning` (vLLM Qwen).
- **Worker capabilities need real semantics.** `general` was a placeholder that didn't mean anything. Phase 2 should define a concrete capability taxonomy: `code_generate`, `code_execute`, `reasoning`, `format`, `web_search`, etc.
- Coze-studio integration: implement the tool.Invocation adapter per research doc §7; allocate tool IDs 100000+
- Add HTTP server bridge (FastAPI) on Python side to receive Go→Python calls
- Add YAML plugin manifests with OpenAPI3 schemas
- Build a test that verifies RegisterCustomTool path works (currently zero callers)

## Phase 2 readiness
- [ ] **`LocalPythonWorker`** — actually executes Python scripts (top priority for real E2E)
- [ ] Capability taxonomy redesign (`code_generate` vs `code_execute` vs `format` etc.)
- [ ] Coze-studio `tool.Invocation` adapter
- [ ] Python FastAPI bridge
- [ ] YAML plugin manifests with OpenAPI3 schemas
- [ ] All 5 Worker Adapters (Hermes, OpenClaw, OpenCode, Mimo Code) — defer if LocalPythonWorker ships first
- [ ] Configurable vLLM URL via env var

## Artifacts
- E2E run output: `outputs/2026-07-19T00-31-17-e2e/`
- Final report.md: 1030 chars, but Claude refused to run script (correct security behavior; needs new Worker)