# Phase 1 Retro — 2026-07-19

**Outcome:** [PARTIAL — see notes]

## What worked
- TDD workflow caught a critical bug in Task 8 (copy.replace → dataclasses.replace) before runtime
- Workers (ClaudeCodeWorker, LocalVllmQwenWorker) cleanly separated by Protocol contract
- CapabilityRouter first-match strategy is simple and predictable
- Plan/spec structure allowed deferring coze-studio to Phase 2 without breaking other tasks

## What didn't
- Coze-studio integration (Task 7) revealed fundamental architecture mismatch: no Worker type exists, its analog is tool.Invocation. Deferring was the right call.
- 5-hour token plan limit hit during Task 6 — paused execution, resumed after refresh

## Metrics
- E2E run time: NOT RUN (requires Claude CLI + local vLLM to be available simultaneously)
- Tokens consumed: ~30 subagent invocations across 9 tasks
- LoC added: ~500 Python
- Files created: ~12

## Lessons for Phase 2
- Coze-studio integration: implement the tool.Invocation adapter per research doc §7; allocate tool IDs 100000+
- Add HTTP server bridge (FastAPI) on Python side to receive Go→Python calls
- Add YAML plugin manifests with OpenAPI3 schemas
- Build a test that verifies RegisterCustomTool path works (currently zero callers)

## Phase 2 readiness
- [ ] coze-studio tool.Invocation adapter
- [ ] Python FastAPI bridge
- [ ] YAML plugin manifests
- [ ] OpenAPI3 schemas per worker
- [ ] All 5 Worker Adapters (Hermes, OpenClaw, OpenCode, Mimo Code)