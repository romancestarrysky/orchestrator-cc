# Phase 1 Retro — 2026-07-19

**Outcome:** ✅ **COMPLETE** — orchestrator genuinely executes end-to-end tasks.

## What worked
- TDD workflow caught a critical bug in Task 8 (copy.replace → dataclasses.replace) before runtime
- Workers (ClaudeCodeWorker, LocalVllmQwenWorker, LocalPythonWorker) cleanly separated by Protocol contract
- CapabilityRouter first-match strategy is simple and predictable
- Plan/spec structure allowed deferring coze-studio to Phase 2 without breaking other tasks
- **E2E genuinely working as of 2026-07-19 00:39**:
  - 3/3 nodes completed: write_script (claude_code, 20.7s) → execute_script (local_python, 0.0s) → format_report (claude_code, 8.5s)
  - **Real Python execution**: LocalPythonWorker actually ran the script, captured stdout `mean_age: 32.0\nmean_score: 87.9`
  - **Real computed data** flowed into the final Markdown report with heading, table, summary paragraph
  - Output: `outputs/2026-07-19T00-39-10/report.md`

## What didn't
- Coze-studio integration (Task 7) revealed fundamental architecture mismatch: no Worker type exists, its analog is tool.Invocation. Deferring was the right call.
- 5-hour token plan limit hit during Task 6 — paused execution, resumed after refresh
- First E2E attempt (2026-07-19 00:31) revealed Claude refuses to execute scripts (security rule). Fixed by adding LocalPythonWorker for `code_execute` capability.
- vLLM not running on localhost:8000 during E2E — LocalVllmQwenWorker unreachable. Worked around by routing format_report to claude_code (which has `reasoning`).

## Metrics
- E2E run time: 29.2s for 3 nodes (claude_code + local_python + claude_code)
- Tokens consumed: ~35 subagent invocations across 9 tasks + 2 E2E runs
- LoC added: ~700 Python (added LocalPythonWorker + capability taxonomy redesign)
- Files created: ~15 (incl. outputs/, E2E artifacts)
- Tests: 40 passing (was 26, +14 for LocalPythonWorker)

## Capability taxonomy (final)
- `code_generate` — Claude (writes code), vLLM (fallback)
- `code_execute` — LocalPythonWorker (actually runs Python)
- `reasoning` — Claude (first match), vLLM (fallback)
- `long_context` — Claude only
- `general` — vLLM only

## Lessons for Phase 2
- Coze-studio integration: implement the tool.Invocation adapter per research doc §7; allocate tool IDs 100000+
- Add HTTP server bridge (FastAPI) on Python side to receive Go→Python calls
- Add YAML plugin manifests with OpenAPI3 schemas
- Build a test that verifies RegisterCustomTool path works (currently zero callers)
- Configurable vLLM URL via env var (currently hardcoded localhost:8000)
- Real sandbox for LocalPythonWorker (currently relies on Python + user awareness)
- Add more Workers: Hermes, OpenClaw, OpenCode, Mimo Code (each ~100-200 LoC following existing patterns)
- Task Parser upgrade: use LLM to decompose natural language into DAG instead of hardcoded CSV_REPORT_DAG

## Phase 2 readiness
- [ ] Coze-studio `tool.Invocation` adapter (research done, awaiting implementation)
- [ ] Python FastAPI bridge
- [ ] YAML plugin manifests with OpenAPI3 schemas
- [ ] All 5 Worker Adapters (Hermes, OpenClaw, OpenCode, Mimo Code)
- [ ] Configurable vLLM URL via env var
- [ ] Real sandbox for LocalPythonWorker (RestrictedPython or container)
- [ ] LLM-based Task Parser

## Artifacts
- E2E run #1: `outputs/2026-07-19T00-31-17-e2e/` (Claude refused to run script)
- E2E run #2: `outputs/2026-07-19T00-39-10/` (success — real Python execution + Markdown report)