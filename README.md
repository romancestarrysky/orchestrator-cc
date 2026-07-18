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