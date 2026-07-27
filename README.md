# orchestrator-cc

Multi-agent chat orchestrator with OpenFugu routing + Slack-style UI.

## What it does

Receives natural-language tasks, intelligently routes them to the best-fit
AI agent (ClaudeCode / OpenClaw / Hermes / MimoCode / OpenCode / LocalPython /
LocalVllmQwen / OpenFugu / Conductor), lets agents collaborate via @mention
chaining, and exposes everything as a Slack-style chat UI.

## Architecture

- **Frontend**: vanilla JS, Slack-style chat (sidebar + chat window + composer)
- **Backend**: FastAPI + WebSocket, in-process ChannelManager
- **Routing**: OpenFugu TRINITY (LLM-based) with profile-scoring fallback
- **Workers**: 9 worker adapters, each a subprocess invocation of an external CLI agent

## Quick start

```bash
pip install -e ".[dev]"
python -m uvicorn web.app:app --host 127.0.0.1 --port 8765
# Open http://127.0.0.1:8765/
```

Optional (for LLM-based routing):
```bash
bash ~/projects/openfugu/scripts/launch-serve.sh 127.0.0.1 slot
```

## Tests

```bash
python -m pytest tests/ -q
```

207 tests passing.

## Layout

- `web/` — FastAPI app, EventBus, chat backend, Slack UI
- `workers/` — 9 worker adapters (one per CLI agent)
- `routing/` — CapabilityRouter + future ScoredRouter
- `parsing/` — TaskParser (LLM-based DAG construction)
- `history/` — SQLite-backed run history
- `entrypoints/` — CLI / shell / web entrypoints
- `tests/` — pytest suite (207 tests)
- `docs/superpowers/` — design specs + implementation plans

## Status

Phases 1-7 complete (CLI + history + multi-agent workers). M1-M2 of Web UI
complete (Slack-style chat + profile-aware routing). M3-M4 (ScoredRouter +
collaboration patterns) not yet implemented.

## License

Private/experimental.