"""Tests for on_event emission from amain_run."""
import asyncio

import pytest

from entrypoints.cli import amain_run


@pytest.mark.asyncio
async def test_hardcoded_run_emits_events():
    events: list[dict] = []
    pending: list[asyncio.Task] = []

    def on_event_sync(event):
        # Synchronous handler so append happens before the next emit.
        events.append({"type": event.type, "run_id": event.run_id, "data": event.data})

    async def on_event(event):
        on_event_sync(event)

    # Use hardcoded DAG so we don't depend on the LLM parser
    exit_code = await amain_run(
        prompt="test",
        use_hardcoded=True,
        max_retries=0,
        save_history=False,
        on_event=on_event,
    )
    # Let pending emit tasks drain so we see all events.
    await asyncio.sleep(0)
    # Collect any remaining task references for robustness.
    for task in asyncio.all_tasks():
        if task is not asyncio.current_task() and not task.done():
            try:
                await asyncio.wait_for(task, timeout=0.1)
            except (asyncio.TimeoutError, asyncio.CancelledError, asyncio.InvalidStateError):
                pass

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