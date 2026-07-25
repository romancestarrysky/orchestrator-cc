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
    def now(
        cls, type: str, run_id: str, data: dict | None = None
    ) -> "OrchestratorEvent":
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