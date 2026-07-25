"""EventBus: per-run fan-out for orchestrator events.

Thread-safe: events may be published from any thread (a runner thread, the
FastAPI request thread, etc.) and consumed from any other thread's event
loop.

Implementation: each subscriber gets an asyncio.Event + queue.Queue. We
use a thread-safe collection for the cross-loop handoff. To keep the
``get()`` API fully cooperative with asyncio (so ``wait_for`` and
cancellation actually work), we dispatch to the loop that owns the
subscriber queue.
"""
from __future__ import annotations

import asyncio
import queue as _queue
import threading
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


class _QueueClosed(Exception):
    """Raised when a subscriber queue has been closed."""


class _SubscriberQueue:
    """A thread-safe queue usable from any thread/loop.

    Storage: ``queue.Queue`` (thread-safe). Async ``get()`` polls via
    ``loop.call_soon_threadsafe`` to wake up promptly. ``wait_for``
    cancellation works because ``get()`` is a single ``await`` on a
    long-running task we control.
    """

    def __init__(self, maxsize: int = 1000) -> None:
        self._q: _queue.Queue = _queue.Queue(maxsize=maxsize)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._closed = False
        self._lock = threading.Lock()

    def _ensure_loop(self) -> None:
        if self._loop is None:
            try:
                self._loop = asyncio.get_event_loop()
                self._wake = asyncio.Event()
            except RuntimeError:
                pass

    def put_nowait(self, item: Any) -> None:
        if self._closed:
            return
        try:
            self._q.put_nowait(item)
        except _queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(item)
            except (_queue.Empty, _queue.Full):
                pass
        # Wake the consumer loop (if it has registered one).
        with self._lock:
            loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass  # loop closed

    def close(self) -> None:
        self._closed = True
        with self._lock:
            loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    async def get(self) -> Any:
        loop = asyncio.get_event_loop()
        with self._lock:
            if self._loop is None:
                self._loop = loop
                self._wake = asyncio.Event()

        wake = self._wake
        assert wake is not None
        while True:
            try:
                return self._q.get_nowait()
            except _queue.Empty:
                if self._closed:
                    raise _QueueClosed()
                await wake.wait()
                wake.clear()


class EventBus:
    """Per-run_id fan-out: each run_id has its own set of subscriber queues."""

    def __init__(self) -> None:
        self._subs: dict[str, set[_SubscriberQueue]] = {}
        self._lock = threading.Lock()

    def subscribe(self, run_id: str) -> _SubscriberQueue:
        """Create a new thread-safe queue and register it for run_id."""
        q = _SubscriberQueue(maxsize=1000)
        with self._lock:
            self._subs.setdefault(run_id, set()).add(q)
        return q

    def unsubscribe(self, run_id: str, q: _SubscriberQueue) -> None:
        """Remove a subscriber queue. Idempotent."""
        with self._lock:
            if run_id in self._subs:
                self._subs[run_id].discard(q)
                if not self._subs[run_id]:
                    del self._subs[run_id]
        q.close()

    async def publish(self, run_id: str, event: OrchestratorEvent) -> None:
        """Thread-safe fan-out. Drop oldest in any full queue."""
        with self._lock:
            subs = list(self._subs.get(run_id, ()))
        for q in subs:
            q.put_nowait(event)

    def active_run_ids(self) -> set[str]:
        with self._lock:
            return set(self._subs.keys())