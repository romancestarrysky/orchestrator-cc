"""WebSocket route for live chat events.

Each connection subscribes to a channel's event stream via the
:class:`web.events.EventBus`. The manager also publishes through the bus,
so every subscriber sees the same fan-out.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from web.app import get_event_bus
from web.chat import get_manager


router = APIRouter()


# Track the FastAPI loop so thread-safe publishers can schedule on it.
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _capture_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Capture the FastAPI event loop for cross-thread scheduling.

    Called from the WS handler once per accepted connection. The first
    successful capture wins; later ones are ignored (best-effort).
    """
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = loop


def publish_threadsafe(
    run_id: str,
    event: dict[str, Any],
    timeout: float = 0.5,
) -> None:
    """Thread-safe wrapper around :meth:`EventBus.publish`.

    Schedules ``bus.publish()`` onto a running event loop if there is one
    (so this works whether called from a FastAPI handler, a background
    discussion thread with its own loop, or fully sync code). Never
    raises (publish failures shouldn't crash callers).
    """
    bus = get_event_bus()
    coro = bus.publish(run_id, event)
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if running_loop is not None:
        # We're on a loop. Awaiting directly is fine in this case — there
        # is NO cross-thread hop here, so just await.
        try:
            # The loop IS the running loop; nothing fancy needed.
            # We rely on the caller being sync-but-loopy to drive it,
            # but in TestClient / FastAPI request paths the manager.post()
            # is called from sync code that IS already inside the loop.
            # Using `asyncio.run_coroutine_threadsafe` would deadlock —
            # we are on the loop, not in another thread. So schedule a
            # task and let the loop drain it.
            running_loop.create_task(coro)
            return
        except Exception:
            pass
    else:
        # Not on a loop. Try the captured FastAPI loop first (if WS opened),
        # otherwise spin a fresh loop.
        loop = _loop
        if loop is not None and not loop.is_closed():
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
                future.result(timeout=timeout)
                return
            except Exception:
                pass
        try:
            asyncio.run(coro)
        except Exception:
            pass


@router.websocket("/ws/channels/{name}")
async def ws_channel(websocket: WebSocket, name: str):
    await websocket.accept()
    _capture_loop(asyncio.get_running_loop())

    bus = get_event_bus()
    manager = get_manager()

    if name not in manager.all_channels():
        await websocket.send_text(json.dumps({
            "type": "error",
            "channel": name,
            "data": {"detail": f"channel {name} not found"},
        }))
        await websocket.close()
        return

    q = bus.subscribe(name)
    try:
        while True:
            event = await q.get()
            # Allow events to be either OrchestratorEvent (legacy) or plain dicts
            # from the chat backend.
            if isinstance(event, dict):
                payload = event
            else:
                # OrchestratorEvent dataclass — adapt dict-style access.
                payload = {
                    "type": event.type,
                    "channel": getattr(event, "run_id", name),
                    "timestamp": event.timestamp,
                    "data": event.data,
                }
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(name, q)
