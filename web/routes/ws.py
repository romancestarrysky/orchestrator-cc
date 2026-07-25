"""WebSocket route for live orchestrator events."""
from __future__ import annotations
import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from history.store import HistoryStore
from web.app import get_event_bus

router = APIRouter()


@router.websocket("/ws/runs/{run_id}")
async def ws_run(websocket: WebSocket, run_id: str):
    await websocket.accept()
    bus = get_event_bus()
    history = HistoryStore()

    # If run already finished, send snapshot then close
    run = history.get_run(run_id)
    if run and run.status in ("completed", "failed"):
        nodes = history.get_nodes(run_id)
        snapshot = {
            "type": "run.snapshot",
            "run_id": run_id,
            "timestamp": run.created_at,
            "data": {
                "run": {
                    "id": run.id, "prompt": run.prompt, "status": run.status,
                    "created_at": run.created_at, "duration_sec": run.total_duration_sec,
                },
                "nodes": [
                    {
                        "node_id": n.node_id, "capability": n.capability,
                        "status": n.status, "attempts": n.attempts,
                        "worker_used": n.worker_used, "duration_sec": n.duration_sec,
                        "error": n.error, "output": n.output,
                    } for n in nodes
                ],
            },
        }
        await websocket.send_text(json.dumps(snapshot))
        await websocket.close()
        return

    # Live run: subscribe and stream
    q = bus.subscribe(run_id)
    try:
        while True:
            event = await q.get()
            await websocket.send_text(json.dumps({
                "type": event.type,
                "run_id": event.run_id,
                "timestamp": event.timestamp,
                "data": event.data,
            }))
            if event.type in ("run.completed", "run.failed"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(run_id, q)