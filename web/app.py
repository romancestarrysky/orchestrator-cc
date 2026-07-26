"""FastAPI application for orchestrator-cc Web UI.

Slack-style chat: a /api/channels REST surface + /ws/channels/{name}
WebSocket replaces the previous DAG-based /api/runs + /ws/runs/{id}.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from web.events import EventBus


# Global event bus (one per process). Created at startup.
_event_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_event_bus()
    yield


def create_app() -> FastAPI:
    """Build the FastAPI app and wire the chat backend.

    Registers the channels router, workers router, and chat WebSocket.
    Wires the ChannelManager's publisher to the process-wide EventBus so
    message.posted / agent.thinking / discussion.ended events reach all
    connected WebSocket clients.
    """
    app = FastAPI(
        title="orchestrator-cc Web UI",
        version="0.2.0",
        lifespan=lifespan,
    )

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Routes — note: no /api/runs router in chat mode (DAG removed).
    from web.routes import channels, workers, ws
    app.include_router(channels.router)
    app.include_router(workers.router)
    app.include_router(ws.router)

    @app.get("/")
    async def index():
        from fastapi.responses import FileResponse
        template = Path(__file__).parent / "templates" / "index.html"
        if not template.exists():
            # Frontend rewrite is a separate task; degrade gracefully.
            from fastapi.responses import JSONResponse
            return JSONResponse({
                "name": "orchestrator-cc",
                "version": "0.2.0",
                "ui": "pending — backend only",
            })
        return FileResponse(template)

    # Wire the chat manager's publisher to the EventBus via the threadsafe
    # wrapper exposed by ws.py. This runs once per create_app() call so
    # each TestClient gets fresh wiring.
    from web.chat import get_manager
    from web.routes.ws import publish_threadsafe

    manager = get_manager()
    manager.set_publisher(publish_threadsafe)

    return app


app = create_app()
