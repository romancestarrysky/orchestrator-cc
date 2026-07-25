"""FastAPI application for orchestrator-cc Web UI."""
from __future__ import annotations
import asyncio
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
    # Initialize event bus on startup
    get_event_bus()
    yield
    # No teardown needed for now


def create_app() -> FastAPI:
    app = FastAPI(
        title="orchestrator-cc Web UI",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Static files
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Routes
    from web.routes import runs, workers, ws
    app.include_router(runs.router)
    app.include_router(workers.router)
    app.include_router(ws.router)

    @app.get("/")
    async def index():
        from fastapi.responses import FileResponse
        return FileResponse(Path(__file__).parent / "templates" / "index.html")

    return app


app = create_app()