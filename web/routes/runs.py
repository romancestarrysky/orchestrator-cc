"""REST routes for run lifecycle."""
from __future__ import annotations
import asyncio
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from entrypoints.cli import amain_run
from history.store import HistoryStore
from web.app import get_event_bus

router = APIRouter(prefix="/api/runs", tags=["runs"])


class CreateRunRequest(BaseModel):
    prompt: str
    hardcoded: bool = False
    max_retries: int = 2


class CreateRunResponse(BaseModel):
    run_id: str
    ws_url: str


@router.post("", response_model=CreateRunResponse, status_code=201)
async def create_run(req: CreateRunRequest):
    if not req.hardcoded and not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt required when hardcoded=False")

    history = HistoryStore()
    run_id = history.new_run_id()
    bus = get_event_bus()

    async def _runner():
        await amain_run(
            prompt=req.prompt,
            use_hardcoded=req.hardcoded,
            max_retries=req.max_retries,
            save_history=True,
            on_event=lambda e: bus.publish(run_id, e),
        )

    asyncio.create_task(_runner())

    return CreateRunResponse(
        run_id=run_id,
        ws_url=f"/ws/runs/{run_id}",
    )


@router.get("", response_model=list)
async def list_runs(limit: int = 20):
    history = HistoryStore()
    runs = history.list_runs(limit=limit)
    return [
        {
            "id": r.id,
            "prompt": r.prompt,
            "status": r.status,
            "created_at": r.created_at,
            "duration_sec": r.total_duration_sec,
        }
        for r in runs
    ]


@router.get("/{run_id}")
async def get_run(run_id: str):
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    nodes = history.get_nodes(run_id)
    return {
        "run": {
            "id": run.id,
            "prompt": run.prompt,
            "status": run.status,
            "created_at": run.created_at,
            "duration_sec": run.total_duration_sec,
            "dag_json": run.dag_json,
        },
        "nodes": [
            {
                "node_id": n.node_id,
                "capability": n.capability,
                "status": n.status,
                "attempts": n.attempts,
                "worker_used": n.worker_used,
                "duration_sec": n.duration_sec,
                "error": n.error,
                "output": n.output,
            }
            for n in nodes
        ],
    }


@router.delete("/{run_id}", status_code=204)
async def delete_run(run_id: str):
    history = HistoryStore()
    if not history.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")


@router.get("/{run_id}/report")
async def get_run_report(run_id: str):
    """Serve the report.md for this run (matched by prompt)."""
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    outputs_dir = Path("outputs")
    if not outputs_dir.exists():
        raise HTTPException(status_code=404, detail="no outputs directory")
    candidates = sorted(outputs_dir.glob("*/report.md"), reverse=True)
    for report in candidates:
        prompt_file = report.parent / "prompt.txt"
        if prompt_file.exists() and prompt_file.read_text().strip() == run.prompt.strip():
            return report.read_text()
    raise HTTPException(status_code=404, detail="report.md not found for this run")