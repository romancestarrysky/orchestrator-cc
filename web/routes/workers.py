"""REST routes for worker introspection."""
from __future__ import annotations
import asyncio
from fastapi import APIRouter

from entrypoints.cli import build_router

router = APIRouter(prefix="/api/workers", tags=["workers"])


@router.get("")
async def list_workers():
    capability_router = build_router()

    health_list = await asyncio.gather(
        *[w.health_check() for w in capability_router.workers],
        return_exceptions=True,
    )

    return [
        {
            "name": w.name,
            "capabilities": sorted(w.capabilities),
            "profile": {
                "strengths": w.profile.strengths,
                "cost_tier": w.profile.cost_tier,
                "latency_tier": w.profile.latency_tier,
                "best_for": w.profile.best_for,
                "model": w.profile.model,
            },
            "healthy": (
                health_list[i].healthy
                if not isinstance(health_list[i], Exception) else False
            ),
            "detail": (
                health_list[i].detail
                if not isinstance(health_list[i], Exception) else str(health_list[i])
            ),
        }
        for i, w in enumerate(capability_router.workers)
    ]