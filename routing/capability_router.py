"""CapabilityRouter: maps a SubTask's required capability to a concrete Worker.

Phase 1 strategy: first-match wins (workers registered in priority order).
Phase 5 (optional) may upgrade this to an LLM-driven router.
"""
from typing import Iterable

from workers.base import SubTask, Worker


class NoCapabilityError(Exception):
    """Raised when no registered Worker has the required capability."""


class CapabilityRouter:
    """Routes a SubTask to the first Worker whose capabilities match."""

    def __init__(self, workers: Iterable[Worker]):
        self.workers: list[Worker] = list(workers)

    def route(self, task: SubTask) -> Worker:
        for w in self.workers:
            if task.capability_required in w.capabilities:
                return w
        available = ", ".join(f"{w.name}{sorted(w.capabilities)}" for w in self.workers)
        raise NoCapabilityError(
            f"No worker has capability '{task.capability_required}'. "
            f"Available workers: [{available}]"
        )