"""CapabilityRouter: maps a SubTask's required capability to concrete Workers.

Phase 1 strategy: first-match wins (route() returns first match).
Phase 2 strategy: route_all() returns all matches in priority order, supporting
fallback/retry semantics in the executor.
Phase 5 (optional): may upgrade to an LLM-driven router.
"""
from typing import Iterable

from workers.base import SubTask, Worker


class NoCapabilityError(Exception):
    """Raised when no registered Worker has the required capability."""


class CapabilityRouter:
    """Routes a SubTask to one or more Workers whose capabilities match."""

    def __init__(self, workers: Iterable[Worker]):
        self.workers: list[Worker] = list(workers)

    def route(self, task: SubTask) -> Worker:
        """Return the first Worker matching the capability (Phase 1 behavior).

        Raises NoCapabilityError if no match.
        """
        matches = self.route_all(task)
        if not matches:
            available = ", ".join(f"{w.name}{sorted(w.capabilities)}" for w in self.workers)
            raise NoCapabilityError(
                f"No worker has capability '{task.capability_required}'. "
                f"Available workers: [{available}]"
            )
        return matches[0]

    def route_all(self, task: SubTask) -> list[Worker]:
        """Return ALL Workers matching the capability, in priority order.

        Empty list if no match (use route() if you want NoCapabilityError).
        Used for fallback/retry: executor iterates this list and tries
        the next worker if the current one fails.
        """
        return [w for w in self.workers if task.capability_required in w.capabilities]