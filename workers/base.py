"""Core data types and Worker Protocol for the orchestrator.

Language-agnostic contract: any worker (Python class, subprocess shim, remote agent)
that satisfies the Worker Protocol can be plugged into the orchestrator.
"""
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class SubTask:
    """The smallest unit of work the orchestrator dispatches to a Worker."""

    id: str
    capability_required: str
    prompt: str
    context: dict[str, Any] = field(default_factory=dict)
    timeout_sec: int = 60


@dataclass
class WorkerResult:
    """What a Worker returns after executing a SubTask."""

    success: bool
    output: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class HealthStatus:
    """Result of a Worker's health_check()."""

    healthy: bool
    detail: str = ""


@dataclass(frozen=True)
class WorkerProfile:
    """Metadata for a worker: how good at what, cost, latency, model.

    Used by profile-aware routers to pick the best agent for a given
    capability (vs first-match priority lists). Scores are 0..1.
    """

    strengths: dict[str, float]   # capability -> 0..1 score
    cost_tier: str                # 'free' | 'cheap' | 'medium' | 'expensive' | 'api'
    latency_tier: str             # 'fast' | 'medium' | 'slow'
    best_for: list[str]           # free-text descriptions
    model: str                    # backing LLM identifier


@runtime_checkable
class Worker(Protocol):
    """Protocol every Worker Adapter must satisfy.

    Implementations may be Python classes (LocalWorker), subprocess shims, or
    remote agents (Phase 6). The orchestrator only depends on this interface.
    """

    name: str
    capabilities: set[str]
    profile: WorkerProfile

    async def execute(self, task: SubTask) -> WorkerResult: ...

    async def health_check(self) -> HealthStatus: ...