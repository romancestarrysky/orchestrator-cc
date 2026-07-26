"""ConductorWorker: calls the OpenFugu-Ultra Conductor (workflow DAG generator).

Conductor is the "upper-level" orchestrator in OpenFugu's hierarchy — see
https://github.com/trotsky1997/OpenFugu. Unlike the TRINITY mini router
(see OpenFuguWorker), Conductor emits a 3-list workflow
(model_id / subtasks / access_list) in one LLM call, then executes it as
a DAG with explicit per-step visibility (each step's `access_list` says
which prior steps' outputs it can see).

Use case: tasks that benefit from a multi-step planning-then-execution flow
with explicit dependency structure (vs TRINITY's iterative role negotiation).
Architecturally this is a step toward orchestrator-cc using OpenFugu to
*decompose* tasks (DAG generation), not just *execute* them.

Configuration via environment variables (override defaults):
- CONDUCTOR_BASE_URL: defaults to "http://localhost:8089/v1"
- CONDUCTOR_MODEL: defaults to "conductor" (Conductor's wrapper model id)

Constructor args take precedence over env vars (for testing).
"""
import os

import httpx

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_BASE_URL = "http://localhost:8089/v1"
DEFAULT_MODEL = "conductor"


class ConductorWorker:
    """Worker Adapter that talks to a local OpenFugu-Ultra Conductor HTTP endpoint."""

    name = "conductor"
    # Conductor generates and executes a multi-step workflow DAG in one shot.
    # Best for tasks that need explicit planning with per-step visibility.
    # OpenFuguWorker (TRINITY mini) is the iterative alternative.
    capabilities = {
        "workflow_dag_generation",
        "multi_agent_orchestration",
        "reasoning",
        "general",
    }
    profile = WorkerProfile(
        strengths={
            "workflow_dag_generation": 0.90,
            "reasoning": 0.60,
            "multi_agent_orchestration": 0.50,
            "general": 0.55,
        },
        cost_tier="free",
        latency_tier="medium",
        best_for=["DAG planning", "task decomposition"],
        model="qwen2.5:7b",
    )

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.base_url = (
            base_url or os.environ.get("CONDUCTOR_BASE_URL", DEFAULT_BASE_URL)
        ).rstrip("/")
        self.model = model or os.environ.get("CONDUCTOR_MODEL", DEFAULT_MODEL)

    async def execute(self, task: SubTask) -> WorkerResult:
        try:
            async with httpx.AsyncClient(timeout=task.timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": task.prompt}],
                        "temperature": 0.7,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as e:
            return WorkerResult(success=False, output="", error=f"HTTP error: {e}")
        except Exception as e:
            return WorkerResult(success=False, output="", error=f"unexpected: {e}")

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            return WorkerResult(
                success=False,
                output="",
                error=f"malformed response: {e}",
            )

        return WorkerResult(
            success=True,
            output=content,
            metadata={
                "model": data.get("model", self.model),
                "usage": data.get("usage", {}),
            },
        )

    async def health_check(self) -> HealthStatus:
        # Conductor's serve_ultra.py handles GET / and /health. base_url includes
        # "/v1" by default (OpenAI-compat path), so strip before probing root —
        # same pattern as OpenFuguWorker.
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self._health_url()}/")
                if resp.status_code == 200:
                    return HealthStatus(healthy=True)
                return HealthStatus(
                    healthy=False,
                    detail=f"GET / returned HTTP {resp.status_code}",
                )
        except (OSError, httpx.HTTPError, httpx.RequestError) as e:
            return HealthStatus(healthy=False, detail=str(e))

    def _health_url(self) -> str:
        """Compute base URL for liveness probes by stripping the OpenAI-compat
        "/v1" suffix when present. Examples:

            "http://localhost:8089/v1"    → "http://localhost:8089"
            "http://gpu-host:9000/v1"     → "http://gpu-host:9000"
            "http://localhost:8089"        → "http://localhost:8089" (no-op)
        """
        base = self.base_url
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base.rstrip("/")


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(ConductorWorker(), Worker), "ConductorWorker must satisfy Worker Protocol"