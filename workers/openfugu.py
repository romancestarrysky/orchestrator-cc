"""OpenFuguWorker: calls a local OpenFugu multi-agent orchestrator (OpenAI-compatible API).

OpenFugu is the open-source reimplementation of Sakana AI's Fugu — see
https://github.com/trotsky1997/OpenFugu. It exposes a single OpenAI-compatible
chat-completions endpoint that internally routes work to a pool of LLM workers
via a TRINITY-style router. From this orchestrator's perspective it looks like
just another OpenAI-compatible HTTP endpoint (overlap with LocalVllmQwenWorker
by design).

Configuration via environment variables (override defaults):
- OPENFUGU_BASE_URL: defaults to "http://localhost:8088/v1"
- OPENFUGU_MODEL: defaults to "fugu" (OpenFugu's wrapper model identifier)

Constructor args take precedence over env vars (for testing).
"""
import os

import httpx

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_BASE_URL = "http://localhost:8088/v1"
DEFAULT_MODEL = "fugu"


class OpenFuguWorker:
    """Worker Adapter that talks to a local OpenFugu OpenAI-compatible endpoint."""

    name = "openfugu"
    # OpenFugu is the "multi-agent orchestrator as one model" — strongest fit for
    # tasks that benefit from internal multi-agent dispatch. Falls back gracefully
    # for plain reasoning/general use cases (the worker pool behind OpenFugu
    # decides what to do).
    capabilities = {"multi_agent_orchestration", "reasoning", "general"}
    profile = WorkerProfile(
        strengths={"multi_agent_orchestration": 0.85, "reasoning": 0.55, "general": 0.60},
        cost_tier="free",
        latency_tier="medium",
        best_for=["multi-agent decomposition"],
        model="trinity-router-0.6b",
    )

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.base_url = (
            base_url or os.environ.get("OPENFUGU_BASE_URL", DEFAULT_BASE_URL)
        ).rstrip("/")
        self.model = model or os.environ.get("OPENFUGU_MODEL", DEFAULT_MODEL)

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
            metadata={"model": data.get("model", self.model),
                      "usage": data.get("usage", {})},
        )

    async def health_check(self) -> HealthStatus:
        # OpenFugu's serve.py only responds 200 to GET / and /health (do_GET
        # dispatch). Since OpenFuguWorker.base_url defaults to include "/v1"
        # (the OpenAI-compat path prefix for /chat/completions), the simple
        # `GET {base_url}/` would hit "http://host:8088/v1/" — not a route
        # OpenFugu handles (returns 404). Strip the "/v1" suffix before
        # appending "/" so we probe the actual root.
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

            "http://localhost:8088/v1"    → "http://localhost:8088"
            "http://gpu-host:9000/v1"     → "http://gpu-host:9000"
            "http://localhost:8088"        → "http://localhost:8088" (no-op)
        """
        base = self.base_url
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base.rstrip("/")


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(OpenFuguWorker(), Worker), "OpenFuguWorker must satisfy Worker Protocol"
