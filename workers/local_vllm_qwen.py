"""LocalVllmQwenWorker: calls a local vLLM server (OpenAI-compatible API).

Configuration via environment variables (override defaults):
- VLLM_BASE_URL: defaults to "http://localhost:8000/v1"
- VLLM_MODEL: defaults to "Qwen/Qwen3.6-35B-A3B"

Constructor args take precedence over env vars (for testing).
"""
import os

import httpx

from .base import HealthStatus, SubTask, Worker, WorkerResult, WorkerProfile

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"


class LocalVllmQwenWorker:
    """Worker Adapter that talks to a local vLLM OpenAI-compatible endpoint."""

    name = "local_vllm_qwen"
    capabilities = {"reasoning", "code_generate", "general"}
    profile = WorkerProfile(
        strengths={"reasoning": 0.65, "code_generate": 0.60, "general": 0.60},
        cost_tier="free",
        latency_tier="medium",
        best_for=["fallback reasoning"],
        model="qwen2.5-7b",
    )

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.model = model or os.environ.get("VLLM_MODEL", DEFAULT_MODEL)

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
            metadata={"model": self.model, "usage": data.get("usage", {})},
        )

    async def health_check(self) -> HealthStatus:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/models")
                resp.raise_for_status()
                return HealthStatus(healthy=True)
        except (OSError, httpx.HTTPError, httpx.RequestError) as e:
            return HealthStatus(healthy=False, detail=str(e))


# Verify it satisfies the Protocol at import time (defensive)
assert isinstance(LocalVllmQwenWorker(), Worker), "LocalVllmQwenWorker must satisfy Worker Protocol"