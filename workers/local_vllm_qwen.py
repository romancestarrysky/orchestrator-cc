"""LocalVllmQwenWorker: calls a local vLLM server (OpenAI-compatible API).

Default base_url points to the local Qwen deployment. Override via constructor
for other vLLM instances.
"""
import httpx

from .base import HealthStatus, SubTask, Worker, WorkerResult


class LocalVllmQwenWorker:
    """Worker Adapter that talks to a local vLLM OpenAI-compatible endpoint."""

    name = "local_vllm_qwen"
    capabilities = {"reasoning", "code_generate", "general"}

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen3.6-35B-A3B",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model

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