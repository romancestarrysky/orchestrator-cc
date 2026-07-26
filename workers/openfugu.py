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

    async def route(
        self,
        prompt: str,
        candidates: list[str],
        timeout_sec: int = 30,
    ) -> WorkerResult:
        """Ask OpenFugu TRINITY to pick the best agent for the prompt.

        Uses OpenFugu's multi-agent router as an LLM-based smart router:
        given the user prompt and a list of candidate agent names, it returns
        ONE chosen agent name. Falls back to a parse-side validation against
        the candidate list; if the model's answer isn't a known candidate, the
        call reports failure so the caller can fall back to profile scoring.

        Args:
            prompt: The user prompt to route.
            candidates: Worker names to choose from (e.g. ['claude_code',
                'hermes', 'opencode']).
            timeout_sec: HTTP timeout for the OpenFugu request.

        Returns:
            WorkerResult with success=True and output == chosen agent name.
            On HTTP/parse failure, success=False with a descriptive error.
        """
        if not candidates:
            return WorkerResult(
                success=False,
                output="",
                error="no candidates provided to route()",
            )

        routing_prompt = (
            f"User request:\n\n{prompt}\n\n"
            f"Available agents (pick EXACTLY ONE): "
            f"{', '.join(candidates)}\n\n"
            f"Reply with ONLY the agent name, no explanation or punctuation. "
            f"For example: {candidates[0]}"
        )

        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": routing_prompt}],
                        "temperature": 0.0,
                        "max_tokens": 50,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as e:
            return WorkerResult(
                success=False, output="",
                error=f"openfugu route HTTP error: {e}",
            )
        except Exception as e:
            return WorkerResult(
                success=False, output="",
                error=f"openfugu route failed: {e}",
            )

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            return WorkerResult(
                success=False,
                output="",
                error=f"openfugu route malformed response: {e}",
            )

        # Take the first whitespace-separated token — handles "Hermes\n" or
        # "`Hermes`" or "Answer: Hermes" robustly. Strip outer backticks,
        # surrounding whitespace, and trailing punctuation the model may add.
        chosen_raw = content.strip().strip("`").strip()
        first_token = chosen_raw.split()[0] if chosen_raw else ""
        # Strip a stray trailing backtick or quote that survived the outer
        # strip (e.g. "hermes`") and standard sentence punctuation.
        first_token = first_token.rstrip("`'\",.;:!?")
        # Case-insensitive match against candidates.
        chosen = next(
            (c for c in candidates if c.lower() == first_token.lower()),
            None,
        )
        if chosen is None:
            return WorkerResult(
                success=False,
                output=content,
                error=f"openfugu route returned unknown agent: {first_token!r}",
            )

        return WorkerResult(
            success=True,
            output=chosen,
            metadata={
                "router": "openfugu",
                "raw_response": content,
                "model": data.get("model", self.model),
                "candidates": list(candidates),
            },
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
