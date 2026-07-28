"""REST + driver routes for chat channels.

Slack-style: each user post to 'general' triggers a discussion
(pick best agent → respond → chain @mentions → stop).
"""
from __future__ import annotations

import asyncio
import re
import threading
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from web.chat import ChannelManager, get_manager, parse_mentions
from workers.base import SubTask

# Per-worker timeout based on profile.latency_tier.
# - fast: 60s   (OpenCode, LocalPython — small local models)
# - medium: 180s (Hermes, ClaudeCode warm)
# - slow: 300s  (ClaudeCode cold start, MimoCode model loading, OpenClaw provider setup)
# - default: 180s
_LATENCY_TIMEOUT = {"fast": 60, "medium": 180, "slow": 300}


def _timeout_for(worker) -> int:
    """Return per-worker timeout in seconds based on profile.latency_tier."""
    p = getattr(worker, "profile", None)
    if p is None:
        return 180  # default
    return _LATENCY_TIMEOUT.get(p.latency_tier, 180)


async def _health_check_async(worker) -> bool:
    """Run a worker's health_check(). Returns True if healthy.

    Any exception is treated as unhealthy (don't gate on transient errors).
    """
    try:
        status = await worker.health_check()
        return bool(status.healthy)
    except Exception:
        return False


# Use the threadsafe publisher in ws.py — wraps bus.publish() so callers
# from any thread (request handler thread, discussion thread, etc.) work
# without needing an explicit async loop. Imported lazily to avoid the
# app.py <-> ws.py <-> channels.py circular dependency.
_publish_threadsafe = None


def _publish(channel: str, event: dict) -> None:
    global _publish_threadsafe
    if _publish_threadsafe is None:
        from web.routes.ws import publish_threadsafe as _p
        _publish_threadsafe = _p
    _publish_threadsafe(channel, event)


router = APIRouter(prefix="/api/channels", tags=["channels"])


class PostMessageRequest(BaseModel):
    content: str
    reply_to: str | None = None
    # 'auto' = use IntentClassifier (default); explicit values skip classification
    # (M2+ will route accordingly; M1 only honors 'single' and treats the rest
    # as 'auto' for backward compatibility).
    collab_mode: str | None = None


class PostMessageResponse(BaseModel):
    message: dict


# Track in-flight discussion threads (best-effort; not for lifecycle control).
_discussion_threads: dict[str, threading.Thread] = {}


@router.get("")
async def list_channels():
    """Return all known channels (general + per-agent)."""
    return {"channels": get_manager().all_channels()}


@router.get("/{name}/messages")
async def get_messages(name: str, limit: int = 100):
    """Return the recent message history for a channel."""
    manager = get_manager()
    if name not in manager.all_channels():
        raise HTTPException(status_code=404, detail=f"channel {name} not found")
    return {
        "channel": name,
        "messages": [m.to_dict() for m in manager.history(name, limit=limit)],
    }


@router.post("/{name}/messages", status_code=201)
async def post_message(name: str, req: PostMessageRequest):
    """Post a user message. If channel == 'general', trigger a discussion."""
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="content required")

    manager = get_manager()
    if name not in manager.all_channels():
        raise HTTPException(status_code=404, detail=f"channel {name} not found")

    user_msg = manager.post(name, "user", req.content, reply_to=req.reply_to)

    if name == "general":
        # Run the discussion in a background thread. We don't await it —
        # the response returns immediately, and the discussion events
        # stream to subscribers via the EventBus.
        collab_mode = req.collab_mode if req.collab_mode and req.collab_mode != "auto" else None
        thread_key = f"disc-{user_msg.id}"
        t = threading.Thread(
            target=_run_discussion_safe,
            args=(user_msg.id, req.content, collab_mode),
            daemon=True,
            name=thread_key,
        )
        t.start()
        _discussion_threads[thread_key] = t

    return {"message": user_msg.to_dict()}


# --------------------------------------------------------------------- #
# Discussion driver
# --------------------------------------------------------------------- #


def _run_discussion_safe(
    user_msg_id: str, prompt: str, collab_mode_override: str | None = None,
) -> None:
    """Thread entry — wrap _run_discussion in its own asyncio loop."""
    try:
        asyncio.run(_run_discussion_async(user_msg_id, prompt, collab_mode_override))
    except Exception:
        # Never let an exception bubble out of the daemon thread.
        pass


async def _run_discussion_async(
    user_msg_id: str,
    prompt: str,
    collab_mode_override: str | None = None,
) -> None:
    """The multi-agent discussion driver.

    1. Infer a capability from the prompt.
    2. Filter to healthy candidates, sorted by profile.strengths (desc).
    3. Try the top candidate for this round with a per-worker timeout
       (based on profile.latency_tier). On timeout/error, fall back to the
       next-best undiscussed candidate.
    4. If the successful response contains @mentions, chain to the first
       mentioned worker; stop when no more @mentions or max_rounds reached.
    """
    from entrypoints.cli import build_router  # local import to avoid cycle
    from web.intent import IntentClassifier, _keyword_fallback

    manager = get_manager()
    capability_router = build_router()

    # Classify intent via LLM (falls back to keyword matching on Ollama failure).
    recent_msgs = [
        {'author': m.author, 'content': m.content}
        for m in manager.history('general', limit=3)
    ]
    try:
        intent = await IntentClassifier().classify(prompt, recent_msgs)
    except Exception:
        # If classification itself raises, use the keyword fallback directly.
        intent = _keyword_fallback(prompt)

    # Emit intent.classified event so UI can show 'intent detected: ...'
    # before any agent.thinking event.
    _publish("general", {
        "type": "intent.classified",
        "channel": "general",
        "data": {
            "capability": intent.capability,
            "complexity": intent.complexity,
            "collaboration_mode": intent.collaboration_mode,
            "reasoning": intent.reasoning,
            "confidence": intent.confidence,
        },
    })

    # M1: only 'single' mode is supported. M2-M3 will switch on
    # intent.collaboration_mode and use CollaborationDriver.
    collab_mode = collab_mode_override or intent.collaboration_mode
    if collab_mode != "single":
        collab_mode = "single"

    capability = intent.capability

    # All candidates with capability match (or all workers if no match).
    candidates_all = [
        w for w in capability_router.workers if capability in w.capabilities
    ]
    if not candidates_all:
        candidates_all = list(capability_router.workers)

    def _score(w) -> float:
        p = getattr(w, "profile", None)
        if p is None:
            return 0.5
        return p.strengths.get(capability, 0.5)

    # Sort by score descending — fallback order is the remaining tail.
    candidates_all.sort(key=_score, reverse=True)

    # Filter out unhealthy workers (health_check); if everyone is unhealthy,
    # fall back to trying them anyway (don't gate on transient errors).
    healthy: list = []
    for w in candidates_all:
        if await _health_check_async(w):
            healthy.append(w)
    candidates = healthy if healthy else candidates_all

    # ------------------------------------------------------------------ #
    # Routing precedence (highest to lowest):
    #   1. Explicit @mention in the user prompt (NEW)
    #   2. OpenFugu LLM-based router (when healthy)
    #   3. Profile scoring fallback
    # The `router` field in agent.thinking events signals which path won.
    # ------------------------------------------------------------------ #
    chosen_by_router: str | None = None
    chosen_by_mention: str | None = None  # display name, for telemetry

    # Precedence 1: @mention. If the user explicitly @-mentioned a worker
    # that exists in the candidate pool, honor that intent and skip OpenFugu
    # entirely. Falls through to OpenFugu if no @mention (or @mention is
    # to a worker outside the candidate pool — e.g. an unhealthy one).
    for mention in parse_mentions(prompt):
        worker_key = _worker_name_key(mention)
        if any(w.name == worker_key for w in candidates):
            chosen_by_router = worker_key
            chosen_by_mention = mention
            break

    if chosen_by_router is None:
        # Precedence 2: OpenFugu LLM router.
        try:
            from workers.openfugu import OpenFuguWorker

            openfugu = OpenFuguWorker()
            # Only attempt OpenFugu routing when the server is configured AND
            # we have a non-empty candidate pool.
            if (
                getattr(openfugu, "base_url", None)
                and candidates
            ):
                route_result = await openfugu.route(
                    prompt=prompt,
                    candidates=candidates,
                    timeout_sec=15,
                )
                if route_result.success:
                    pick_name = route_result.output.strip()
                    if any(w.name == pick_name for w in candidates):
                        chosen_by_router = pick_name
        except Exception:
            # Any failure (server down, HTTPError, parse miss, import error)
            # → silently fall back to profile-based selection below.
            chosen_by_router = None

    max_rounds = 3
    rounds_completed = 0
    discussed: set[str] = set()

    # Initial system note — prepended to context on round 0 to nudge agents
    # to @mention when another agent's expertise would help.
    system_note = (
        "You are part of a multi-agent discussion. Other agents available:\n"
        "- ClaudeCode (claude-opus-4.5) — strong at complex reasoning and code review\n"
        "- Hermes (gpt-4.1) — balanced general-purpose\n"
        "- OpenCode (qwen2.5-coder-7b) — fast code generation\n"
        "- MimoCode (mimo-7b) — math/algorithm specialist\n"
        "- OpenClaw (agnes) — long-context analysis\n"
        "\nIf another agent's expertise would help, @mention them in your reply "
        "(e.g. 'I think @Hermes should verify this'). Keep replies focused."
    )

    for round_num in range(max_rounds + 1):
        # Pick the highest-scoring undiscussed candidate.
        # On round 0, prefer the OpenFugu TRINITY choice if it picked a
        # healthy candidate that is still in the candidate pool.
        current_worker = None
        if round_num == 0 and chosen_by_router is not None:
            current_worker = next(
                (
                    w for w in candidates
                    if w.name == chosen_by_router
                    and w.name not in discussed
                ),
                None,
            )
        if current_worker is None:
            current_worker = next(
                (w for w in candidates if w.name not in discussed),
                None,
            )
        if current_worker is None:
            break
        discussed.add(current_worker.name)

        # Record which router picked this worker so the UI / log shows
        # whether @mention, OpenFugu, or profile-scoring made the call.
        if round_num == 0 and chosen_by_router == current_worker.name:
            router_source = "mention" if chosen_by_mention else "openfugu"
        else:
            router_source = "profile_fallback"

        _publish("general", {
            "type": "agent.thinking",
            "channel": "general",
            "data": {
                "agent": _display_name(current_worker.name),
                "round": round_num,
                "capability": capability,
                "router": router_source,
            },
        })

        # Build recent context.
        recent = manager.history("general", limit=20)
        context_lines = [
            f"[{m.author}] {m.content}" for m in recent
        ]
        if round_num == 0:
            context_lines.insert(0, system_note)
        context = "\n".join(context_lines)

        # Try this worker; on failure (timeout/error), fall back to the next
        # best undiscussed candidate within this round. Don't mark failed
        # workers as 'discussed' — they'd never be retried in later rounds.
        tried_names: list[str] = []
        result = None
        tried_worker = current_worker
        while True:
            timeout_sec = _timeout_for(tried_worker)
            task = SubTask(
                id=f"chat-{round_num}-{tried_worker.name}",
                capability_required=capability,
                prompt=context,
                timeout_sec=timeout_sec,
            )

            try:
                result = await tried_worker.execute(task)
            except Exception as e:
                err_text = f"error: {e}"
                result = None
            else:
                if result.success:
                    break
                err_text = result.error or "unknown error"
                result = None

            tried_names.append(tried_worker.name)
            next_worker = next(
                (
                    w for w in candidates
                    if w.name not in discussed and w.name not in tried_names
                ),
                None,
            )
            if next_worker is None:
                # No more candidates for this round; record a failure post
                # attributed to the last tried worker.
                manager.post(
                    "general",
                    _display_name(tried_worker.name),
                    f"(failed: {err_text})",
                    reply_to=user_msg_id,
                )
                current_worker = tried_worker
                result = None
                break

            _publish("general", {
                "type": "agent.thinking",
                "channel": "general",
                "data": {
                    "agent": _display_name(next_worker.name),
                    "round": round_num,
                    "capability": capability,
                    "fallback_from": _display_name(tried_worker.name),
                },
            })
            tried_worker = next_worker

        if result is None or not result.success:
            # All fallbacks exhausted for this round; move on.
            break

        current_worker = tried_worker
        agent_msg = manager.post(
            "general",
            _display_name(current_worker.name),
            result.output,
            reply_to=user_msg_id,
        )
        rounds_completed += 1

        # Parse @mentions for next round.
        if (
            agent_msg.mentions
            and round_num < max_rounds
        ):
            next_name = agent_msg.mentions[0]
            next_worker = next(
                (w for w in capability_router.workers if w.name == _worker_name_key(next_name)),
                None,
            )
            if next_worker is not None:
                current_worker = next_worker
                continue

        break

    _publish("general", {
        "type": "discussion.ended",
        "channel": "general",
        "data": {"rounds": rounds_completed, "user_msg_id": user_msg_id},
    })


# --------------------------------------------------------------------- #
# Heuristics + name mapping
# --------------------------------------------------------------------- #


# Word boundary tokens for keyword matching — prevents "code" matching
# inside "execute" etc.
_LONG_CONTEXT_TOKENS = re.compile(
    r"\b(long|全文|整个文档|full\s+document|summarize|总结|summary|long_context)\b"
)
_CODE_TOKENS = re.compile(
    r"\b(code|implement|function|class|python|javascript|typescript|"
    r"develop|build|script|写|实现|脚本)\b"
)
_MATH_TOKENS = re.compile(
    r"\b(算法|algorithm|数学|math|complexity|复杂度)\b"
)
_EXEC_TOKENS = re.compile(
    r"\b(run|execute|shell|command|exec|执行|运行)\b"
)
_REASON_TOKENS = re.compile(
    r"\b(review|compare|analyze|explain|what|why|how|difference|"
    r"对比|分析|解释|如何|为什么|什么)\b"
)
_ORCH_TOKENS = re.compile(
    r"\b(orchestrate|coordinate|multi-agent|workflow|pipeline|dag)\b"
)


def _infer_capability(prompt: str) -> str:
    """Better heuristic: detect capability from prompt keywords.

    Returns one of: 'long_context', 'code_generate', 'code_execute',
                    'reasoning', 'multi_agent_orchestration'.
    """
    p = prompt.lower()
    # Long context signals
    if _LONG_CONTEXT_TOKENS.search(p):
        return "long_context"
    # Math/algorithm (MimoCode scores high in code_generate for math)
    if _MATH_TOKENS.search(p):
        return "code_generate"
    # Code generation (specific)
    if _CODE_TOKENS.search(p):
        return "code_generate"
    # Code execution
    if _EXEC_TOKENS.search(p):
        return "code_execute"
    # Orchestration signals
    if _ORCH_TOKENS.search(p):
        return "multi_agent_orchestration"
    # Analysis / comparison / explanation
    if _REASON_TOKENS.search(p):
        return "reasoning"
    # Default
    return "reasoning"


# Map display names ("ClaudeCode") to worker.name ("claude_code")
_DISPLAY_TO_WORKER = {
    "ClaudeCode": "claude_code",
    "Hermes": "hermes",
    "OpenCode": "opencode",
    "MimoCode": "mimo_code",
    "OpenClaw": "openclaw",
    "Conductor": "conductor",
    "OpenFugu": "openfugu",
    "LocalPython": "local_python",
    "LocalVllmQwen": "local_vllm_qwen",
}


def _display_name(worker_name: str) -> str:
    """worker.name -> display name."""
    for disp, w_name in _DISPLAY_TO_WORKER.items():
        if w_name == worker_name:
            return disp
    return worker_name


def _worker_name_key(display: str) -> str:
    """display name -> worker.name. Default to lower-cased display."""
    return _DISPLAY_TO_WORKER.get(display, display.lower())
