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

from web.chat import ChannelManager, get_manager
from workers.base import SubTask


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
        thread_key = f"disc-{user_msg.id}"
        t = threading.Thread(
            target=_run_discussion_safe,
            args=(user_msg.id, req.content),
            daemon=True,
            name=thread_key,
        )
        t.start()
        _discussion_threads[thread_key] = t

    return {"message": user_msg.to_dict()}


# --------------------------------------------------------------------- #
# Discussion driver
# --------------------------------------------------------------------- #


def _run_discussion_safe(user_msg_id: str, prompt: str) -> None:
    """Thread entry — wrap _run_discussion in its own asyncio loop."""
    try:
        asyncio.run(_run_discussion_async(user_msg_id, prompt))
    except Exception:
        # Never let an exception bubble out of the daemon thread.
        pass


async def _run_discussion_async(user_msg_id: str, prompt: str) -> None:
    """The multi-agent discussion driver.

    1. Infer a capability from the prompt.
    2. Pick the BEST worker for that capability via profile.strengths
       (vs first-match priority in CapabilityRouter).
    3. Run the worker, post the response.
    4. If the response contains @mentions, chain to the first mentioned
       worker; stop when no more @mentions or max_rounds reached.
    """
    from entrypoints.cli import build_router  # local import to avoid cycle

    manager = get_manager()
    capability_router = build_router()

    capability = _infer_capability(prompt)

    # Profile-based selection: pick worker with highest profile.strengths
    # score for this capability. Fall back to all workers if no exact match.
    matching = [
        w for w in capability_router.workers if capability in w.capabilities
    ]
    if not matching:
        candidates = capability_router.workers
    else:
        candidates = matching

    def _score(w) -> float:
        p = getattr(w, "profile", None)
        if p is None:
            return 0.5
        return p.strengths.get(capability, 0.5)

    current_worker = max(candidates, key=_score)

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
        if current_worker.name in discussed:
            break
        discussed.add(current_worker.name)

        _publish("general", {
            "type": "agent.thinking",
            "channel": "general",
            "data": {
                "agent": _display_name(current_worker.name),
                "round": round_num,
                "capability": capability,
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

        task = SubTask(
            id=f"chat-{round_num}",
            capability_required=capability,
            prompt=context,
            timeout_sec=120,
        )

        try:
            result = await current_worker.execute(task)
        except Exception as e:
            manager.post(
                "general",
                _display_name(current_worker.name),
                f"(error: {e})",
                reply_to=user_msg_id,
            )
            break

        if not result.success:
            manager.post(
                "general",
                _display_name(current_worker.name),
                f"(failed: {result.error or 'unknown error'})",
                reply_to=user_msg_id,
            )
            break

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
