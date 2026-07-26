"""ChannelManager: in-memory chat backend for orchestrator-cc Web UI.

Slack-style multi-agent discussion:
- Channels (e.g. 'general', 'claude-code') hold Messages.
- A user post to 'general' triggers a discussion: pick the best matching agent,
  let them respond, parse @mentions in their reply to chain to the next agent,
  and stop after max_rounds or when no more @mentions are found.
- Per-agent channels are informational only (no auto-driver).
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4


@dataclass
class Message:
    """A single message in a channel."""

    id: str
    channel: str
    author: str  # "user" or an agent name like "ClaudeCode"
    content: str
    mentions: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    reply_to: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "channel": self.channel,
            "author": self.author,
            "content": self.content,
            "mentions": list(self.mentions),
            "timestamp": self.timestamp,
            "reply_to": self.reply_to,
        }


# Match @AgentName patterns for the known worker roster. CamelCase keys match
# the chat-facing display names ("ClaudeCode") — see spec.
_MENTION_RE = re.compile(
    r"@(ClaudeCode|Hermes|OpenCode|MimoCode|OpenClaw|Conductor|OpenFugu|"
    r"LocalPython|LocalVllmQwen)"
)


def parse_mentions(content: str) -> list[str]:
    """Find @mentions in message content. Returns unique agent names preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _MENTION_RE.finditer(content):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


# Type aliases for the publisher injected into the manager.
PublisherFn = Callable[[str, dict[str, Any]], None]
RouterLike = Any  # CapabilityRouter (or ScoredRouter) — duck-typed


class ChannelManager:
    """In-memory channel/message store + discussion driver plumbing.

    Channels:
    - 'general' is the main discussion channel.
    - One channel per agent (e.g. 'claude-code', 'hermes', ...). Currently
      informational only — no auto-driver, just a place for the agent's
      channel feed.

    The manager publishes events through an injected PublisherFn (typically
    a thin wrapper around the EventBus). The publish call is synchronous and
    may be invoked from any thread.
    """

    def __init__(self, agent_names: list[str]):
        # agent_names are display names: ["ClaudeCode", "Hermes", ...]
        self._channels: dict[str, list[Message]] = {
            "general": [],
            **{self._agent_slug(n): [] for n in agent_names},
        }
        self._lock = threading.Lock()
        self._publish: Optional[PublisherFn] = None
        self._router: Optional[RouterLike] = None
        self._workers_by_name: dict[str, Any] = {}

    @staticmethod
    def _agent_slug(agent_name: str) -> str:
        """ClaudeCode -> claude-code"""
        return re.sub(r"(?<!^)(?=[A-Z])", "-", agent_name).lower()

    def all_channels(self) -> list[str]:
        return list(self._channels.keys())

    def history(self, name: str, limit: int = 100) -> list[Message]:
        with self._lock:
            return list(self._channels.get(name, []))[-limit:]

    def post(
        self,
        channel: str,
        author: str,
        content: str,
        reply_to: str | None = None,
    ) -> Message:
        msg = Message(
            id=uuid4().hex[:8],
            channel=channel,
            author=author,
            content=content,
            mentions=parse_mentions(content),
            reply_to=reply_to,
        )
        with self._lock:
            self._channels.setdefault(channel, []).append(msg)
        # Publish if a publisher is wired (e.g. by app.py at startup).
        if self._publish is not None:
            try:
                self._publish(channel, {
                    "type": "message.posted",
                    "channel": channel,
                    "data": msg.to_dict(),
                })
            except Exception:
                pass  # never let a publish failure break posting
        return msg

    def set_router(self, router: RouterLike, workers_by_name: dict) -> None:
        self._router = router
        self._workers_by_name = workers_by_name

    def set_publisher(self, publish_fn: PublisherFn) -> None:
        self._publish = publish_fn


# Global singleton
_manager: ChannelManager | None = None


_DEFAULT_AGENT_NAMES = [
    "ClaudeCode", "Conductor", "OpenFugu", "Hermes",
    "OpenCode", "MimoCode", "OpenClaw", "LocalPython", "LocalVllmQwen",
]


def get_manager(agent_names: list[str] | None = None) -> ChannelManager:
    """Return the process-wide ChannelManager, creating it on first call."""
    global _manager
    if _manager is None:
        _manager = ChannelManager(agent_names or _DEFAULT_AGENT_NAMES)
    return _manager


def reset_manager() -> None:
    """Drop the singleton — used by tests to isolate state between runs."""
    global _manager
    _manager = None
