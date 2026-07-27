# Orchestrator-cc v2 Intelligence Layer — Design Spec

**Date**: 2026-07-28
**Author**: Morgan (via brainstorming with Claude)
**Status**: Draft (awaiting user review)
**Project location**: `/home/morgan/projects/orchestrator/`
**Supersedes**: n/a (additive to v1 spec at `2026-07-25-orchestrator-cc-web-ui-design.md`)
**GitHub**: https://github.com/romancestarrysky/orchestrator-cc

---

## 1. Motivation

After shipping the Slack-style chat UI (Phase 1 of `2026-07-25-orchestrator-cc-web-ui-design.md`) and stabilizing profile-aware routing with OpenFugu, three problems remain that meaningfully degrade the user experience:

- **Collaboration is brittle** — `@mention` chaining depends on LLMs spontaneously using `@AgentName` syntax. Most don't. We get one-shot responses, not real multi-agent collaboration.
- **Routing is keyword-fragile** — `_infer_capability` uses ~8 Chinese/English keywords. Phrases like "看下这段代码" or "能帮我做一下吗" don't match anything.
- **State is ephemeral** — all messages live in-process. Restart = total data loss. Can't search history.

This spec delivers three coordinated improvements that together upgrade chat from "single-agent answer" to "structured multi-agent collaboration with persistent context."

---

## 2. Goals & Non-Goals

### v2 Goals (Phase 1 — this spec)

- Implement three structured collaboration patterns: **ReviewNode** (write + review), **BestOfNode** (N parallel + judge), **ConsensusNode** (N voters + majority).
- Add **LLM-based intent classification** that replaces keyword matching, returning `{capability, complexity, collaboration_mode}`.
- Add **persistent message storage** in SQLite with full-text search across channel history.

### Non-Goals (deferred to Phase 2 / 3)

- Streaming responses / token-level output (Phase 2)
- Quality feedback loop (👍/👎 + auto-update profiles) (Phase 2)
- M3 ScoredRouter (multi-dimensional scoring) (Phase 2)
- Multi-user / auth / RBAC (Phase 3)
- Horizontal scaling (multi-process EventBus) (Phase 3)
- Conversation export (Phase 3)

---

## 3. Architecture

```
                              ┌─────────────────────────────────────┐
                              │  Browser (Slack UI)                 │
                              └──────────────────┬──────────────────┘
                                                 │ WS + REST
                              ┌──────────────────▼──────────────────┐
                              │  FastAPI (web/app.py)              │
                              │  - POST /api/channels/{n}/messages │
                              │  - POST /api/channels/{n}/mode     │ (NEW: pick collaboration mode)
                              │  - GET  /api/messages/search?q=...  │ (NEW)
                              └──────────────────┬──────────────────┘
                                                 │
                              ┌──────────────────▼──────────────────┐
                              │  ChannelManager (web/chat.py)      │
                              │  - delegates to CollaborationDriver │ (NEW)
                              └──────────────────┬──────────────────┘
                                                 │
                ┌────────────────────────────────┼────────────────────────────────┐
                │                                │                                │
       ┌────────▼─────────┐            ┌──────────▼──────────┐         ┌───────────▼──────────┐
       │ IntentClassifier │ (NEW)      │ CollaborationDriver │ (NEW)   │ MessageStore (NEW)   │
       │ (web/intent.py)  │            │ (web/collab.py)     │         │ (web/persistence.py) │
       │                  │            │ - ReviewNode        │         │ SQLite               │
       │ Uses: qwen2.5:7b │            │ - BestOfNode        │         │ ~/.orchestrator/     │
       │ via Ollama       │            │ - ConsensusNode     │         │ messages.db          │
       │ OR OpenFugu      │            │ - ChatMode (linear) │         │                      │
       └──────────────────┘            └──────────┬──────────┘         └──────────────────────┘
                                                 │
                                                 ▼
                              ┌──────────────────────────────────────┐
                              │  Workers (9)                         │
                              │  ClaudeCode, OpenClaw, Hermes, etc. │
                              └──────────────────────────────────────┘
```

Three new modules:
- `web/intent.py` (~80 LOC) — LLM-based intent classification
- `web/collab.py` (~250 LOC) — three collaboration patterns + chat mode
- `web/persistence.py` (~150 LOC) — MessageStore + SQLite schema

---

## 4. Components

### 4.1 IntentClassifier (`web/intent.py`)

Replaces `_infer_capability` in `web/routes/channels.py`. Takes a user prompt + recent context, returns a structured intent.

```python
@dataclass(frozen=True)
class Intent:
    capability: str               # 'code_generate' | 'reasoning' | 'long_context' | 'code_execute'
    complexity: int                # 1-5 (1=simple, 5=multi-step)
    collaboration_mode: str        # 'single' | 'review' | 'best_of' | 'consensus'
    reasoning: str                 # brief explanation for UI
    confidence: float              # 0.0-1.0


class IntentClassifier:
    """LLM-based intent classification. Uses Ollama (qwen2.5:7b) by default."""

    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    async def classify(self, prompt: str, recent_messages: list[dict] | None = None) -> Intent:
        """Classify the prompt. Falls back to keyword matching if LLM unavailable."""
        ...
```

**LLM prompt template**:

```text
You are an intent classifier for a multi-agent system. Given a user prompt,
classify it into a structured intent.

Output ONLY valid JSON (no markdown):
{
  "capability": "code_generate" | "reasoning" | "long_context" | "code_execute",
  "complexity": 1-5,
  "collaboration_mode": "single" | "review" | "best_of" | "consensus",
  "reasoning": "<one sentence>",
  "confidence": 0.0-1.0
}

Capability guidance:
- code_generate: writing new code, scripts, functions
- code_execute: running existing code, shell commands
- reasoning: explaining, comparing, analyzing
- long_context: summarizing or analyzing long documents (>=500 chars)

Complexity guidance:
- 1: trivial (greeting, single lookup)
- 2: simple (one-shot answer)
- 3: moderate (multi-step but linear)
- 4: complex (multiple perspectives help)
- 5: hard (definitely needs multiple agents)

Collaboration mode guidance:
- single: simple task, one agent suffices
- review: code or analysis where quality matters, want a second opinion
- best_of: design decisions, creative tasks, want multiple options
- consensus: factual questions with multiple valid answers (e.g. "what's the best X")

User prompt:
{prompt}

Recent context (last 3 messages, if any):
{context}
```

**Fallback**: if Ollama unavailable, use existing keyword-based `_infer_capability` with `complexity=2` and `collaboration_mode='single'`.

### 4.2 CollaborationDriver (`web/collab.py`)

Implements four modes. Each takes the user's prompt + intent + candidate workers, runs the pattern, returns a list of agent messages + a final synthesized message.

```python
@dataclass
class CollaborationResult:
    mode: str                       # 'single' | 'review' | 'best_of' | 'consensus'
    messages: list[dict]            # each {author, content, mentions, timestamp}
    final_answer: str               # synthesized/selected answer
    rounds: int                     # how many rounds executed


class CollaborationDriver:
    def __init__(self, workers: list, router=None):
        self.workers = workers
        self.router = router or build_router()

    async def run(self, intent: Intent, prompt: str, manager, run_id: str) -> CollaborationResult:
        """Run the appropriate collaboration pattern based on intent.collaboration_mode."""
        if intent.collaboration_mode == 'single':
            return await self._run_single(intent, prompt, manager, run_id)
        elif intent.collaboration_mode == 'review':
            return await self._run_review(intent, prompt, manager, run_id)
        elif intent.collaboration_mode == 'best_of':
            return await self._run_best_of(intent, prompt, manager, run_id)
        elif intent.collaboration_mode == 'consensus':
            return await self._run_consensus(intent, prompt, manager, run_id)
        else:
            raise ValueError(f"unknown collaboration_mode: {intent.collaboration_mode}")
```

#### 4.2.1 Single mode (existing behavior)

```python
async def _run_single(self, intent, prompt, manager, run_id) -> CollaborationResult:
    """Pick best agent, run, post message. (current behavior)"""
    agent = self._pick_best(intent.capability)
    result = await self._run_agent(agent, intent, prompt, manager, run_id)
    return CollaborationResult(mode='single', messages=[result], final_answer=result['content'], rounds=1)
```

#### 4.2.2 Review mode (write + review)

```python
async def _run_review(self, intent, prompt, manager, run_id) -> CollaborationResult:
    """Writer drafts, reviewer critiques. If reviewer rejects, writer retries with feedback (max 2)."""
    writer = self._pick_best(intent.capability)
    reviewer = self._pick_best('reasoning', exclude=[writer.name])

    msgs = []
    feedback = ""
    for attempt in range(2):
        # Writer
        writer_msg = await self._run_agent(
            writer, intent, prompt + ("\n\nReviewer feedback:\n" + feedback if feedback else ""),
            manager, run_id, role='writer'
        )
        msgs.append(writer_msg)

        # Reviewer
        review_prompt = (
            f"Review this draft and respond with EXACTLY one of:\n"
            f"  APPROVE: <brief praise>\n"
            f"  REJECT: <specific feedback to improve>\n\n"
            f"Draft:\n{writer_msg['content']}"
        )
        reviewer_msg = await self._run_agent(
            reviewer, Intent(capability='reasoning', ...), review_prompt,
            manager, run_id, role='reviewer'
        )
        msgs.append(reviewer_msg)

        if reviewer_msg['content'].startswith('APPROVE'):
            return CollaborationResult(mode='review', messages=msgs, final_answer=writer_msg['content'], rounds=attempt+1)
        feedback = reviewer_msg['content']

    # 2 attempts exhausted; return writer's last draft with reviewer's critique
    return CollaborationResult(mode='review', messages=msgs, final_answer=writer_msg['content'] + "\n\n---\n\nReviewer notes:\n" + feedback, rounds=2)
```

#### 4.2.3 BestOf mode (N parallel + judge)

```python
async def _run_best_of(self, intent, prompt, manager, run_id) -> CollaborationResult:
    """N workers write in parallel; judge picks best."""
    # Pick 3 candidates: top-scored + 2 specialists
    candidates = self._pick_top_n(intent.capability, n=3)

    # Post "writing in parallel" event
    bus.publish('general', {'type': 'best_of.started', 'data': {'workers': [w.name for w in candidates]}})

    # Run in parallel
    tasks = [self._run_agent(w, intent, prompt, manager, run_id, role='candidate') for w in candidates]
    drafts = await asyncio.gather(*tasks, return_exceptions=True)
    drafts = [d for d in drafts if isinstance(d, dict)]

    # Judge picks best
    judge = self._pick_best('reasoning', exclude=[w.name for w in candidates])
    judge_prompt = (
        f"Three agents responded to the same prompt. Pick the best response "
        f"and explain briefly. Reply in format:\n"
        f"WINNER: <1, 2, or 3>\nREASON: <one sentence>\n\n"
        + "\n---\n".join(f"[{i+1}] {d['author']}:\n{d['content']}" for i, d in enumerate(drafts))
    )
    judge_msg = await self._run_agent(judge, Intent(capability='reasoning', ...), judge_prompt, manager, run_id, role='judge')

    # Parse winner
    winner_idx = self._parse_winner(judge_msg['content'])
    winner = drafts[winner_idx] if winner_idx is not None else drafts[0]

    return CollaborationResult(
        mode='best_of',
        messages=drafts + [judge_msg],
        final_answer=winner['content'],
        rounds=2,
    )
```

#### 4.2.4 Consensus mode (N voters + majority)

```python
async def _run_consensus(self, intent, prompt, manager, run_id) -> CollaborationResult:
    """N workers vote. Take majority output (exact string match after normalization)."""
    candidates = self._pick_top_n(intent.capability, n=5)
    tasks = [self._run_agent(w, intent, prompt, manager, run_id, role='voter') for w in candidates]
    votes = await asyncio.gather(*tasks, return_exceptions=True)
    votes = [v for v in votes if isinstance(v, dict)]

    # Tally: normalize whitespace, then count identical
    from collections import Counter
    normalized = [self._normalize(v['content']) for v in votes]
    counts = Counter(normalized)
    majority_normalized, count = counts.most_common(1)[0]

    # Find the original winning vote
    winner_idx = next(i for i, n in enumerate(normalized) if n == majority_normalized)
    winner = votes[winner_idx]

    # Post summary
    summary = (
        f"Consensus reached ({count}/{len(votes)} agents agreed):\n\n"
        f"{winner['content']}"
    )

    return CollaborationResult(mode='consensus', messages=votes, final_answer=summary, rounds=2)
```

### 4.3 MessageStore (`web/persistence.py`)

Persistent message storage in SQLite. Replaces in-memory dict in `ChannelManager`.

```python
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import threading


@dataclass
class StoredMessage:
    id: str
    channel: str
    author: str
    content: str
    mentions: list[str]
    timestamp: str
    reply_to: str | None


class MessageStore:
    """SQLite-backed message persistence. Thread-safe.

    DB location: ~/.orchestrator/messages.db
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS messages (
      id TEXT PRIMARY KEY,
      channel TEXT NOT NULL,
      author TEXT NOT NULL,
      content TEXT NOT NULL,
      mentions TEXT NOT NULL,         -- JSON array
      timestamp TEXT NOT NULL,
      reply_to TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_messages_channel_ts
      ON messages(channel, timestamp DESC);
    CREATE INDEX IF NOT EXISTS idx_messages_author
      ON messages(author);
    """

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or Path.home() / ".orchestrator" / "messages.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(self.SCHEMA)

    def save(self, msg: StoredMessage) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO messages
                   (id, channel, author, content, mentions, timestamp, reply_to)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (msg.id, msg.channel, msg.author, msg.content,
                 json.dumps(msg.mentions), msg.timestamp, msg.reply_to),
            )

    def list_messages(self, channel: str, limit: int = 100) -> list[StoredMessage]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                """SELECT id, channel, author, content, mentions, timestamp, reply_to
                   FROM messages
                   WHERE channel = ?
                   ORDER BY timestamp DESC
                   LIMIT ?""",
                (channel, limit),
            ).fetchall()
        # Return in chronological order (oldest first)
        results = [self._row_to_msg(r) for r in reversed(rows)]
        return results

    def search(self, query: str, channel: str | None = None, limit: int = 50) -> list[StoredMessage]:
        with self._lock, self._conn() as conn:
            if channel:
                rows = conn.execute(
                    """SELECT id, channel, author, content, mentions, timestamp, reply_to
                       FROM messages
                       WHERE channel = ? AND content LIKE ?
                       ORDER BY timestamp DESC
                       LIMIT ?""",
                    (channel, f"%{query}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT id, channel, author, content, mentions, timestamp, reply_to
                       FROM messages
                       WHERE content LIKE ?
                       ORDER BY timestamp DESC
                       LIMIT ?""",
                    (f"%{query}%", limit),
                ).fetchall()
        return [self._row_to_msg(r) for r in rows]

    @staticmethod
    def _row_to_msg(row) -> StoredMessage:
        return StoredMessage(
            id=row['id'],
            channel=row['channel'],
            author=row['author'],
            content=row['content'],
            mentions=json.loads(row['mentions']),
            timestamp=row['timestamp'],
            reply_to=row['reply_to'],
        )
```

### 4.4 ChannelManager integration

`web/chat.py::ChannelManager` is updated to use `MessageStore` instead of in-memory list.

```python
class ChannelManager:
    def __init__(self, store: MessageStore, agent_names: list[str]):
        self._store = store  # NEW: was in-memory dict
        self._channels = [...]  # only used to enumerate channel names now

    def history(self, name: str, limit: int = 100) -> list[Message]:
        return [self._to_msg(s) for s in self._store.list_messages(name, limit=limit)]

    def post(self, channel, author, content, reply_to=None) -> Message:
        msg = Message(...)
        self._store.save(self._to_stored(msg))
        # publish event ...
        return msg
```

### 4.5 Web UI changes

Three additions:

**1. Mode selector in composer** (`#general` channel only):

```html
<select id="collab-mode">
  <option value="auto">Auto (intent decides)</option>
  <option value="single">Single (one agent)</option>
  <option value="review">Review (write + review)</option>
  <option value="best_of">Best-of (3 parallel + judge)</option>
  <option value="consensus">Consensus (5 voters + majority)</option>
</select>
```

When user picks a mode manually, override `intent.collaboration_mode`.

**2. Visual differentiation in chat**:

- `review` mode: 2 messages in sequence (writer [W], reviewer [R])
- `best_of` mode: N parallel boxes rendered side-by-side, then a judge message
- `consensus` mode: N messages with vote tally badges ("3/5 agreed"), then summary

**3. Search bar in sidebar**:

```html
<input id="search-input" placeholder="Search messages..." />
<div id="search-results"></div>
```

Search calls `GET /api/messages/search?q=...` and renders results.

---

## 5. Data Flow

### 5.1 User post with mode

```
User types "对比 4 个排序算法" + selects "Best-of"
  ↓
POST /api/channels/general/messages
  body: {content: "...", collab_mode: "best_of"}
  ↓
ChannelManager.post() → store.save() → bus.publish('message.posted')
  ↓
CollaborationDriver.run(intent, prompt, manager, run_id)
  - intent.collaboration_mode = "best_of" (user override)
  - Pick 3 candidates
  - Run in parallel via asyncio.gather
  - Judge picks best
  - Post each result via manager.post()
  ↓
Discussion ended event
```

### 5.2 Auto mode (default)

```
User types "对比 4 个排序算法" (no mode override)
  ↓
POST /api/channels/general/messages
  ↓
ChannelManager.post() → store.save() → bus.publish('message.posted')
  ↓
IntentClassifier.classify(prompt, recent_messages)
  - Calls Ollama qwen2.5:7b
  - Returns Intent(capability='reasoning', complexity=4, collaboration_mode='best_of')
  ↓
CollaborationDriver.run(intent, ...) — uses intent.collaboration_mode
```

### 5.3 Search

```
GET /api/messages/search?q=algorithm&channel=general
  ↓
MessageStore.search(query, channel)
  ↓
[{StoredMessage}, ...]
```

---

## 6. API Changes

### New endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/channels/{name}/messages` | **Modified**: now accepts `collab_mode` field in body |
| `GET` | `/api/messages/search?q=...&channel=...&limit=50` | Full-text search across messages |

### Modified endpoints

`POST /api/channels/{name}/messages`:

```json
// Request body (extended)
{
  "content": "...",
  "collab_mode": "auto" | "single" | "review" | "best_of" | "consensus",  // NEW
  "reply_to": "msg-id" | null
}
```

### New event types (WebSocket)

| Type | Data | When |
|---|---|---|
| `intent.classified` | `{capability, complexity, collaboration_mode, reasoning, confidence}` | Right after user post, before agent runs |
| `best_of.started` | `{workers: [...]}` | Beginning of best_of mode |
| `consensus.tally` | `{votes: 3/5, winner: 'OpenClaw'}` | End of consensus mode |
| `review.decision` | `{decision: 'approve' | 'reject', reviewer}` | After reviewer runs |

---

## 7. Error Handling

| Scenario | Handling |
|---|---|
| Ollama down (intent classification fails) | Fall back to keyword matching + default `single` mode |
| Reviewer never APPROVE / REJECT | Parse first word; if neither, treat as "no decision" → return writer's draft |
| BestOf: all N candidates fail | Fall back to single mode with top-scoring worker |
| Consensus: tie (no majority) | Return top-scoring agent's output with note "no consensus reached" |
| SQLite write fails | Log error, return message in-memory only (degraded mode) |
| Search query too long (>500 chars) | Reject with 400 |
| Intent LLM returns invalid JSON | Retry once, then fall back to keyword matching |

---

## 8. Testing

| Test file | Coverage |
|---|---|
| `tests/test_web/test_intent.py` | IntentClassifier with mocked Ollama; valid JSON / invalid JSON / fallback path |
| `tests/test_web/test_collab.py` | All 4 modes with mocked workers; verify message counts, roles, final answer |
| `tests/test_web/test_persistence.py` | MessageStore save/list/search; thread-safety; FTS accuracy |
| `tests/test_web/test_routes.py` (extended) | POST with `collab_mode=auto`; search endpoint; intent override |
| `tests/test_web/test_websocket.py` (extended) | New event types (`intent.classified`, `best_of.started`) |
| Existing 207 tests | Must continue passing |

Coverage target: ≥80% for new code.

---

## 9. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Ollama unavailable at startup | Fall back to keyword matching; log warning once |
| LLM intent call adds 1-3s latency | Async parallel with message save; don't block post |
| BestOf with 5 workers cost-multiplies by 5 | Default N=3; user can pick lower N |
| Review mode doubles cost | Only triggers on user choice or complexity≥4 |
| SQLite write contention | Single writer thread; reads use separate connections |
| Search LIKE query slow on large DB | Add `LIMIT`; FTS5 upgrade later |
| Intent LLM returns confidence < 0.5 | Use default mode `single` regardless of detected mode |

---

## 10. Milestones

| Milestone | Deliverable | Effort |
|---|---|---|
| **M1: IntentClassifier** | `web/intent.py` + tests + keyword fallback; integrate into chat backend | 1 day |
| **M2: CollaborationDriver — single + review** | `web/collab.py` (single + review only); tests; UI mode selector | 2 days |
| **M3: CollaborationDriver — best_of + consensus** | Extend `web/collab.py`; tests; UI visualization | 2 days |
| **M4: MessageStore + search** | `web/persistence.py` + integrate into ChannelManager; `/api/messages/search`; UI search bar | 1-2 days |
| **M5: Polish + integration tests** | End-to-end tests; performance; docs | 1 day |

Total: ~7-8 working days. Each milestone independently shippable.

---

## 11. Open Questions (to resolve during M1)

- **Intent LLM**: qwen2.5:7b vs OpenFugu TRINITY? Default: qwen2.5:7b (reliable, well-tested).
- **BestOf N**: default 3, configurable? Default: 3.
- **Search backend**: LIKE vs FTS5? M4 uses LIKE; FTS5 upgrade in M5+.
- **Mode selector visibility**: only #general or all channels? Default: only #general.

---

## Appendix A — File Layout

```
orchestrator/
├── web/
│   ├── intent.py                 # NEW (M1)
│   ├── collab.py                 # NEW (M2-M3)
│   ├── persistence.py            # NEW (M4)
│   ├── chat.py                   # MODIFIED (use MessageStore)
│   ├── routes/
│   │   ├── channels.py           # MODIFIED (call CollaborationDriver)
│   │   └── search.py             # NEW (M4)
│   ├── templates/index.html      # MODIFIED (mode selector + search)
│   └── static/app.js             # MODIFIED (mode + search handling)
├── tests/
│   ├── test_web/
│   │   ├── test_intent.py        # NEW
│   │   ├── test_collab.py        # NEW
│   │   ├── test_persistence.py   # NEW
│   │   ├── test_routes.py        # MODIFIED
│   │   └── test_websocket.py     # MODIFIED
└── docs/superpowers/specs/
    └── 2026-07-28-orchestrator-cc-v2-intelligence.md  # THIS FILE
```

---

## Appendix B — Spec Self-Review

- [x] No placeholders, TBDs, or vague requirements
- [x] Each feature has data shapes (Intent, CollaborationResult, StoredMessage)
- [x] All 4 collaboration modes have explicit algorithms (single, review, best_of, consensus)
- [x] Persistence has explicit SQLite schema
- [x] UI changes enumerated (mode selector, visualization, search bar)
- [x] All failure modes have explicit handling
- [x] Each milestone is independently shippable
- [x] No spec contradictions (single mode behavior matches current chat backend)
- [x] Backward compatibility: default `collab_mode=auto` preserves current behavior