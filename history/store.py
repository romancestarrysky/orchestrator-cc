"""History store: persistent record of orchestrator runs.

Stores run metadata, per-node execution details, and results in SQLite.
DB location: ~/.orchestrator/history.db (per-user, cross-project).
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator


def default_db_path() -> Path:
    """Default location: ~/.orchestrator/history.db"""
    return Path.home() / ".orchestrator" / "history.db"


@dataclass
class RunRecord:
    """Summary of a single CLI invocation."""
    id: str
    created_at: str  # ISO timestamp
    prompt: str
    dag_json: str
    status: str  # 'completed' | 'failed'
    total_duration_sec: float


@dataclass
class NodeRecord:
    """Per-node execution details within a run."""
    run_id: str
    node_id: str
    capability: str
    status: str  # 'completed' | 'failed'
    attempts: int
    worker_used: str | None
    duration_sec: float
    error: str | None
    output: str | None = None
    artifacts_json: str | None = None
    metadata_json: str | None = None


class HistoryStore:
    """SQLite-backed persistent history of orchestrator runs.

    Schema:
    - runs: one row per CLI invocation
    - nodes: per-node execution details (FK to runs)
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS runs (
      id TEXT PRIMARY KEY,
      created_at TEXT NOT NULL,
      prompt TEXT NOT NULL,
      dag_json TEXT NOT NULL,
      status TEXT NOT NULL,
      total_duration_sec REAL
    );

    CREATE TABLE IF NOT EXISTS nodes (
      run_id TEXT NOT NULL,
      node_id TEXT NOT NULL,
      capability TEXT NOT NULL,
      status TEXT NOT NULL,
      attempts INTEGER NOT NULL,
      worker_used TEXT,
      duration_sec REAL,
      error TEXT,
      output TEXT,
      artifacts_json TEXT,
      metadata_json TEXT,
      PRIMARY KEY (run_id, node_id),
      FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
    """

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(self.SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # Enable foreign key constraints (off by default in SQLite)
        # so ON DELETE CASCADE actually works.
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- writes ----

    def new_run_id(self) -> str:
        """Generate a short, unique run id (8 hex chars)."""
        return uuid.uuid4().hex[:8]

    def save_run(self, run: RunRecord) -> None:
        """Insert or update a run record (UPSERT — does NOT trigger FK cascade).

        We use ON CONFLICT DO UPDATE instead of INSERT OR REPLACE because
        REPLACE is implemented as DELETE+INSERT in SQLite, which fires
        ON DELETE CASCADE and wipes the run's nodes.
        """
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO runs
                   (id, created_at, prompt, dag_json, status, total_duration_sec)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     created_at = excluded.created_at,
                     prompt = excluded.prompt,
                     dag_json = excluded.dag_json,
                     status = excluded.status,
                     total_duration_sec = excluded.total_duration_sec""",
                (run.id, run.created_at, run.prompt, run.dag_json,
                 run.status, run.total_duration_sec),
            )

    def save_node(self, node: NodeRecord) -> None:
        """Insert or update a node record (UPSERT)."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO nodes
                   (run_id, node_id, capability, status, attempts,
                    worker_used, duration_sec, error, output,
                    artifacts_json, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(run_id, node_id) DO UPDATE SET
                     capability = excluded.capability,
                     status = excluded.status,
                     attempts = excluded.attempts,
                     worker_used = excluded.worker_used,
                     duration_sec = excluded.duration_sec,
                     error = excluded.error,
                     output = excluded.output,
                     artifacts_json = excluded.artifacts_json,
                     metadata_json = excluded.metadata_json""",
                (node.run_id, node.node_id, node.capability, node.status,
                 node.attempts, node.worker_used, node.duration_sec,
                 node.error, node.output, node.artifacts_json,
                 node.metadata_json),
            )

    def delete_run(self, run_id: str) -> bool:
        """Delete a run (cascades to nodes). Returns True if deleted."""
        with self._conn() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            return cursor.rowcount > 0

    def prune_older_than(self, days: int) -> int:
        """Delete runs older than N days. Returns count deleted."""
        cutoff = time.time() - (days * 86400)
        # ISO 8601 cutoff: same as run.created_at format
        from datetime import datetime, timezone
        cutoff_iso = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
        with self._conn() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE created_at < ?", (cutoff_iso,))
            return cursor.rowcount

    # ---- reads ----

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        """List recent runs, newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, created_at, prompt, dag_json, status, total_duration_sec
                   FROM runs ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [RunRecord(**dict(r)) for r in rows]

    def get_run(self, run_id: str) -> RunRecord | None:
        """Get a single run by id."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT id, created_at, prompt, dag_json, status, total_duration_sec
                   FROM runs WHERE id = ?""",
                (run_id,),
            ).fetchone()
        return RunRecord(**dict(row)) if row else None

    def get_nodes(self, run_id: str) -> list[NodeRecord]:
        """Get all nodes for a run, in DAG order (by run_id insertion order)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT run_id, node_id, capability, status, attempts,
                          worker_used, duration_sec, error, output,
                          artifacts_json, metadata_json
                   FROM nodes WHERE run_id = ? ORDER BY rowid""",
                (run_id,),
            ).fetchall()
        return [NodeRecord(**dict(r)) for r in rows]

    def count(self) -> int:
        """Total number of runs in history."""
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()
            return row["n"]

    def count_nodes_for_run(self, run_id: str) -> int:
        """Count nodes for a specific run (debug helper)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM nodes WHERE run_id = ?", (run_id,)
            ).fetchone()
            return row["n"]