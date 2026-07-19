"""Tests for HistoryStore (SQLite persistence)."""
import json
import time
from pathlib import Path

import pytest

from history import HistoryStore, NodeRecord, RunRecord


@pytest.fixture
def store(tmp_path):
    """Each test gets a fresh SQLite DB in tmp_path."""
    db = tmp_path / "test_history.db"
    s = HistoryStore(db_path=db)
    yield s
    # No explicit close needed; contextmanager handles it


def test_new_run_id_unique():
    """new_run_id should produce unique ids."""
    s = HistoryStore(db_path="/tmp/test_unique.db")
    ids = {s.new_run_id() for _ in range(100)}
    assert len(ids) == 100  # all unique
    assert all(len(i) == 8 for i in ids)


def test_save_and_get_run(store):
    """save_run + get_run roundtrip."""
    run = RunRecord(
        id="abc12345",
        created_at="2026-07-19T00:00:00+00:00",
        prompt="test prompt",
        dag_json='[{"id": "n1"}]',
        status="completed",
        total_duration_sec=12.5,
    )
    store.save_run(run)

    fetched = store.get_run("abc12345")
    assert fetched is not None
    assert fetched.id == "abc12345"
    assert fetched.prompt == "test prompt"
    assert fetched.status == "completed"
    assert fetched.total_duration_sec == 12.5


def test_get_run_not_found(store):
    """get_run returns None for unknown id."""
    assert store.get_run("nonexistent") is None


def test_save_and_get_nodes(store):
    """save_node + get_nodes roundtrip, ordered by insertion."""
    run_id = "run1"
    store.save_run(RunRecord(
        id=run_id, created_at="2026-07-19T00:00:00+00:00",
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))

    store.save_node(NodeRecord(
        run_id=run_id, node_id="n1", capability="code_generate",
        status="completed", attempts=1, worker_used="claude_code",
        duration_sec=5.2, error=None, output="print('hi')",
    ))
    store.save_node(NodeRecord(
        run_id=run_id, node_id="n2", capability="code_execute",
        status="failed", attempts=2, worker_used="local_python",
        duration_sec=0.1, error="NameError", output=None,
    ))

    nodes = store.get_nodes(run_id)
    assert len(nodes) == 2
    assert nodes[0].node_id == "n1"
    assert nodes[0].output == "print('hi')"
    assert nodes[1].node_id == "n2"
    assert nodes[1].error == "NameError"


def test_list_runs_newest_first(store):
    """list_runs orders by created_at DESC."""
    for i, ts in enumerate([
        "2026-07-19T00:00:00+00:00",
        "2026-07-19T00:01:00+00:00",
        "2026-07-19T00:02:00+00:00",
    ]):
        store.save_run(RunRecord(
            id=f"r{i}", created_at=ts, prompt=f"p{i}",
            dag_json="[]", status="completed", total_duration_sec=0.0,
        ))

    runs = store.list_runs()
    assert len(runs) == 3
    assert [r.id for r in runs] == ["r2", "r1", "r0"]


def test_list_runs_respects_limit(store):
    """list_runs(limit=N) returns at most N runs."""
    for i in range(5):
        store.save_run(RunRecord(
            id=f"r{i}", created_at=f"2026-07-19T00:0{i}:00+00:00",
            prompt=f"p{i}", dag_json="[]", status="completed", total_duration_sec=0.0,
        ))

    runs = store.list_runs(limit=2)
    assert len(runs) == 2


def test_delete_run_cascades_to_nodes(store):
    """delete_run removes the run AND its nodes."""
    run_id = "to_delete"
    store.save_run(RunRecord(
        id=run_id, created_at="2026-07-19T00:00:00+00:00",
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))
    store.save_node(NodeRecord(
        run_id=run_id, node_id="n1", capability="code_execute",
        status="completed", attempts=1, worker_used="local_python",
        duration_sec=0.1, error=None,
    ))

    assert store.delete_run(run_id) is True
    assert store.get_run(run_id) is None
    assert store.get_nodes(run_id) == []


def test_delete_run_not_found(store):
    """delete_run returns False for unknown id."""
    assert store.delete_run("nonexistent") is False


def test_count(store):
    """count returns total number of runs."""
    assert store.count() == 0
    store.save_run(RunRecord(
        id="a", created_at="2026-07-19T00:00:00+00:00",
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))
    assert store.count() == 1


def test_prune_older_than(store):
    """prune_older_than removes only old runs."""
    from datetime import datetime, timezone, timedelta

    # Old run
    old = datetime.now(timezone.utc) - timedelta(days=60)
    store.save_run(RunRecord(
        id="old", created_at=old.isoformat(),
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))
    # Recent run
    new = datetime.now(timezone.utc) - timedelta(days=1)
    store.save_run(RunRecord(
        id="new", created_at=new.isoformat(),
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))

    deleted = store.prune_older_than(days=30)
    assert deleted == 1
    assert store.get_run("old") is None
    assert store.get_run("new") is not None


def test_default_db_path():
    """default_db_path returns ~/.orchestrator/history.db."""
    from history import default_db_path
    p = default_db_path()
    assert p.name == "history.db"
    assert ".orchestrator" in str(p)


def test_concurrent_writes_safe(tmp_path):
    """Two stores against same DB shouldn't corrupt data."""
    db = tmp_path / "concurrent.db"
    s1 = HistoryStore(db_path=db)
    s2 = HistoryStore(db_path=db)

    s1.save_run(RunRecord(
        id="from_s1", created_at="2026-07-19T00:00:00+00:00",
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))
    s2.save_run(RunRecord(
        id="from_s2", created_at="2026-07-19T00:00:01+00:00",
        prompt="p", dag_json="[]", status="completed", total_duration_sec=0.0,
    ))

    # Both records should be readable
    assert s1.get_run("from_s1") is not None
    assert s1.get_run("from_s2") is not None
    assert s1.count() == 2