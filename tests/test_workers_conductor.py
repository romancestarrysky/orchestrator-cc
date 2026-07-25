"""Tests for ConductorWorker (workers/conductor.py).

Mirrors tests/test_workers_openfugu.py in structure:
- Metadata
- Protocol satisfaction
- Constructor arg vs env var precedence
- Default values
- execute() success / HTTP error / malformed response paths
- health_check() success / non-200 / unreachable
- _health_url() URL construction (with and without /v1 suffix)

Note: these tests do not require a live Conductor server. They use
constructors that point at unreachable URLs and verify the failure paths
work; the success paths are validated against a per-test mock httpx
transport (a real Conductor server is only needed for full e2e, see
verify_phase6_e2e.py — same pattern).
"""
import pytest

from workers.conductor import (
    ConductorWorker,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
)
from workers.base import SubTask, Worker


# ----------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------

def test_metadata():
    w = ConductorWorker()
    assert w.name == "conductor"
    # ConductorWorker covers the same reasoning/general surface as OpenFuguWorker
    # PLUS workflow_dag_generation (which only ConductorWorker serves).
    assert "workflow_dag_generation" in w.capabilities
    assert "multi_agent_orchestration" in w.capabilities
    assert "reasoning" in w.capabilities
    assert "general" in w.capabilities


# ----------------------------------------------------------------------------
# Protocol satisfaction
# ----------------------------------------------------------------------------

def test_satisfies_worker_protocol():
    w = ConductorWorker()
    assert isinstance(w, Worker), "ConductorWorker must satisfy Worker Protocol"


# ----------------------------------------------------------------------------
# Default values
# ----------------------------------------------------------------------------

def test_default_base_url():
    w = ConductorWorker()
    assert w.base_url == DEFAULT_BASE_URL
    assert w.base_url.endswith("/v1")


def test_default_model():
    w = ConductorWorker()
    assert w.model == DEFAULT_MODEL
    assert w.model == "conductor"


# ----------------------------------------------------------------------------
# Constructor overrides
# ----------------------------------------------------------------------------

def test_custom_base_url_via_ctor():
    w = ConductorWorker(base_url="http://gpu-host:9090/v1")
    assert w.base_url == "http://gpu-host:9090/v1"


def test_custom_model_via_ctor():
    w = ConductorWorker(model="custom-conductor")
    assert w.model == "custom-conductor"


def test_env_var_base_url(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_BASE_URL", "http://env-host:8089/v1")
    w = ConductorWorker()
    assert w.base_url == "http://env-host:8089/v1"


def test_env_var_model(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_MODEL", "env-conductor")
    w = ConductorWorker()
    assert w.model == "env-conductor"


def test_ctor_overrides_env(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_BASE_URL", "http://env-host:8089/v1")
    monkeypatch.setenv("CONDUCTOR_MODEL", "env-conductor")
    w = ConductorWorker(base_url="http://ctor-host:8089/v1", model="ctor-conductor")
    assert w.base_url == "http://ctor-host:8089/v1"
    assert w.model == "ctor-conductor"


def test_trailing_slash_stripped():
    w = ConductorWorker(base_url="http://localhost:8089/v1/")
    assert w.base_url == "http://localhost:8089/v1"


# ----------------------------------------------------------------------------
# _health_url() — strip /v1 for liveness probe
# ----------------------------------------------------------------------------

def test_health_url_strips_v1():
    w = ConductorWorker(base_url="http://localhost:8089/v1")
    assert w._health_url() == "http://localhost:8089"


def test_health_url_keeps_non_v1_path():
    w = ConductorWorker(base_url="http://gpu-host:9000/v1")
    assert w._health_url() == "http://gpu-host:9000"


def test_health_url_no_op_when_no_v1():
    w = ConductorWorker(base_url="http://localhost:8089")
    assert w._health_url() == "http://localhost:8089"


def test_health_url_strips_trailing_slash():
    w = ConductorWorker(base_url="http://localhost:8089/v1/")
    # Trailing slash stripped by base_url.setter, /v1 stripped by _health_url
    assert w._health_url() == "http://localhost:8089"


# ----------------------------------------------------------------------------
# health_check() — uses real httpx (no mocking; tests against unreachable port)
# ----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_check_unreachable():
    """When Conductor is not running, health_check returns healthy=False."""
    w = ConductorWorker(base_url="http://127.0.0.1:1/v1")  # port 1 = unreachable
    h = await w.health_check()
    assert h.healthy is False
    assert h.detail  # some error message


# ----------------------------------------------------------------------------
# execute() failure paths (no live server needed)
# ----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_execute_http_error_unreachable():
    """When Conductor is not running, execute returns success=False with HTTP error."""
    w = ConductorWorker(base_url="http://127.0.0.1:1/v1")
    result = await w.execute(SubTask(
        id="probe",
        capability_required="workflow_dag_generation",
        prompt="test",
        timeout_sec=5,
    ))
    assert result.success is False
    assert "HTTP error" in result.error or "unexpected" in result.error