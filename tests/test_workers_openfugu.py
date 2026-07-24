"""Tests for the OpenFuguWorker (HTTP-based LocalWorker, OpenAI-compatible endpoint)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from workers.base import SubTask
from workers.openfugu import OpenFuguWorker


def test_openfugu_worker_metadata():
    """Worker advertises name + capabilities + default model."""
    w = OpenFuguWorker()
    assert w.name == "openfugu"
    assert "multi_agent_orchestration" in w.capabilities
    assert "reasoning" in w.capabilities
    assert "general" in w.capabilities


def test_openfugu_worker_satisfies_protocol():
    """OpenFuguWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(OpenFuguWorker(), Worker)


def test_openfugu_worker_custom_base_url():
    """Constructor should accept custom base_url and model."""
    w = OpenFuguWorker(base_url="http://gpu-box:9999/v1", model="custom-model")
    assert w.base_url == "http://gpu-box:9999/v1"
    assert w.model == "custom-model"


def test_openfugu_worker_env_var_base_url(monkeypatch):
    """OPENFUGU_BASE_URL env var should be honored when constructor arg is None."""
    monkeypatch.setenv("OPENFUGU_BASE_URL", "http://env-host:7777/v1")
    monkeypatch.delenv("OPENFUGU_MODEL", raising=False)
    w = OpenFuguWorker()
    assert w.base_url == "http://env-host:7777/v1"


def test_openfugu_worker_env_var_model(monkeypatch):
    """OPENFUGU_MODEL env var should be honored when constructor arg is None."""
    monkeypatch.setenv("OPENFUGU_MODEL", "env-model-name")
    monkeypatch.delenv("OPENFUGU_BASE_URL", raising=False)
    w = OpenFuguWorker()
    assert w.model == "env-model-name"


def test_openfugu_worker_constructor_overrides_env(monkeypatch):
    """Constructor args should take precedence over env vars."""
    monkeypatch.setenv("OPENFUGU_BASE_URL", "http://env-host:7777/v1")
    monkeypatch.setenv("OPENFUGU_MODEL", "env-model")
    w = OpenFuguWorker(base_url="http://explicit:1234/v1", model="explicit-model")
    assert w.base_url == "http://explicit:1234/v1"
    assert w.model == "explicit-model"


def test_openfugu_worker_default_when_no_env(monkeypatch):
    """Defaults apply when no env vars and no constructor args."""
    monkeypatch.delenv("OPENFUGU_BASE_URL", raising=False)
    monkeypatch.delenv("OPENFUGU_MODEL", raising=False)
    w = OpenFuguWorker()
    assert w.base_url == "http://localhost:8088/v1"
    assert w.model == "fugu"


def test_openfugu_health_url_strips_v1_default():
    """Default base_url 'http://localhost:8088/v1' should strip /v1 for GET / probe."""
    w = OpenFuguWorker()
    # Without the strip, this would yield 'http://localhost:8088/v1/' which
    # OpenFugu's do_GET returns 404 for. After strip we get the actual root.
    assert w._health_url() == "http://localhost:8088"


def test_openfugu_health_url_preserves_no_v1():
    """If base_url doesn't end in /v1, we leave it alone."""
    w = OpenFuguWorker(base_url="http://gpu-box:9000")
    assert w._health_url() == "http://gpu-box:9000"


def test_openfugu_health_url_handles_custom_v1():
    """Custom base_url with /v1 still strips it for the probe."""
    w = OpenFuguWorker(base_url="http://gpu-host:9999/v1")
    assert w._health_url() == "http://gpu-host:9999"


def test_openfugu_health_url_trailing_slash_collapsed():
    """Idempotent on trailing slashes — we don't want 'host:8088//'."""
    w = OpenFuguWorker(base_url="http://localhost:8088/v1/")
    # rstrip("/") collapses before /v1-strip check → http://localhost:8088
    assert w._health_url() == "http://localhost:8088"


async def test_execute_success(monkeypatch):
    """execute() should POST to /chat/completions, return success with content."""
    w = OpenFuguWorker()

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "model": "fugu",
        "choices": [{"message": {"content": "hello from openfugu"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "fugu_turns": 5},
    }
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t1", capability_required="multi_agent_orchestration",
                   prompt="decompose and answer")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from openfugu"
    assert result.metadata["model"] == "fugu"
    assert result.metadata["usage"]["fugu_turns"] == 5


async def test_execute_http_error(monkeypatch):
    """httpx.HTTPError should produce success=False with error message."""
    import httpx

    w = OpenFuguWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(side_effect=httpx.HTTPError("connection refused"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t2", capability_required="multi_agent_orchestration",
                   prompt="say hi")
    result = await w.execute(task)

    assert result.success is False
    assert "connection refused" in result.error


async def test_execute_malformed_response(monkeypatch):
    """Missing choices[0].message.content should produce success=False."""
    w = OpenFuguWorker()

    fake_response = MagicMock()
    fake_response.json.return_value = {"choices": []}  # no choices
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t3", capability_required="general", prompt="hi")
    result = await w.execute(task)

    assert result.success is False
    assert "malformed response" in result.error


async def test_health_check_success(monkeypatch):
    """health_check returns healthy=True when GET / returns 200."""
    w = OpenFuguWorker()

    fake_response = MagicMock()
    fake_response.status_code = 200

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is True


async def test_health_check_non_200(monkeypatch):
    """health_check returns healthy=False when GET / returns non-200."""
    w = OpenFuguWorker()

    fake_response = MagicMock()
    fake_response.status_code = 404

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is False
    assert "404" in status.detail


async def test_health_check_failure(monkeypatch):
    """health_check returns healthy=False when GET / raises."""
    import httpx

    w = OpenFuguWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(side_effect=httpx.HTTPError("down"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is False
    assert "down" in status.detail
