"""Tests for the LocalVllmQwenWorker (HTTP-based LocalWorker)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from workers.base import SubTask
from workers.local_vllm_qwen import LocalVllmQwenWorker


def test_vllm_worker_metadata():
    """Worker advertises name + capabilities + default model."""
    w = LocalVllmQwenWorker()
    assert w.name == "local_vllm_qwen"
    assert "reasoning" in w.capabilities
    assert "code_generate" in w.capabilities
    assert "general" in w.capabilities


def test_vllm_worker_satisfies_protocol():
    """LocalVllmQwenWorker must satisfy the Worker Protocol."""
    from workers.base import Worker

    assert isinstance(LocalVllmQwenWorker(), Worker)


def test_vllm_worker_custom_base_url():
    """Constructor should accept custom base_url and model."""
    w = LocalVllmQwenWorker(base_url="http://gpu-box:9999/v1", model="custom-model")
    assert w.base_url == "http://gpu-box:9999/v1"
    assert w.model == "custom-model"


def test_vllm_worker_env_var_base_url(monkeypatch):
    """VLLM_BASE_URL env var should be honored when constructor arg is None."""
    monkeypatch.setenv("VLLM_BASE_URL", "http://env-host:7777/v1")
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    w = LocalVllmQwenWorker()
    assert w.base_url == "http://env-host:7777/v1"


def test_vllm_worker_env_var_model(monkeypatch):
    """VLLM_MODEL env var should be honored when constructor arg is None."""
    monkeypatch.setenv("VLLM_MODEL", "env-model-name")
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    w = LocalVllmQwenWorker()
    assert w.model == "env-model-name"


def test_vllm_worker_constructor_overrides_env(monkeypatch):
    """Constructor args should take precedence over env vars."""
    monkeypatch.setenv("VLLM_BASE_URL", "http://env-host:7777/v1")
    monkeypatch.setenv("VLLM_MODEL", "env-model")
    w = LocalVllmQwenWorker(base_url="http://explicit:1234/v1", model="explicit-model")
    assert w.base_url == "http://explicit:1234/v1"
    assert w.model == "explicit-model"


def test_vllm_worker_default_when_no_env(monkeypatch):
    """Defaults apply when no env vars and no constructor args."""
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    w = LocalVllmQwenWorker()
    assert w.base_url == "http://localhost:8000/v1"
    assert w.model == "Qwen/Qwen3.6-35B-A3B"


async def test_execute_success(monkeypatch):
    """execute() should POST to /chat/completions, return success with content."""
    w = LocalVllmQwenWorker()

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "choices": [{"message": {"content": "hello from qwen"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t1", capability_required="general", prompt="say hi")
    result = await w.execute(task)

    assert result.success is True
    assert result.output == "hello from qwen"
    assert result.metadata["usage"]["prompt_tokens"] == 5


async def test_execute_http_error(monkeypatch):
    """httpx.HTTPError should produce success=False with error message."""
    import httpx

    w = LocalVllmQwenWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.post = AsyncMock(side_effect=httpx.HTTPError("connection refused"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    task = SubTask(id="t2", capability_required="general", prompt="say hi")
    result = await w.execute(task)

    assert result.success is False
    assert "connection refused" in result.error


async def test_health_check_success(monkeypatch):
    """health_check returns healthy=True when /models responds 200."""
    w = LocalVllmQwenWorker()

    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(return_value=fake_response)

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is True


async def test_health_check_failure(monkeypatch):
    """health_check returns healthy=False when /models fails."""
    import httpx

    w = LocalVllmQwenWorker()

    fake_client = AsyncMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.get = AsyncMock(side_effect=httpx.HTTPError("down"))

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: fake_client)

    status = await w.health_check()
    assert status.healthy is False
    assert "down" in status.detail