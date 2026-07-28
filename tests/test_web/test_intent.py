# tests/test_web/test_intent.py
# TDD tests for web/intent.py — Intent dataclass + IntentClassifier.
# Spec: /home/morgan/文档/my/orchestrator-cc/2026-07-28-v2-intelligence-plan.md Task 1.1
import asyncio
import pytest
from web.intent import Intent, IntentClassifier


def test_intent_dataclass_creation():
    i = Intent(
        capability='code_generate',
        complexity=3,
        collaboration_mode='single',
        reasoning='User wants code.',
        confidence=0.9,
    )
    assert i.capability == 'code_generate'
    assert i.complexity == 3
    assert i.confidence == 0.9


def test_classifier_instantiation():
    c = IntentClassifier()
    assert c.model == 'qwen2.5:7b'
    assert c.base_url == 'http://localhost:11434'


@pytest.mark.asyncio
async def test_classify_returns_intent_for_simple_prompt(monkeypatch):
    """Mock Ollama and verify classifier returns parsed Intent."""
    c = IntentClassifier()

    async def fake_call_ollama(self, prompt, model):
        return '{"capability":"code_generate","complexity":2,"collaboration_mode":"single","reasoning":"simple code request","confidence":0.85}'

    monkeypatch.setattr(IntentClassifier, '_call_ollama', fake_call_ollama)
    intent = await c.classify('write a hello world script')
    assert intent.capability == 'code_generate'
    assert intent.complexity == 2
    assert intent.collaboration_mode == 'single'
    assert intent.confidence == 0.85


@pytest.mark.asyncio
async def test_classify_falls_back_on_ollama_failure(monkeypatch):
    """If Ollama fails, use keyword matching (existing _infer_capability logic)."""
    from web.intent import _keyword_fallback

    c = IntentClassifier()
    async def fake_call_ollama(self, prompt, model):
        raise ConnectionError('Ollama down')

    monkeypatch.setattr(IntentClassifier, '_call_ollama', fake_call_ollama)
    intent = await c.classify('对比 Redis 和 Memcached')
    assert intent.capability == 'reasoning'
    assert intent.complexity == 2  # default
    assert intent.collaboration_mode == 'single'  # default fallback
    assert intent.confidence == 0.5  # lower confidence for fallback


@pytest.mark.asyncio
async def test_classify_falls_back_on_invalid_json(monkeypatch):
    """If Ollama returns bad JSON, fall back to keyword matching."""
    c = IntentClassifier()
    async def fake_call_ollama(self, prompt, model):
        return 'not valid json {'

    monkeypatch.setattr(IntentClassifier, '_call_ollama', fake_call_ollama)
    intent = await c.classify('write a hello world script')
    assert intent.capability == 'code_generate'
    assert intent.confidence == 0.5  # lower confidence for fallback