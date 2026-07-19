"""Tests for the LLM-based TaskParser."""
import json
from unittest.mock import AsyncMock

import pytest

from entrypoints.dag import DAGNode
from parsing.task_parser import TaskParser, TaskParserError
from workers.base import HealthStatus, SubTask, WorkerResult
from workers.local_vllm_qwen import LocalVllmQwenWorker


def make_stub_llm(responses: list[str]):
    """Build a stub LLM Worker that returns given responses in order."""
    stub = AsyncMock()
    stub.name = "stub_llm"
    stub.capabilities = {"reasoning"}

    async def execute(task):
        if not responses:
            return WorkerResult(success=False, output="", error="no more responses")
        return WorkerResult(success=True, output=responses.pop(0))

    async def health_check():
        return HealthStatus(healthy=True)

    stub.execute = execute
    stub.health_check = health_check
    return stub


async def test_parse_simple_dag():
    """LLM returns JSON, parser builds DAGNodes."""
    llm_json = json.dumps({
        "nodes": [
            {"id": "step1", "capability_required": "code_execute",
             "prompt": "Read the file", "depends_on": []},
            {"id": "step2", "capability_required": "reasoning",
             "prompt": "Summarize ${step1.output}", "depends_on": ["step1"]},
        ]
    })
    parser = TaskParser(make_stub_llm([llm_json]))
    nodes = await parser.parse("Read file and summarize")

    assert len(nodes) == 2
    assert nodes[0].task.id == "step1"
    assert nodes[0].task.capability_required == "code_execute"
    assert nodes[0].depends_on == []
    assert nodes[1].depends_on == ["step1"]


async def test_parse_json_wrapped_in_markdown():
    """LLM returns JSON wrapped in ```json ... ```."""
    wrapped = "Here's the plan:\n\n```json\n" + json.dumps({
        "nodes": [
            {"id": "a", "capability_required": "reasoning",
             "prompt": "think", "depends_on": []},
        ]
    }) + "\n```\n"
    parser = TaskParser(make_stub_llm([wrapped]))
    nodes = await parser.parse("think about things")
    assert len(nodes) == 1
    assert nodes[0].task.id == "a"


async def test_parse_json_with_surrounding_text():
    """LLM returns JSON with surrounding prose."""
    text = "Sure! Here's the DAG:\n\n" + json.dumps({
        "nodes": [
            {"id": "x", "capability_required": "code_execute",
             "prompt": "run", "depends_on": []},
        ]
    }) + "\n\nLet me know if you need changes."
    parser = TaskParser(make_stub_llm([text]))
    nodes = await parser.parse("do x")
    assert len(nodes) == 1


async def test_parse_empty_prompt_raises():
    """Empty user prompt should raise."""
    parser = TaskParser(make_stub_llm([]))
    with pytest.raises(TaskParserError, match="empty"):
        await parser.parse("")


async def test_parse_llm_failure_raises():
    """LLM call fails -> raise."""
    stub = AsyncMock()
    stub.name = "stub"
    stub.capabilities = {"reasoning"}

    async def execute(task):
        return WorkerResult(success=False, output="", error="http error")

    async def health_check():
        return HealthStatus(healthy=True)

    stub.execute = execute
    stub.health_check = health_check

    parser = TaskParser(stub)
    with pytest.raises(TaskParserError, match="LLM call failed"):
        await parser.parse("do thing")


async def test_parse_invalid_json_raises():
    """LLM returns non-JSON -> raise."""
    parser = TaskParser(make_stub_llm(["this is not json at all"]))
    with pytest.raises(TaskParserError, match="no JSON"):
        await parser.parse("anything")


async def test_parse_missing_nodes_field_raises():
    """LLM returns JSON without 'nodes' -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({"other": "field"})]))
    with pytest.raises(TaskParserError, match="nodes"):
        await parser.parse("anything")


async def test_parse_empty_nodes_raises():
    """LLM returns nodes: [] -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({"nodes": []})]))
    with pytest.raises(TaskParserError, match="empty"):
        await parser.parse("anything")


async def test_parse_unknown_capability_raises():
    """LLM uses capability not in VALID_CAPABILITIES -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({
        "nodes": [{"id": "x", "capability_required": "fly_to_moon",
                   "prompt": "do it", "depends_on": []}]
    })]))
    with pytest.raises(TaskParserError, match="unknown capability"):
        await parser.parse("anything")


async def test_parse_node_missing_field_raises():
    """Node without 'prompt' -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({
        "nodes": [{"id": "x", "capability_required": "reasoning",
                   "depends_on": []}]  # no prompt
    })]))
    with pytest.raises(TaskParserError, match="missing field"):
        await parser.parse("anything")


async def test_parse_cycle_detection():
    """DAG with cycle -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({
        "nodes": [
            {"id": "a", "capability_required": "reasoning",
             "prompt": "a", "depends_on": ["b"]},
            {"id": "b", "capability_required": "reasoning",
             "prompt": "b", "depends_on": ["a"]},
        ]
    })]))
    with pytest.raises(TaskParserError, match="cycle"):
        await parser.parse("anything")


async def test_parse_unknown_dependency_raises():
    """Node depends on non-existent node -> raise."""
    parser = TaskParser(make_stub_llm([json.dumps({
        "nodes": [
            {"id": "a", "capability_required": "reasoning",
             "prompt": "a", "depends_on": ["nonexistent"]},
        ]
    })]))
    with pytest.raises(TaskParserError, match="unknown dependency"):
        await parser.parse("anything")


async def test_parse_diamond_dag():
    """DAG with diamond shape (a -> b, a -> c, b+c -> d)."""
    parser = TaskParser(make_stub_llm([json.dumps({
        "nodes": [
            {"id": "a", "capability_required": "code_execute",
             "prompt": "step a", "depends_on": []},
            {"id": "b", "capability_required": "reasoning",
             "prompt": "step b uses ${a.output}", "depends_on": ["a"]},
            {"id": "c", "capability_required": "reasoning",
             "prompt": "step c uses ${a.output}", "depends_on": ["a"]},
            {"id": "d", "capability_required": "reasoning",
             "prompt": "combine ${b.output} and ${c.output}",
             "depends_on": ["b", "c"]},
        ]
    })]))
    nodes = await parser.parse("complex task")
    assert len(nodes) == 4
    assert set(n.task.id for n in nodes) == {"a", "b", "c", "d"}
    d_node = next(n for n in nodes if n.task.id == "d")
    assert set(d_node.depends_on) == {"b", "c"}


async def test_parser_uses_real_local_vllm_qwen_worker_protocol():
    """LocalVllmQwenWorker should be a valid Worker for TaskParser."""
    w = LocalVllmQwenWorker()
    parser = TaskParser(w)
    # No actual call; just verify wiring
    assert parser.llm_worker is w