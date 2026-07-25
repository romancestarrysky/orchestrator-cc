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
    with pytest.raises(TaskParserError, match="http error"):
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
    assert parser.primary_worker is w


async def test_parser_falls_back_to_next_worker_on_failure():
    """When first LLM worker fails, parser should try the next one."""
    good_llm_json = json.dumps({
        "nodes": [
            {"id": "x", "capability_required": "reasoning",
             "prompt": "do it", "depends_on": []},
        ]
    })

    # First worker always fails
    failing = AsyncMock()
    failing.name = "failing"
    failing.capabilities = {"reasoning"}

    async def fail_execute(task):
        return WorkerResult(success=False, output="", error="connection refused")

    async def ok_health():
        return HealthStatus(healthy=True)

    failing.execute = fail_execute
    failing.health_check = ok_health

    # Second worker succeeds
    succeeding = AsyncMock()
    succeeding.name = "succeeding"
    succeeding.capabilities = {"reasoning"}
    call_count = {"n": 0}

    async def succeed_execute(task):
        call_count["n"] += 1
        return WorkerResult(success=True, output=good_llm_json)

    async def ok_health2():
        return HealthStatus(healthy=True)

    succeeding.execute = succeed_execute
    succeeding.health_check = ok_health2

    parser = TaskParser(llm_workers=[failing, succeeding])
    nodes = await parser.parse("anything")
    assert len(nodes) == 1
    assert nodes[0].task.id == "x"
    assert call_count["n"] == 1  # second worker was called once


async def test_parser_falls_back_to_third_worker():
    """When first two fail, parser should try the third."""
    good_llm_json = json.dumps({
        "nodes": [
            {"id": "y", "capability_required": "reasoning",
             "prompt": "do it", "depends_on": []},
        ]
    })

    def make_failing_worker(name):
        w = AsyncMock()
        w.name = name
        w.capabilities = {"reasoning"}

        async def fail_execute(task):
            return WorkerResult(success=False, output="", error=f"{name} down")

        async def ok_health():
            return HealthStatus(healthy=True)

        w.execute = fail_execute
        w.health_check = ok_health
        return w

    def make_succeeding_worker(name):
        w = AsyncMock()
        w.name = name
        w.capabilities = {"reasoning"}

        async def ok_execute(task):
            return WorkerResult(success=True, output=good_llm_json)

        async def ok_health():
            return HealthStatus(healthy=True)

        w.execute = ok_execute
        w.health_check = ok_health
        return w

    parser = TaskParser(llm_workers=[
        make_failing_worker("first"),
        make_failing_worker("second"),
        make_succeeding_worker("third"),
    ])
    nodes = await parser.parse("anything")
    assert len(nodes) == 1
    assert nodes[0].task.id == "y"


async def test_parser_all_workers_fail_raises():
    """When all LLM workers fail, parser raises with details."""
    def make_failing(name):
        w = AsyncMock()
        w.name = name
        w.capabilities = {"reasoning"}

        async def fail_exe(task):
            return WorkerResult(success=False, output="", error=f"{name} down")

        async def ok_health():
            return HealthStatus(healthy=True)

        w.execute = fail_exe
        w.health_check = ok_health
        return w

    parser = TaskParser(llm_workers=[
        make_failing("a"),
        make_failing("b"),
    ])
    with pytest.raises(TaskParserError, match="all LLM workers failed"):
        await parser.parse("anything")


async def test_parser_requires_llm_worker():
    """TaskParser with no worker should raise ValueError on construction."""
    with pytest.raises(ValueError, match="must provide"):
        TaskParser()


async def test_parser_backward_compat_single_worker():
    """TaskParser(llm_worker=X) still works (Phase 1 API)."""
    good_llm_json = json.dumps({
        "nodes": [
            {"id": "z", "capability_required": "reasoning",
             "prompt": "do it", "depends_on": []},
        ]
    })
    llm = make_stub_llm([good_llm_json])
    parser = TaskParser(llm)  # single worker, no list
    assert len(parser.llm_workers) == 1
    assert parser.primary_worker is llm
    nodes = await parser.parse("anything")
    assert len(nodes) == 1


def test_multi_agent_orchestration_in_valid_capabilities():
    """VALID_CAPABILITIES must include 'multi_agent_orchestration' (Phase 6+).

    Otherwise OpenFuguWorker (which advertises this capability) is unreachable
    from natural language via the LLM parser, even though build_router()
    registers it. Locked-in here so a future cleanup of VALID_CAPABILITIES
    doesn't silently drop OpenFugu routing.
    """
    from parsing.task_parser import VALID_CAPABILITIES
    assert "multi_agent_orchestration" in VALID_CAPABILITIES


async def test_parse_multi_agent_orchestration_capability_accepted():
    """LLM-returned node with multi_agent_orchestration is accepted (no error)."""
    llm_json = json.dumps({
        "nodes": [
            {"id": "plan_step",
             "capability_required": "multi_agent_orchestration",
             "prompt": "Decompose this into a multi-agent plan",
             "depends_on": []},
        ]
    })
    parser = TaskParser(make_stub_llm([llm_json]))
    nodes = await parser.parse("any prompt")
    assert len(nodes) == 1
    assert nodes[0].task.capability_required == "multi_agent_orchestration"


def test_workflow_dag_generation_in_valid_capabilities():
    """VALID_CAPABILITIES must include 'workflow_dag_generation' (Phase 7).

    Otherwise ConductorWorker (which advertises this capability) is unreachable
    from natural language via the LLM parser, even though build_router()
    registers it. Locked-in here so a future cleanup of VALID_CAPABILITIES
    doesn't silently drop Conductor routing.
    """
    from parsing.task_parser import VALID_CAPABILITIES
    assert "workflow_dag_generation" in VALID_CAPABILITIES


async def test_parse_workflow_dag_generation_capability_accepted():
    """LLM-returned node with workflow_dag_generation is accepted (no error)."""
    llm_json = json.dumps({
        "nodes": [
            {"id": "build_workflow",
             "capability_required": "workflow_dag_generation",
             "prompt": "Build a multi-step plan with dependencies",
             "depends_on": []},
        ]
    })
    parser = TaskParser(make_stub_llm([llm_json]))
    nodes = await parser.parse("any prompt")
    assert len(nodes) == 1
    assert nodes[0].task.capability_required == "workflow_dag_generation"