"""Task Parser: decompose natural language tasks into DAGs via local LLM.

Uses the local vLLM Qwen model to take a user's natural-language task and
break it into a DAG of subtasks with capabilities, prompts, and dependencies.

Output is a list of DAGNode ready for the existing executor.
"""
import json
import re

from entrypoints.dag import DAGNode
from workers.base import SubTask

DAG_SYSTEM_PROMPT = """You are a task decomposition assistant. Given a natural language task, decompose it into a DAG (directed acyclic graph) of subtasks.

Each subtask:
- id: short snake_case identifier
- capability_required: one of [code_generate, code_execute, reasoning, long_context, general, multi_agent_orchestration, workflow_dag_generation]
- prompt: clear instruction for the worker. Can reference upstream nodes via ${node_id.output}
- depends_on: list of upstream node ids this depends on (empty for first nodes)

Capability guide:
- code_generate: ask LLM to WRITE code, scripts, files
- code_execute: actually RUN code (subprocess Python, real execution)
- reasoning: think, analyze, format text, generate reports
- long_context: handle large documents
- general: fallback for ambiguous cases
- multi_agent_orchestration: route to OpenFugu (a meta-orchestrator that internally coordinates a worker pool); pick this for tasks that benefit from internal multi-step agent dispatch rather than a single LLM completion (e.g. "decompose into a multi-agent plan")
- workflow_dag_generation: route to OpenFugu-Ultra Conductor (a single LLM call emits a 3-list workflow — model_id / subtasks / access_list — which is then executed as a DAG with explicit per-step visibility); pick this for tasks that need planning-then-execution flow with explicit dependency structure (e.g. "build a multi-step plan with dependencies")

Output ONLY valid JSON in this exact format:
{"nodes": [{"id": "...", "capability_required": "...", "prompt": "...", "depends_on": [...]}]}

Example:

Task: "Read /tmp/data.csv and create a Markdown report of column statistics"

Output:
{"nodes": [
  {"id": "read_csv", "capability_required": "code_execute", "prompt": "Read /tmp/data.csv and print its column names and row count", "depends_on": []},
  {"id": "compute_stats", "capability_required": "code_execute", "prompt": "Compute mean of each numeric column using ${read_csv.output} as context", "depends_on": ["read_csv"]},
  {"id": "format_report", "capability_required": "reasoning", "prompt": "Create a clean Markdown report from the following stats: ${compute_stats.output}", "depends_on": ["compute_stats"]}
]}
"""

VALID_CAPABILITIES = frozenset({
    "code_generate",
    "code_execute",
    "reasoning",
    "long_context",
    "general",
    # Phase 6+: routes to OpenFuguWorker (multi-agent orchestrator as a
    # single model). Use when a task benefits from internal worker-pool
    # routing rather than a direct LLM completion.
    "multi_agent_orchestration",
    # Phase 7: routes to ConductorWorker (OpenFugu-Ultra Conductor that
    # generates and executes a 3-list workflow DAG in one shot, with explicit
    # per-step visibility). Use for tasks that need planning-then-execution
    # flow with explicit dependency structure.
    "workflow_dag_generation",
})


class TaskParserError(Exception):
    """Raised when task parsing fails."""


class TaskParser:
    """Decomposes natural-language tasks into DAGs using a local LLM.

    Supports fallback: if multiple LLM workers are provided, tries them in
    order until one succeeds. Single-worker use also works (backward compat).
    """

    def __init__(self, llm_worker=None, default_timeout_sec: int = 60, llm_workers: list | None = None):
        """Either llm_worker (single) or llm_workers (list, tried in order) is required.

        Single-worker: parser uses one LLM, no fallback.
        Multi-worker: parser tries each in order; first success wins.
        """
        if llm_worker is None and llm_workers is None:
            raise ValueError("must provide llm_worker or llm_workers")
        if llm_worker is not None:
            self.llm_workers: list = [llm_worker]
        else:
            self.llm_workers = list(llm_workers)
        self.default_timeout_sec = default_timeout_sec

    @property
    def primary_worker(self):
        """Backward compat: return the first LLM worker (primary)."""
        return self.llm_workers[0]

    async def parse(self, user_prompt: str, timeout_sec: int | None = None) -> list[DAGNode]:
        """Parse user prompt into list of DAGNodes.

        Tries each LLM worker in order (fallback). Raises TaskParserError if
        all fail or if response is invalid JSON / has cycle / etc.
        """
        if not user_prompt or not user_prompt.strip():
            raise TaskParserError("empty user prompt")

        meta_prompt = (
            f"{DAG_SYSTEM_PROMPT}\n\n"
            f"Task: \"{user_prompt.strip()}\"\n\n"
            f"Output:"
        )
        last_error: str | None = None
        llm_output: str | None = None
        for worker in self.llm_workers:
            result = await worker.execute(SubTask(
                id="parse_dag",
                capability_required="reasoning",
                prompt=meta_prompt,
                timeout_sec=timeout_sec or self.default_timeout_sec,
            ))
            if result.success:
                llm_output = result.output
                break
            last_error = result.error

        if llm_output is None:
            raise TaskParserError(
                f"all LLM workers failed ({len(self.llm_workers)} tried); "
                f"last error: {last_error}"
            )

        dag_json = self._extract_json(result.output)
        try:
            dag_data = json.loads(dag_json)
        except json.JSONDecodeError as e:
            raise TaskParserError(f"invalid JSON from LLM: {e}; raw: {dag_json[:200]}")

        if not isinstance(dag_data, dict) or "nodes" not in dag_data:
            raise TaskParserError(f"LLM response missing 'nodes' field: {dag_data}")

        raw_nodes = dag_data["nodes"]
        if not isinstance(raw_nodes, list):
            raise TaskParserError(f"'nodes' must be a list, got {type(raw_nodes).__name__}")

        if len(raw_nodes) == 0:
            raise TaskParserError("LLM returned empty nodes list")

        nodes = [self._build_node(n, i) for i, n in enumerate(raw_nodes)]
        self._check_dag(nodes)
        return nodes

    def _extract_json(self, text: str) -> str:
        """Extract JSON object from LLM response (may be wrapped in markdown)."""
        text = text.strip()

        # Try direct parse first
        if text.startswith("{"):
            return text

        # Try markdown code block
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            return match.group(1)

        # Last resort: first { to last }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start:end + 1]

        raise TaskParserError(f"no JSON found in LLM response: {text[:200]!r}")

    def _build_node(self, n: dict, idx: int) -> DAGNode:
        """Validate and convert a single node dict to DAGNode."""
        if not isinstance(n, dict):
            raise TaskParserError(f"node[{idx}] is not a dict: {n!r}")

        for field in ("id", "capability_required", "prompt"):
            if field not in n:
                raise TaskParserError(f"node[{idx}] missing field: {field}")

        node_id = str(n["id"]).strip()
        if not node_id:
            raise TaskParserError(f"node[{idx}] has empty id")

        capability = str(n["capability_required"]).strip()
        if capability not in VALID_CAPABILITIES:
            raise TaskParserError(
                f"node[{idx}] has unknown capability: {capability!r} "
                f"(valid: {sorted(VALID_CAPABILITIES)})"
            )

        prompt = str(n["prompt"]).strip()
        if not prompt:
            raise TaskParserError(f"node[{node_id}] has empty prompt")

        depends_on = n.get("depends_on", [])
        if not isinstance(depends_on, list):
            raise TaskParserError(f"node[{node_id}] 'depends_on' must be a list")

        return DAGNode(
            task=SubTask(
                id=node_id,
                capability_required=capability,
                prompt=prompt,
                timeout_sec=self.default_timeout_sec,
            ),
            depends_on=[str(d) for d in depends_on],
        )

    def _check_dag(self, nodes: list[DAGNode]) -> None:
        """Validate DAG: no cycles, no unknown deps, all nodes reachable."""
        id_to_node = {n.task.id: n for n in nodes}
        visited: set[str] = set()
        path: set[str] = set()

        def dfs(nid: str) -> None:
            if nid in path:
                cycle = " -> ".join(sorted(path - {nid}) + [nid])
                raise TaskParserError(f"cycle detected in DAG: {cycle}")
            if nid in visited:
                return
            if nid not in id_to_node:
                raise TaskParserError(f"node references unknown dependency: {nid!r}")
            path.add(nid)
            for dep in id_to_node[nid].depends_on:
                dfs(dep)
            path.remove(nid)
            visited.add(nid)

        for n in nodes:
            dfs(n.task.id)