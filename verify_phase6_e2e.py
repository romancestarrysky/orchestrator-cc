"""Phase 6 e2e verification — full parser → router → OpenFuguWorker chain.

Strategy:
- Parser LLM: qwen2.5:7b via Ollama (non-thinking, fast, follows JSON instructions)
- Executor for `multi_agent_orchestration` nodes: OpenFuguWorker @ :8088
- Other capability executors: HermesWorker as fallback

This bypasses the CLI to avoid ClaudeCodeWorker's recursive `claude` CLI call
and avoids Qwen3-based models' thinking-mode JSON-extraction problem.
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from workers.openfugu import OpenFuguWorker
from workers.conductor import ConductorWorker
from workers.hermes import HermesWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker
from workers.mimo_code import MimoCodeWorker
from workers.opencode import OpenCodeWorker
from workers.local_python import LocalPythonWorker
from workers.base import SubTask, WorkerResult
from parsing.task_parser import TaskParser, TaskParserError
from routing.capability_router import CapabilityRouter


USER_PROMPT = (
    "Decompose this into a multi-agent plan that uses multi_agent_orchestration: "
    "compare Redis vs Memcached for a session-cache use case. "
    "Make sure at least one step uses the multi_agent_orchestration capability."
)


async def main():
    print("=" * 70)
    print("Phase 6 e2e verification")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Part 1: parser — does qwen2.5:7b emit valid DAG with
    # `multi_agent_orchestration` capability?
    # ---------------------------------------------------------------
    print("\n[1/4] Parser test: feed natural language → expect DAG")
    print("-" * 70)

    parser_llm = LocalVllmQwenWorker(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
    )
    # 180s timeout: Ollama subprocess + TRINITY router can take 60-90s on first call
    parser = TaskParser(llm_worker=parser_llm, default_timeout_sec=180)

    try:
        dag = await parser.parse(USER_PROMPT)
    except TaskParserError as e:
        print(f"[FAIL] Parser failed: {e}", file=sys.stderr)
        return 1

    print(f"[OK] Parser returned DAG with {len(dag)} nodes:")
    for n in dag:
        deps_str = ", ".join(n.depends_on) if n.depends_on else "(root)"
        print(f"     - {n.task.id} [{n.task.capability_required}] depends_on: {deps_str}")

    has_mao = any(n.task.capability_required == "multi_agent_orchestration" for n in dag)
    has_wdg = any(n.task.capability_required == "workflow_dag_generation" for n in dag)
    print(f"\n[CHECK] DAG has multi_agent_orchestration node? {has_mao}")
    print(f"[CHECK] DAG has workflow_dag_generation node?    {has_wdg}")
    if not (has_mao or has_wdg):
        print("[FAIL] No multi_agent_orchestration or workflow_dag_generation node — "
              "Phase 6/7 not exercised", file=sys.stderr)
        return 2

    # ---------------------------------------------------------------
    # Part 2: router — does CapabilityRouter pick OpenFuguWorker
    # for multi_agent_orchestration?
    # ---------------------------------------------------------------
    print("\n[2/4] Router test: build router, route each node")
    print("-" * 70)

    router = CapabilityRouter([
        ConductorWorker(),
        OpenFuguWorker(),
        HermesWorker(),
        OpenCodeWorker(),
        MimoCodeWorker(),
        LocalPythonWorker(),
        LocalVllmQwenWorker(base_url="http://localhost:11434/v1", model="qwen2.5:7b"),
    ])

    routing_results = {}
    for n in dag:
        candidates = router.route_all(n.task)
        names = [w.name for w in candidates]
        routing_results[n.task.id] = names
        print(f"  {n.task.id:<30} [{n.task.capability_required:<25}] → {names}")

    mao_nodes = [n for n in dag if n.task.capability_required == "multi_agent_orchestration"]
    for n in mao_nodes:
        if "openfugu" not in routing_results[n.task.id]:
            print(f"[FAIL] multi_agent_orchestration node '{n.task.id}' "
                  f"routed to {routing_results[n.task.id]}, not OpenFuguWorker",
                  file=sys.stderr)
            return 3
    print(f"\n[OK] All {len(mao_nodes)} multi_agent_orchestration node(s) "
          f"route to OpenFuguWorker")

    wdg_nodes = [n for n in dag if n.task.capability_required == "workflow_dag_generation"]
    for n in wdg_nodes:
        if "conductor" not in routing_results[n.task.id]:
            print(f"[FAIL] workflow_dag_generation node '{n.task.id}' "
                  f"routed to {routing_results[n.task.id]}, not ConductorWorker",
                  file=sys.stderr)
            return 3
    print(f"[OK] All {len(wdg_nodes)} workflow_dag_generation node(s) "
          f"route to ConductorWorker")

    # ---------------------------------------------------------------
    # Part 3: executor — actually run the first Phase-6/7 node
    # (OpenFuguWorker for multi_agent_orchestration, ConductorWorker
    # for workflow_dag_generation; 400s timeout for Conductor's 3-5
    # step workflow)
    # ---------------------------------------------------------------
    print("\n[3/4] Executor test: run first Phase-6/7 node via its routed worker")
    print("-" * 70)

    # Pick the first phase-6/7 node (priority: workflow_dag_generation first
    # since Conductor is the newer Phase 7 addition)
    target = None
    for n in dag:
        if n.task.capability_required == "workflow_dag_generation":
            target = n; break
    if target is None:
        target = mao_nodes[0] if mao_nodes else None
    assert target is not None, "no Phase-6/7 node found"

    # Pick the right worker + timeout
    if target.task.capability_required == "workflow_dag_generation":
        worker = ConductorWorker()
        timeout = 400
    else:
        worker = OpenFuguWorker()
        timeout = 180

    from dataclasses import replace as dc_replace
    target_task = dc_replace(target.task, timeout_sec=timeout)
    print(f"Executing node '{target.task.id}' via {worker.name} (timeout {timeout}s)")
    print(f"Prompt: {target.task.prompt[:140]}...")

    result = await worker.execute(target_task)
    if not result.success:
        print(f"[FAIL] Execute failed: {result.error}", file=sys.stderr)
        print(f"  raw output: {result.output[:300]!r}")
        return 4

    print(f"[OK] Execute succeeded")
    print(f"     output length: {len(result.output)} chars")
    print(f"     metadata: {result.metadata}")
    print(f"     output preview:\n       {result.output[:300]!r}")
    if len(result.output) > 300:
        print(f"       ... (total {len(result.output)} chars)")

    # ---------------------------------------------------------------
    # Part 4: full DAG execution for Phase-6-relevant nodes only
    # (reasoning / multi_agent_orchestration). code_execute nodes are
    # skipped because LocalPythonWorker's sandbox expects pre-formed
    # Python scripts, not natural-language prompts — that's a separate
    # Phase-3+ concern unrelated to Phase 6 integration.
    # ---------------------------------------------------------------
    print("\n[4/4] Full DAG execution: run Phase-6-relevant nodes end-to-end")
    print("-" * 70)

    PHASE6_CAPS = {"reasoning", "multi_agent_orchestration", "workflow_dag_generation", "general"}
    relevant_nodes = [n for n in dag if n.task.capability_required in PHASE6_CAPS]
    print(f"  (filtering to {len(relevant_nodes)}/{len(dag)} nodes: "
          f"{sorted(PHASE6_CAPS)})")

    results: dict[str, WorkerResult] = {}
    completed: set[str] = set()
    # Track nodes we skipped because their deps include code_execute
    skipped: set[str] = set()
    failed = False

    for node in relevant_nodes:
        # If any dep wasn't completed (e.g. a code_execute node), skip this
        missing = [d for d in node.depends_on if d not in completed and d not in skipped]
        if missing:
            skipped.add(node.task.id)
            print(f"  ⊘ {node.task.id:<30} (deps {missing} not runnable, skipping)")
            continue

        candidates = router.route_all(node.task)
        if not candidates:
            print(f"[FAIL] No worker for {node.task.id} "
                  f"[{node.task.capability_required}]", file=sys.stderr)
            failed = True
            break

        for worker in candidates:
            print(f"  → {node.task.id:<30} via {worker.name:<22} ...", flush=True)
            # 400s per-node timeout — Conductor (workflow_dag_generation) is
            # the bottleneck (3-5 step workflow = 3-5 ollama calls).
            long_task = dc_replace(node.task, timeout_sec=400)
            r = await worker.execute(long_task)
            if r.success:
                results[node.task.id] = r
                completed.add(node.task.id)
                print(f"    OK ({len(r.output)} chars)")
                break
            else:
                print(f"    FAIL: {r.error[:100]}")
        else:
            print(f"[FAIL] All workers failed for {node.task.id}", file=sys.stderr)
            failed = True
            break

    if failed:
        return 5

    print(f"\n[OK] {len(results)} Phase-6-relevant DAG nodes executed successfully "
          f"({len(skipped)} skipped due to non-Phase-6 deps)")
    if results:
        last = list(results.keys())[-1]
        final = results[last].output
        print(f"     final result from '{last}':")
        print(f"     {final[:400]!r}{'...' if len(final) > 400 else ''}")

    print("\n" + "=" * 70)
    print("ALL PHASE 6 CHECKS PASSED ✓")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))