"""CLI entry point for the Orchestrator.

Phase 2 default: parses natural-language tasks into DAGs via local LLM (Qwen).
Phase 1 fallback: --hardcoded flag uses pre-built CSV_REPORT_DAG.
Phase 4: persistent history of every run in ~/.orchestrator/history.db.

Usage:
    # Run a new task
    python -m entrypoints.cli run "Read /tmp/sample.csv and create a Markdown report"
    python -m entrypoints.cli run --hardcoded --max-retries 2

    # History commands
    python -m entrypoints.cli list                    # recent runs
    python -m entrypoints.cli show <run_id>           # run details
    python -m entrypoints.cli re-run <run_id>         # re-run with same prompt
    python -m entrypoints.cli prune --older-than 30   # clean up old runs
"""
import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from entrypoints.dag import DAGNode
from history import HistoryStore, NodeRecord, RunRecord
from parsing.task_parser import TaskParser, TaskParserError
from routing.capability_router import CapabilityRouter
from web.events import OrchestratorEvent
from workers.base import SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.conductor import ConductorWorker
from workers.hermes import HermesWorker
from workers.local_python import LocalPythonWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker
from workers.mimo_code import MimoCodeWorker
from workers.openclaw import OpenClawWorker
from workers.opencode import OpenCodeWorker
from workers.openfugu import OpenFuguWorker


def _emit_or_print(
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None,
    event: OrchestratorEvent,
    print_msg: str | None = None,
) -> None:
    """If on_event is provided, schedule it as a task; otherwise print the message.

    When on_event is None, behavior is byte-identical to a plain print.
    When on_event is set, the callback fires as a background task AND the
    message is still printed (so the CLI path stays unchanged).
    """
    if on_event is not None:
        asyncio.create_task(on_event(event))
    if print_msg is not None:
        print(print_msg, flush=True)


CSV_REPORT_DAG: list[DAGNode] = [
    DAGNode(
        task=SubTask(
            id="write_script",
            capability_required="code_generate",
            prompt=(
                "Write a Python script that:\n"
                "1. Reads /tmp/sample.csv using csv.DictReader\n"
                "2. Computes mean of each numeric column\n"
                "3. Prints the results to stdout (one metric per line, format: 'mean_<col>: <value>')\n"
                "Return ONLY the script content, no markdown fences, no commentary."
            ),
            timeout_sec=60,
        ),
        depends_on=[],
    ),
    DAGNode(
        task=SubTask(
            id="execute_script",
            capability_required="code_execute",
            prompt=(
                "Execute the following Python script and return its stdout verbatim:\n\n"
                "<script>\n${write_script.output}\n</script>\n"
            ),
            timeout_sec=30,
        ),
        depends_on=["write_script"],
    ),
    DAGNode(
        task=SubTask(
            id="format_report",
            capability_required="reasoning",
            prompt=(
                "Given the following CSV statistics, produce a clean Markdown report "
                "with a heading, a table of means, and a one-paragraph summary:\n\n"
                "${execute_script.output}"
            ),
            timeout_sec=60,
        ),
        depends_on=["execute_script"],
    ),
]


def build_router() -> CapabilityRouter:
    # Worker priority (Phase 8 — OpenClawWorker now first-class):
    #  1. ClaudeCodeWorker (gold standard for reasoning/code_generate)
    #  2. OpenClawWorker (NEW: long_context 0.95, reasoning 0.85 — strong
    #     secondary for cross-domain reasoning + document summarization)
    #  3. ConductorWorker (workflow_dag_generation — sole match for that cap)
    #  4. OpenFuguWorker (TRINITY multi-agent orchestrator)
    #  5. HermesWorker, OpenCodeWorker, MimoCodeWorker (other CLI fallbacks)
    #  6. LocalPythonWorker (code_execute sandbox)
    #  7. LocalVllmQwenWorker (last-resort local reasoning LLM)
    #
    # Conductor has workflow_dag_generation that no other worker serves, so
    # it is the SOLE match for that capability (CapabilityRouter.route_all
    # returns all matches; only Conductor will appear).
    return CapabilityRouter([
        ClaudeCodeWorker(),
        OpenClawWorker(),
        ConductorWorker(),
        OpenFuguWorker(),
        HermesWorker(),
        OpenCodeWorker(),
        MimoCodeWorker(),
        LocalPythonWorker(),
        LocalVllmQwenWorker(),
    ])


def build_task_parser(router: CapabilityRouter) -> TaskParser:
    """Build TaskParser with fallback across all reasoning-capable Workers.

    Tries each reasoning-capable Worker in priority order (Claude, OpenCode,
    Mimo, then vLLM). If one fails (e.g., vLLM down), parser auto-falls back
    to the next.
    """
    reasoning_workers = [w for w in router.workers if "reasoning" in w.capabilities]
    if not reasoning_workers:
        raise RuntimeError("no Worker with 'reasoning' capability available for TaskParser")
    return TaskParser(llm_workers=reasoning_workers)


def interpolate_context(template: str, results: dict[str, WorkerResult]) -> str:
    """Replace ${node_id.output} placeholders with prior results."""
    out = template
    for node_id, result in results.items():
        out = out.replace(f"${{{node_id}.output}}", result.output)
    return out


class NodeExecutionError(Exception):
    """Raised when a DAG node fails all retry attempts."""


@dataclass
class NodeExecution:
    """Result of executing a single DAG node, including timing & worker info.

    Convenience properties (.success, .output) provide backward-compat
    with code that treated execute_node_with_retry's return value as a WorkerResult.
    """
    result: WorkerResult
    attempts: int
    worker_used: str | None
    duration_sec: float

    @property
    def success(self) -> bool:
        return self.result.success

    @property
    def output(self) -> str:
        return self.result.output

    @property
    def error(self) -> str | None:
        return self.result.error


async def execute_node_with_retry(
    node: DAGNode,
    results: dict[str, WorkerResult],
    router: CapabilityRouter,
    max_retries: int = 2,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
    run_id: str | None = None,
) -> NodeExecution:
    """Execute a single DAG node with worker fallback + retry-with-feedback.

    Returns a NodeExecution with timing/attempt info for history persistence.
    Raises NodeExecutionError if all attempts fail.

    Phase 3 retry behavior:
    - Try each matching Worker in priority order (worker fallback)
    - If all Workers fail, retry the whole node with the error appended
      to the prompt (gives the LLM a chance to self-correct)
    - After max_retries+1 total attempts, raise NodeExecutionError
    """
    interpolated_prompt = interpolate_context(node.task.prompt, results)
    last_error: str | None = None
    total_attempts = 0
    t_node_start = time.time()
    effective_run_id = run_id or "cli"

    # Check candidates up-front; NoCapabilityError should propagate immediately.
    candidates = router.route_all(node.task)
    if not candidates:
        router.route(node.task)  # raises NoCapabilityError

    print(f"[Executor] DAG node '{node.task.id}' (capability={node.task.capability_required})", flush=True)

    last_worker: str | None = None
    last_result: WorkerResult | None = None

    for attempt in range(max_retries + 1):
        if attempt == 0:
            prompt = interpolated_prompt
        else:
            prompt = (
                f"{interpolated_prompt}\n\n"
                f"--- Retry {attempt}/{max_retries} ---\n"
                f"Your previous attempt failed with this error:\n"
                f"```\n{last_error or 'unknown error'}\n```\n"
                f"Please fix the issue and try again."
            )
            print(f"[Executor] Retry {attempt}/{max_retries} for '{node.task.id}'", flush=True)
            if on_event is not None:
                _emit_or_print(
                    on_event,
                    OrchestratorEvent.now(
                        "node.retry",
                        effective_run_id,
                        {
                            "node_id": node.task.id,
                            "capability": node.task.capability_required,
                            "attempt": attempt,
                            "max_retries": max_retries,
                            "error": last_error,
                        },
                    ),
                )

        from dataclasses import replace as dc_replace
        task = dc_replace(node.task, prompt=prompt)
        candidates = router.route_all(task)

        for worker in candidates:
            total_attempts += 1
            print(f"[Router]   → {worker.name} (attempt {total_attempts})", flush=True)
            if on_event is not None:
                _emit_or_print(
                    on_event,
                    OrchestratorEvent.now(
                        "node.started",
                        effective_run_id,
                        {
                            "node_id": node.task.id,
                            "capability": node.task.capability_required,
                            "worker": worker.name,
                            "attempt": total_attempts,
                        },
                    ),
                )

            t0 = time.time()
            result = await worker.execute(task)
            elapsed = time.time() - t0

            if result.success:
                print(f"[OK]       {node.task.id} done in {elapsed:.1f}s "
                      f"({len(result.output)} chars)", flush=True)
                if on_event is not None:
                    _emit_or_print(
                        on_event,
                        OrchestratorEvent.now(
                            "node.completed",
                            effective_run_id,
                            {
                                "node_id": node.task.id,
                                "capability": node.task.capability_required,
                                "worker": worker.name,
                                "attempt": total_attempts,
                                "duration_sec": elapsed,
                                "output_chars": len(result.output),
                            },
                        ),
                    )
                return NodeExecution(
                    result=result,
                    attempts=total_attempts,
                    worker_used=worker.name,
                    duration_sec=time.time() - t_node_start,
                )

            print(f"[FAIL]     {worker.name} failed: {result.error}", flush=True)
            if on_event is not None:
                _emit_or_print(
                    on_event,
                    OrchestratorEvent.now(
                        "node.failed",
                        effective_run_id,
                        {
                            "node_id": node.task.id,
                            "capability": node.task.capability_required,
                            "worker": worker.name,
                            "attempt": total_attempts,
                            "error": result.error,
                        },
                    ),
                )
            last_error = result.error
            last_worker = worker.name
            last_result = result

    # All retries exhausted — return a failed NodeExecution for history tracking
    # (caller decides whether to raise or save and continue)
    return NodeExecution(
        result=WorkerResult(
            success=False,
            output=last_result.output if last_result else "",
            error=last_error or "all attempts failed",
        ),
        attempts=total_attempts,
        worker_used=last_worker,
        duration_sec=time.time() - t_node_start,
    )


async def run_dag(
    dag: list[DAGNode],
    router: CapabilityRouter,
    max_retries: int = 2,
    history: HistoryStore | None = None,
    run_id: str | None = None,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
) -> dict[str, WorkerResult]:
    """Execute nodes in dependency order with fallback + retry on failure.

    Phase 2: tries each matching Worker in priority order before giving up.
    Phase 3: also retries the whole node with error feedback (LLM can self-correct).
    Phase 4: if history + run_id provided, saves each node to history DB.

    Raises NodeExecutionError on failure (caller should sys.exit).
    """
    results: dict[str, WorkerResult] = {}
    completed: set[str] = set()

    for node in dag:
        # Wait for dependencies
        for dep in node.depends_on:
            assert dep in completed, f"Dependency {dep} not completed before {node.task.id}"

        execution = await execute_node_with_retry(
            node, results, router, max_retries,
            on_event=on_event, run_id=run_id,
        )

        # Save to history if available
        if history and run_id:
            history.save_node(NodeRecord(
                run_id=run_id,
                node_id=node.task.id,
                capability=node.task.capability_required,
                status="completed" if execution.success else "failed",
                attempts=execution.attempts,
                worker_used=execution.worker_used,
                duration_sec=execution.duration_sec,
                error=execution.error,
                output=execution.result.output if execution.success else None,
                artifacts_json=json.dumps(execution.result.artifacts) if execution.result.artifacts else None,
                metadata_json=json.dumps(execution.result.metadata) if execution.result.metadata else None,
            ))

        if not execution.success:
            print(f"[ERROR]    {node.task.id} failed after {execution.attempts} attempts: "
                  f"{execution.error}", file=sys.stderr, flush=True)
            raise NodeExecutionError(
                f"node '{node.task.id}' failed: {execution.error}"
            )

        results[node.task.id] = execution.result
        completed.add(node.task.id)

    return results


def write_output(prompt: str, results: dict[str, WorkerResult]) -> Path:
    """Write final outputs to outputs/<timestamp>/."""
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = Path("outputs") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "prompt.txt").write_text(prompt)
    for node_id, result in results.items():
        (out_dir / f"{node_id}.txt").write_text(result.output)

    # Final report = the last node's output
    final_node_id = list(results.keys())[-1]
    (out_dir / "report.md").write_text(results[final_node_id].output)

    return out_dir


async def amain_run(
    prompt: str,
    use_hardcoded: bool,
    max_retries: int,
    save_history: bool = True,
    on_event: Callable[[OrchestratorEvent], Awaitable[None]] | None = None,
    run_id: str | None = None,
) -> int:
    """Run a single orchestrator task. Returns exit code.

    `prompt` is the natural-language task (or hardcoded label).
    `use_hardcoded` skips the LLM parser.
    `max_retries` is per-node retry budget.
    `save_history` toggles DB persistence (default on).
    `on_event` is an optional async callback that receives OrchestratorEvent
    events during the run. When None (default), behavior is byte-identical
    to the pre-callback CLI (every print still happens).
    `run_id` is an optional pre-generated run id. When provided and
    save_history is True, this id is used instead of generating a new one
    (used by the Web UI to coordinate event-bus subscriptions).
    """
    router = build_router()
    history = HistoryStore() if save_history else None
    if run_id is None and history is not None:
        run_id = history.new_run_id()
    # Synthetic id when no history (so events still have a stable run_id).
    effective_run_id = run_id or "cli"
    t_start = time.time()

    if on_event is not None:
        _emit_or_print(
            on_event,
            OrchestratorEvent.now(
                "run.started",
                effective_run_id,
                {
                    "prompt": prompt,
                    "use_hardcoded": use_hardcoded,
                    "max_retries": max_retries,
                },
            ),
        )

    if use_hardcoded:
        dag = CSV_REPORT_DAG
        print(f"[Task Parser] Using hardcoded DAG ({len(dag)} nodes)", flush=True)
        if on_event is not None:
            _emit_or_print(
                on_event,
                OrchestratorEvent.now(
                    "parser.completed",
                    effective_run_id,
                    {"dag": [{
                        "id": n.task.id,
                        "capability": n.task.capability_required,
                        "depends_on": n.depends_on,
                    } for n in dag]},
                ),
            )
    else:
        print(f"[Task Parser] Decomposing natural language task via LLM...", flush=True)
        if on_event is not None:
            _emit_or_print(
                on_event,
                OrchestratorEvent.now("parser.started", effective_run_id, {}),
            )
        parser = build_task_parser(router)
        try:
            dag = await parser.parse(prompt)
        except TaskParserError as e:
            print(f"[Task Parser] FAILED: {e}", file=sys.stderr)
            if history and run_id:
                history.save_run(RunRecord(
                    id=run_id, created_at=datetime.now(timezone.utc).isoformat(),
                    prompt=prompt, dag_json="[]", status="failed",
                    total_duration_sec=time.time() - t_start,
                ))
            if on_event is not None:
                _emit_or_print(
                    on_event,
                    OrchestratorEvent.now(
                        "run.failed",
                        effective_run_id,
                        {"error": str(e), "phase": "parser"},
                    ),
                )
            return 1
        print(f"[Task Parser] Built DAG with {len(dag)} nodes:", flush=True)
        for node in dag:
            deps_str = ", ".join(node.depends_on) if node.depends_on else "(root)"
            print(f"  - {node.task.id} [{node.task.capability_required}] depends_on: {deps_str}", flush=True)
        if on_event is not None:
            _emit_or_print(
                on_event,
                OrchestratorEvent.now(
                    "parser.completed",
                    effective_run_id,
                    {"dag": [{
                        "id": n.task.id,
                        "capability": n.task.capability_required,
                        "depends_on": n.depends_on,
                    } for n in dag]},
                ),
            )

    print(f"[Task Parser] {len(dag)} nodes to execute", flush=True)
    if history and run_id:
        print(f"[History]    run id: {run_id}", flush=True)
        # Save initial run record so node FK constraint is satisfied
        history.save_run(RunRecord(
            id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            prompt=prompt,
            dag_json=json.dumps([{
                "id": n.task.id,
                "capability": n.task.capability_required,
                "depends_on": n.depends_on,
            } for n in dag]),
            status="in_progress",
            total_duration_sec=0.0,
        ))

    # Run DAG (saves nodes to history if provided)
    run_status = "completed"
    try:
        results = await run_dag(dag, router, max_retries=max_retries,
                                history=history, run_id=run_id,
                                on_event=on_event)
    except NodeExecutionError as e:
        print(f"[ERROR] {e}", file=sys.stderr, flush=True)
        run_status = "failed"
        results = {}

    # Update run record with final status
    if history and run_id:
        history.save_run(RunRecord(
            id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            prompt=prompt,
            dag_json=json.dumps([{
                "id": n.task.id,
                "capability": n.task.capability_required,
                "depends_on": n.depends_on,
            } for n in dag]),
            status=run_status,
            total_duration_sec=time.time() - t_start,
        ))
        print(f"[History]    saved to ~/.orchestrator/history.db as run {run_id} "
              f"({run_status})", flush=True)

    if on_event is not None:
        _emit_or_print(
            on_event,
            OrchestratorEvent.now(
                "run.completed" if run_status == "completed" else "run.failed",
                effective_run_id,
                {
                    "status": run_status,
                    "duration_sec": time.time() - t_start,
                    "node_count": len(dag),
                },
            ),
        )

    if run_status == "failed":
        return 1

    out_dir = write_output(prompt, results)
    print(f"\n[Result Merger] Outputs written to: {out_dir}", flush=True)
    print(f"[Result Merger] Final report:        {out_dir / 'report.md'}", flush=True)
    return 0


def cmd_list(args) -> int:
    """List recent runs."""
    history = HistoryStore()
    runs = history.list_runs(limit=args.limit)
    if not runs:
        print("No runs in history yet.")
        return 0
    print(f"{'ID':<10} {'CREATED':<20} {'STATUS':<10} {'DUR':<6}  PROMPT")
    print("-" * 100)
    for r in runs:
        prompt_preview = r.prompt[:60] + "..." if len(r.prompt) > 60 else r.prompt
        print(f"{r.id:<10} {r.created_at[:19]:<20} {r.status:<10} {r.total_duration_sec:>5.1f}s  {prompt_preview}")
    return 0


def cmd_show(args) -> int:
    """Show details of a single run."""
    history = HistoryStore()
    run = history.get_run(args.run_id)
    if not run:
        print(f"Run '{args.run_id}' not found.", file=sys.stderr)
        return 1

    print(f"Run {run.id}")
    print(f"  Created:     {run.created_at}")
    print(f"  Status:      {run.status}")
    print(f"  Duration:    {run.total_duration_sec:.2f}s")
    print(f"  Prompt:      {run.prompt}")
    print()

    nodes = history.get_nodes(args.run_id)
    if nodes:
        print(f"Nodes ({len(nodes)}):")
        for n in nodes:
            err = f" — {n.error[:60]}" if n.error else ""
            print(f"  - {n.node_id:<20} [{n.capability}] "
                  f"attempts={n.attempts} worker={n.worker_used or '?'} "
                  f"duration={n.duration_sec:.1f}s status={n.status}{err}")
    return 0


def cmd_rerun(args) -> int:
    """Re-run a previous run with the same prompt."""
    history = HistoryStore()
    run = history.get_run(args.run_id)
    if not run:
        print(f"Run '{args.run_id}' not found.", file=sys.stderr)
        return 1
    print(f"[Re-run] using prompt from run {args.run_id}: {run.prompt[:80]}")
    return asyncio.run(amain_run(
        prompt=run.prompt,
        use_hardcoded=False,
        max_retries=args.max_retries,
    ))


def cmd_prune(args) -> int:
    """Delete runs older than N days."""
    history = HistoryStore()
    deleted = history.prune_older_than(days=args.older_than)
    print(f"Pruned {deleted} run(s) older than {args.older_than} days.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="AI Agent Orchestrator — multi-agent task runner with history",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    run_p = sub.add_parser("run", help="Run a new task")
    run_p.add_argument("prompt", nargs="*", help="Natural-language task description (required unless --hardcoded)")
    run_p.add_argument("--hardcoded", action="store_true",
                       help="Use Phase 1 hardcoded CSV_REPORT_DAG (skip LLM parser)")
    run_p.add_argument("--max-retries", type=int, default=2,
                       help="Per-node retry budget (default 2)")
    run_p.add_argument("--no-history", action="store_true",
                       help="Don't save this run to history DB")

    # list
    list_p = sub.add_parser("list", help="List recent runs")
    list_p.add_argument("--limit", type=int, default=20, help="Max runs to show")

    # show
    show_p = sub.add_parser("show", help="Show details of a single run")
    show_p.add_argument("run_id", help="The run id (8 hex chars)")

    # re-run
    rerun_p = sub.add_parser("re-run", help="Re-run with the same prompt as a previous run")
    rerun_p.add_argument("run_id", help="The run id to re-run")
    rerun_p.add_argument("--max-retries", type=int, default=2)

    # prune
    prune_p = sub.add_parser("prune", help="Delete old runs from history")
    prune_p.add_argument("--older-than", type=int, default=30,
                         help="Delete runs older than N days (default 30)")

    # shell
    sub.add_parser("shell", help="Start interactive shell (recommended for daily use)")

    return parser


def main():
    """Entry point: parse args, dispatch to subcommand."""
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "run":
        if args.hardcoded:
            # Hardcoded DAG has a fixed label; prompt arg is optional
            prompt = " ".join(args.prompt).strip() or "Phase 1 hardcoded DAG: CSV → Markdown report"
        else:
            prompt = " ".join(args.prompt).strip()
            if not prompt:
                print("Error: prompt required unless --hardcoded", file=sys.stderr)
                sys.exit(2)
        exit_code = asyncio.run(amain_run(
            prompt=prompt,
            use_hardcoded=args.hardcoded,
            max_retries=args.max_retries,
            save_history=not args.no_history,
        ))
    elif args.command == "list":
        exit_code = cmd_list(args)
    elif args.command == "show":
        exit_code = cmd_show(args)
    elif args.command == "re-run":
        exit_code = cmd_rerun(args)
    elif args.command == "prune":
        exit_code = cmd_prune(args)
    elif args.command == "shell":
        from entrypoints.shell import repl
        repl()
        return 0
    else:
        parser.print_help()
        sys.exit(2)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()