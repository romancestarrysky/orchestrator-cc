"""CLI entry point for the Orchestrator.

Phase 2 default: parses natural-language tasks into DAGs via local LLM (Qwen).
Phase 1 fallback: --hardcoded flag uses pre-built CSV_REPORT_DAG.

Usage:
    # Default: LLM-based task parsing
    python -m entrypoints.cli run "Read /tmp/sample.csv and create a Markdown report"

    # Fallback: use hardcoded CSV→report DAG (no LLM needed)
    python -m entrypoints.cli run --hardcoded
"""
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path

from entrypoints.dag import DAGNode
from parsing.task_parser import TaskParser, TaskParserError
from routing.capability_router import CapabilityRouter
from workers.base import SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.hermes import HermesWorker
from workers.local_python import LocalPythonWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker
from workers.mimo_code import MimoCodeWorker
from workers.opencode import OpenCodeWorker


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
    return CapabilityRouter([
        ClaudeCodeWorker(),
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


async def execute_node_with_retry(
    node: DAGNode,
    results: dict[str, WorkerResult],
    router: CapabilityRouter,
    max_retries: int = 2,
) -> WorkerResult:
    """Execute a single DAG node with worker fallback + retry-with-feedback.

    Phase 3 retry behavior:
    - Try each matching Worker in priority order (worker fallback)
    - If all Workers fail, retry the whole node with the error appended
      to the prompt (gives the LLM a chance to self-correct)
    - After max_retries+1 total attempts, raise NodeExecutionError

    Note: code_execute-only nodes (only LocalPythonWorker) won't benefit from
    retry-with-feedback since the LLM isn't re-invoked. The error feedback
    is preserved in logs. Phase 4 could re-run upstream generators on
    downstream failure.
    """
    interpolated_prompt = interpolate_context(node.task.prompt, results)
    last_error: str | None = None
    total_attempts = 0

    # Check candidates up-front; NoCapabilityError should propagate immediately,
    # not be retried max_retries+1 times.
    candidates = router.route_all(node.task)
    if not candidates:
        # route_all returns []; re-invoke route() to get the proper exception
        router.route(node.task)  # raises NoCapabilityError

    print(f"[Executor] DAG node '{node.task.id}' (capability={node.task.capability_required})", flush=True)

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

        from dataclasses import replace as dc_replace
        task = dc_replace(node.task, prompt=prompt)
        # Re-fetch candidates with the new (potentially error-augmented) task
        candidates = router.route_all(task)

        for worker in candidates:
            total_attempts += 1
            print(f"[Router]   → {worker.name} (attempt {total_attempts})", flush=True)

            t0 = time.time()
            result = await worker.execute(task)
            elapsed = time.time() - t0

            if result.success:
                print(f"[OK]       {node.task.id} done in {elapsed:.1f}s "
                      f"({len(result.output)} chars)", flush=True)
                return result

            # Worker-level failure
            print(f"[FAIL]     {worker.name} failed: {result.error}", flush=True)
            last_error = result.error

    # All retries exhausted
    raise NodeExecutionError(
        f"node '{node.task.id}' failed after {max_retries + 1} attempts "
        f"({len(candidates) * (max_retries + 1)} worker executions); "
        f"last error: {last_error}"
    )


class NodeExecutionError(Exception):
    """Raised when a DAG node fails all retry attempts."""


async def run_dag(
    dag: list[DAGNode],
    router: CapabilityRouter,
    max_retries: int = 2,
) -> dict[str, WorkerResult]:
    """Execute nodes in dependency order with fallback + retry on failure.

    Phase 2: tries each matching Worker in priority order before giving up.
    Phase 3: also retries the whole node with error feedback (LLM can self-correct).
    """
    results: dict[str, WorkerResult] = {}
    completed: set[str] = set()

    for node in dag:
        # Wait for dependencies
        for dep in node.depends_on:
            assert dep in completed, f"Dependency {dep} not completed before {node.task.id}"

        try:
            result = await execute_node_with_retry(node, results, router, max_retries)
        except NodeExecutionError as e:
            print(f"[ERROR] {e}", file=sys.stderr, flush=True)
            sys.exit(1)

        results[node.task.id] = result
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


async def amain(argv: list[str]) -> int:
    """Async main; returns exit code."""
    if len(argv) < 2 or argv[0] != "run":
        print(
            'Usage: python -m entrypoints.cli run "<natural language task>" '
            '[--hardcoded] [--max-retries N]',
            file=sys.stderr,
        )
        return 2

    use_hardcoded = "--hardcoded" in argv
    router = build_router()  # always needed for run_dag

    if use_hardcoded:
        prompt = "Phase 1 hardcoded DAG: CSV → Markdown report"
        dag = CSV_REPORT_DAG
        print(f"[Task Parser] Using hardcoded DAG ({len(dag)} nodes)", flush=True)
    else:
        # All args after "run" but before "--hardcoded" form the prompt
        prompt_parts = [a for a in argv[1:] if not a.startswith("--")]
        prompt = " ".join(prompt_parts).strip()
        if not prompt:
            print("Error: empty prompt", file=sys.stderr)
            return 2

        print(f"[Task Parser] Decomposing natural language task via LLM...", flush=True)
        parser = build_task_parser(router)
        try:
            dag = await parser.parse(prompt)
        except TaskParserError as e:
            print(f"[Task Parser] FAILED: {e}", file=sys.stderr)
            return 1
        print(f"[Task Parser] Built DAG with {len(dag)} nodes:", flush=True)
        for node in dag:
            deps_str = ", ".join(node.depends_on) if node.depends_on else "(root)"
            print(f"  - {node.task.id} [{node.task.capability_required}] depends_on: {deps_str}", flush=True)

    print(f"[Task Parser] {len(dag)} nodes to execute", flush=True)

    # Parse --max-retries N (default 2)
    max_retries = 2
    for i, arg in enumerate(argv):
        if arg == "--max-retries" and i + 1 < len(argv):
            try:
                max_retries = int(argv[i + 1])
            except ValueError:
                print(f"Error: --max-retries requires integer, got {argv[i + 1]!r}",
                      file=sys.stderr)
                return 2

    results = await run_dag(dag, router, max_retries=max_retries)
    out_dir = write_output(prompt, results)

    print(f"\n[Result Merger] Outputs written to: {out_dir}", flush=True)
    print(f"[Result Merger] Final report:        {out_dir / 'report.md'}", flush=True)
    return 0


def main():
    """Sync wrapper for `python -m entrypoints.cli`."""
    exit_code = asyncio.run(amain(sys.argv[1:]))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()