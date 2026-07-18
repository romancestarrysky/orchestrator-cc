"""CLI entry point for the Orchestrator.

Phase 1 scope: hardcoded DAG for the "CSV → Markdown report" task.
Phase 2+: read task DAG from a config / natural-language parser.

Usage:
    python -m entrypoints.cli run "用 Python 写一个脚本，读 /tmp/sample.csv..."
"""
import asyncio
import copy
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from routing.capability_router import CapabilityRouter
from workers.base import SubTask, WorkerResult
from workers.claude_code import ClaudeCodeWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker


@dataclass
class DAGNode:
    """A single node in the execution DAG. Phase 1: linear, no branches."""

    task: SubTask
    depends_on: list[str]  # empty for first node


CSV_REPORT_DAG: list[DAGNode] = [
    DAGNode(
        task=SubTask(
            id="write_script",
            capability_required="code",
            prompt=(
                "Write a Python script at /tmp/orch_report.py that:\n"
                "1. Reads /tmp/sample.csv using csv.DictReader\n"
                "2. Computes mean of each numeric column\n"
                "3. Prints a Markdown table summary to stdout\n"
                "Return ONLY the script content, no markdown fences, no commentary."
            ),
            timeout_sec=60,
        ),
        depends_on=[],
    ),
    DAGNode(
        task=SubTask(
            id="execute_script",
            capability_required="code",
            prompt=(
                "Run the following Python script and return its stdout verbatim:\n\n"
                "<script>\n${write_script.output}\n</script>\n\n"
                "Use: python /tmp/orch_report.py (the script has already been written to that path by the previous step)."
            ),
            timeout_sec=30,
        ),
        depends_on=["write_script"],
    ),
    DAGNode(
        task=SubTask(
            id="format_report",
            capability_required="general",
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
        LocalVllmQwenWorker(),
    ])


def interpolate_context(template: str, results: dict[str, WorkerResult]) -> str:
    """Replace ${node_id.output} placeholders with prior results."""
    out = template
    for node_id, result in results.items():
        out = out.replace(f"${{{node_id}.output}}", result.output)
    return out


async def run_dag(dag: list[DAGNode], router: CapabilityRouter) -> dict[str, WorkerResult]:
    """Execute nodes in dependency order. Phase 1: sequential only.

    IMPORTANT: deep-copy the DAG so we never mutate the module-level constant.
    """
    results: dict[str, WorkerResult] = {}
    completed = set()

    for node in dag:
        # Wait for dependencies
        for dep in node.depends_on:
            assert dep in completed, f"Dependency {dep} not completed before {node.task.id}"

        # Build an interpolated copy of the task — never mutate the original
        interpolated_prompt = interpolate_context(node.task.prompt, results)
        task = copy.replace(node.task, prompt=interpolated_prompt)

        print(f"[Executor] DAG node '{task.id}' (capability={task.capability_required})", flush=True)
        worker = router.route(task)
        print(f"[Router]   → {worker.name}", flush=True)

        t0 = time.time()
        result = await worker.execute(task)
        elapsed = time.time() - t0

        if not result.success:
            print(f"[ERROR]    {task.id} failed: {result.error}", file=sys.stderr, flush=True)
            sys.exit(1)

        results[task.id] = result
        completed.add(task.id)
        print(f"[OK]       {task.id} done in {elapsed:.1f}s ({len(result.output)} chars)", flush=True)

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


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print("Usage: python -m entrypoints.cli run \"<natural language task>\"", file=sys.stderr)
        sys.exit(2)

    prompt = sys.argv[2]
    print(f"[Task Parser] Phase 1 hardcoded DAG: CSV → Markdown report", flush=True)

    router = build_router()
    results = asyncio.run(run_dag(CSV_REPORT_DAG, router))
    out_dir = write_output(prompt, results)

    print(f"\n[Result Merger] Outputs written to: {out_dir}", flush=True)
    print(f"[Result Merger] Final report:        {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()