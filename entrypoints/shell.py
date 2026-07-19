"""Interactive shell for the AI Agent Orchestrator.

Run with: `python -m entrypoints.cli shell` (or via ~/bin/orchestrator launcher)

Provides a REPL with commands:
  run <prompt>     — run a new task
  list             — list recent runs
  show <id>        — show run details
  re-run <id>      — re-run a previous task
  prune [N]        — delete runs older than N days
  status           — DB stats + last run
  workers          — health check all workers
  help             — show commands
  exit / quit      — leave the shell
"""
import asyncio
import os
import readline  # noqa: F401  (enables arrow-key history)
import sys
from datetime import datetime
from pathlib import Path

from history import HistoryStore
from workers.claude_code import ClaudeCodeWorker
from workers.hermes import HermesWorker
from workers.local_python import LocalPythonWorker
from workers.local_vllm_qwen import LocalVllmQwenWorker
from workers.mimo_code import MimoCodeWorker
from workers.opencode import OpenCodeWorker


# ANSI colors (no color if NO_COLOR env or not a TTY)
# Use os.environ (not sys.environ) — this Python's sys module is missing
# the environ attribute (miniconda/system build issue).
def _supports_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


class C:
    if _supports_color():
        RESET = "\033[0m"
        BOLD = "\033[1m"
        DIM = "\033[2m"
        RED = "\033[31m"
        GREEN = "\033[32m"
        YELLOW = "\033[33m"
        BLUE = "\033[34m"
        MAGENTA = "\033[35m"
        CYAN = "\033[36m"
    else:
        RESET = BOLD = DIM = RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = ""


BANNER = f"""{C.CYAN}{C.BOLD}
╔══════════════════════════════════════════════════════════════╗
║          AI Agent Orchestrator — Interactive Shell          ║
╚══════════════════════════════════════════════════════════════╝{C.RESET}
{C.DIM}Type 'help' for commands. 'exit' to leave.{C.RESET}
"""


HELP_TEXT = f"""{C.BOLD}Commands:{C.RESET}

  {C.GREEN}run <prompt>{C.RESET}     Run a new task with natural language
                       {C.DIM}e.g. run read /tmp/data.csv and create a report{C.RESET}
  {C.GREEN}list{C.RESET}             List recent runs (newest first)
  {C.GREEN}show <id>{C.RESET}        Show details of a specific run
  {C.GREEN}re-run <id>{C.RESET}      Re-run a previous task with same prompt
  {C.GREEN}prune [days]{C.RESET}     Delete runs older than N days (default 30)
  {C.GREEN}status{C.RESET}           Show DB stats and last run
  {C.GREEN}workers{C.RESET}          Check health of all 6 Workers
  {C.GREEN}help{C.RESET}             Show this help
  {C.GREEN}exit{C.RESET} / {C.GREEN}quit{C.RESET}          Leave the shell

{C.BOLD}Shortcuts:{C.RESET}
  {C.YELLOW}r <prompt>{C.RESET}        Alias for 'run'
  {C.YELLOW}l{C.RESET}                Alias for 'list'
  {C.YELLOW}s <id>{C.RESET}          Alias for 'show'
  {C.YELLOW}rr <id>{C.RESET}         Alias for 're-run'
  {C.YELLOW}?{C.RESET}                Alias for 'help'
"""


def _all_workers():
    """Construct the default 6-worker list."""
    return [
        ClaudeCodeWorker(),
        HermesWorker(),
        OpenCodeWorker(),
        MimoCodeWorker(),
        LocalPythonWorker(),
        LocalVllmQwenWorker(),
    ]


def _print_banner() -> None:
    print(BANNER)


def _print_prompt() -> str:
    return f"{C.BOLD}{C.GREEN}orchestrator>{C.RESET} "


def _ok(msg: str) -> None:
    print(f"{C.GREEN}✓{C.RESET} {msg}")


def _err(msg: str) -> None:
    print(f"{C.RED}✗{C.RESET} {msg}")


def _info(msg: str) -> None:
    print(f"{C.BLUE}ℹ{C.RESET} {msg}")


def _dim(msg: str) -> None:
    print(f"{C.DIM}{msg}{C.RESET}")


def cmd_help(_args: list[str]) -> None:
    print(HELP_TEXT)


def cmd_status(_args: list[str]) -> None:
    """Show DB stats + last run."""
    history = HistoryStore()
    count = history.count()
    db_path = history.db_path
    db_size = db_path.stat().st_size if db_path.exists() else 0

    print(f"{C.BOLD}Status{C.RESET}")
    print(f"  DB:        {db_path}")
    print(f"  DB size:   {db_size:,} bytes")
    print(f"  Runs:      {count}")

    runs = history.list_runs(limit=1)
    if runs:
        last = runs[0]
        print(f"  Last run:  {last.id} ({last.status}, "
              f"{last.created_at[:19]}, {last.total_duration_sec:.1f}s)")
        preview = last.prompt[:60] + "..." if len(last.prompt) > 60 else last.prompt
        print(f"  Last prompt: {preview}")


def cmd_workers(_args: list[str]) -> None:
    """Check health of all 6 Workers in parallel."""
    workers = _all_workers()

    async def check():
        results = await asyncio.gather(
            *[w.health_check() for w in workers],
            return_exceptions=True,
        )
        return list(zip(workers, results))

    print(f"{C.BOLD}Worker health{C.RESET}")
    results = asyncio.run(check())
    for w, status_or_exc in results:
        if isinstance(status_or_exc, Exception):
            _err(f"{w.name:15s}  exception: {status_or_exc}")
        elif status_or_exc.healthy:
            caps = ",".join(sorted(w.capabilities))
            _ok(f"{w.name:15s}  [{caps}]")
        else:
            _err(f"{w.name:15s}  unhealthy: {status_or_exc.detail}")


def cmd_list(args: list[str]) -> None:
    """List recent runs."""
    limit = 20
    if args and args[0].isdigit():
        limit = int(args[0])

    history = HistoryStore()
    runs = history.list_runs(limit=limit)
    if not runs:
        _dim("No runs in history yet. Try: run <some prompt>")
        return

    print(f"{C.BOLD}Recent runs (newest first, limit {limit}):{C.RESET}")
    print(f"  {C.DIM}{'ID':<10} {'CREATED':<20} {'STATUS':<10} {'DUR':>6}  PROMPT{C.RESET}")
    for r in runs:
        status_color = C.GREEN if r.status == "completed" else C.RED
        prompt_preview = r.prompt[:55] + "..." if len(r.prompt) > 55 else r.prompt
        print(f"  {r.id:<10} {r.created_at[:19]:<20} "
              f"{status_color}{r.status:<10}{C.RESET} {r.total_duration_sec:>5.1f}s  {prompt_preview}")


def cmd_show(args: list[str]) -> None:
    """Show details of one run."""
    if not args:
        _err("Usage: show <run_id>")
        return
    run_id = args[0]
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        _err(f"Run '{run_id}' not found.")
        return

    print(f"{C.BOLD}Run {run.id}{C.RESET}")
    status_color = C.GREEN if run.status == "completed" else C.RED
    print(f"  Status:    {status_color}{run.status}{C.RESET}")
    print(f"  Created:   {run.created_at}")
    print(f"  Duration:  {run.total_duration_sec:.2f}s")
    print(f"  Prompt:    {run.prompt}")

    nodes = history.get_nodes(run_id)
    if nodes:
        print(f"\n  {C.BOLD}Nodes ({len(nodes)}):{C.RESET}")
        for n in nodes:
            status_color = C.GREEN if n.status == "completed" else C.RED
            err_part = f"  {C.RED}{C.DIM}— {n.error[:60]}{C.RESET}" if n.error else ""
            print(f"    {C.DIM}-{C.RESET} {n.node_id:<20} "
                  f"{C.DIM}[{n.capability}]{C.RESET} "
                  f"attempts={n.attempts} {C.DIM}worker={n.worker_used or '?'}{C.RESET} "
                  f"duration={n.duration_sec:.1f}s "
                  f"status={status_color}{n.status}{C.RESET}{err_part}")


def cmd_prune(args: list[str]) -> None:
    """Delete old runs."""
    days = 30
    if args and args[0].isdigit():
        days = int(args[0])
    history = HistoryStore()
    deleted = history.prune_older_than(days=days)
    _ok(f"Pruned {deleted} run(s) older than {days} days.")


async def _run_async(prompt: str, use_hardcoded: bool = False,
                     max_retries: int = 2) -> int:
    """Async wrapper for the run subcommand."""
    from entrypoints.cli import amain_run
    return await amain_run(
        prompt=prompt,
        use_hardcoded=use_hardcoded,
        max_retries=max_retries,
        save_history=True,
    )


def cmd_run(args: list[str]) -> None:
    """Run a new task."""
    if not args:
        _err("Usage: run <prompt>  (or: r <prompt>)")
        return
    prompt = " ".join(args).strip()
    if not prompt:
        _err("Empty prompt.")
        return

    _info(f"Running: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    exit_code = asyncio.run(_run_async(prompt))
    if exit_code == 0:
        _ok("Run completed. Use 'list' to see the run id, 'show <id>' for details.")
    else:
        _err("Run failed. Use 'list' and 'show <id>' to inspect.")


def cmd_rerun(args: list[str]) -> None:
    """Re-run a previous task."""
    if not args:
        _err("Usage: re-run <run_id>  (or: rr <run_id>)")
        return
    run_id = args[0]
    history = HistoryStore()
    run = history.get_run(run_id)
    if not run:
        _err(f"Run '{run_id}' not found.")
        return
    _info(f"Re-running with prompt: {run.prompt[:80]}")
    exit_code = asyncio.run(_run_async(run.prompt))
    if exit_code == 0:
        _ok("Re-run completed.")
    else:
        _err("Re-run failed.")


def cmd_exit(_args: list[str]) -> bool:
    """Return True to signal exit."""
    print(f"{C.DIM}Bye.{C.RESET}")
    return True


# Command dispatch
COMMANDS = {
    "help": cmd_help,
    "?": cmd_help,
    "status": cmd_status,
    "workers": cmd_workers,
    "list": cmd_list,
    "l": cmd_list,
    "show": cmd_show,
    "s": cmd_show,
    "prune": cmd_prune,
    "run": cmd_run,
    "r": cmd_run,
    "re-run": cmd_rerun,
    "rr": cmd_rerun,
    "exit": cmd_exit,
    "quit": cmd_exit,
    "q": cmd_exit,
}


def repl() -> None:
    """Main REPL loop."""
    _print_banner()
    cmd_status([])  # show initial status
    print()

    while True:
        try:
            raw = input(_print_prompt())
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print(f"\n{C.DIM}(Ctrl-C — type 'exit' to leave){C.RESET}")
            continue

        line = raw.strip()
        if not line:
            continue

        parts = line.split()
        cmd, args = parts[0], parts[1:]

        handler = COMMANDS.get(cmd.lower())
        if handler is None:
            _err(f"Unknown command: {cmd!r}. Type 'help' for commands.")
            continue

        result = handler(args)
        if result is True:  # sentinel for exit
            return


if __name__ == "__main__":
    repl()