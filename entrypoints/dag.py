"""DAG data structures for the orchestrator.

A DAGNode is a single unit of work in the execution DAG. Phase 1: linear only.
Phase 2+: same structure, parsed by TaskParser.
"""
from dataclasses import dataclass

from workers.base import SubTask


@dataclass
class DAGNode:
    """A single node in the execution DAG."""

    task: SubTask
    depends_on: list[str]  # empty for first node(s)