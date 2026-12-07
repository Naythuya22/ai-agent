"""Manager→worker delegation tools (orchestration S1/S2).

The two functions below are *schema carriers*: AgentMode advertises them to
the manager model, then intercepts execution in ``_execute_tool`` so the call
can use the live LLM/backend and the worker loop in core.orchestrator. Calling
either directly (as a normal tool) is refused — a worker must run inside a
manager turn, never as a plain in-process call.

Workers are deliberately read-only (file read/list, web search/fetch, memory
search/read, capability/audit) and cannot delegate again, so a delegated task
cannot write, run shell, or recurse. Workers need a cloud route; Local Only
installs refuse delegation with a clear message.
"""
from __future__ import annotations

# A single call may fan out to at most this many workers.
MAX_TASKS = 4

_DIRECT = (
    "Error: this delegation tool is only available inside an Agent turn — "
    "the manager runs workers through modes.agent."
)


def delegate_task(task: str, role: str = "researcher") -> str:
    """Run one self-contained task in a fresh worker agent and return its result.

    Use this to offload a chunk of independent work (research, reading several
    files, checking a few sources) so the main conversation stays focused. The
    worker sees only the task string, so include every detail it needs and ask
    for a concrete deliverable. Do not use it for writing files or running
    commands — workers cannot do those.

    Args:
        task: A self-contained instruction, with all context the worker needs.
        role: Short focus hint such as "researcher" or "reviewer".
    """
    return _DIRECT


def delegate_tasks(tasks: list, role: str = "researcher") -> str:
    """Run several independent tasks in parallel worker agents and return all results.

    Split work only when the pieces do not depend on each other. Each task gets
    its own worker and fresh context; results come back in the same order. The
    number of workers is capped, and workers cannot write files, run shell, or
    delegate again.

    Args:
        tasks: Two to four self-contained task strings.
        role: Short focus hint shared by every worker.
    """
    return _DIRECT


ALL_TOOLS = [delegate_task, delegate_tasks]

__all__ = ["delegate_task", "delegate_tasks", "ALL_TOOLS", "MAX_TASKS"]
