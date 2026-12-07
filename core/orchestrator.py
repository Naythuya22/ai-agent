"""Bounded worker loop for manager→worker delegation (S1/S2).

Deliberately pure and injectable: this module never imports the tool package or
AgentMode, so it can be unit tested with a fake backend. The caller (AgentMode)
supplies the worker tool map, the tool schemas, a backend factory and hooks for
usage metering / the daily cap. This module only runs the loop, enforces the
caps, and hands back structured results.

A worker is one fresh message list driven through ``backend.step`` with
read-only tools; it never sees the manager's transcript and never gets the
delegation tools (so depth is fixed at one).
"""
from __future__ import annotations

import concurrent.futures as _futures
import json
import time
from dataclasses import dataclass, field

from core.log import get_logger

log = get_logger("orchestrator")

# Hard ceilings. The caller may ask for less; it cannot ask for more.
MAX_TASKS = 4
MAX_WORKERS = 4
WORKER_ITERS = 6
DEADLINE_S = 90.0
TOOL_RESULT_MAX = 4000


@dataclass
class WorkerResult:
    """One worker's outcome, safe to format or serialise."""

    task: str
    ok: bool
    text: str = ""
    steps: int = 0
    error: str = ""
    usage: dict = field(default_factory=dict)


def _tokens_of(usage) -> int:
    """Best-effort token count from a provider usage block."""
    if not isinstance(usage, dict):
        return 0
    for key in ("total_tokens", "total", "tokens"):
        v = usage.get(key)
        if isinstance(v, int) and v >= 0:
            return v
    total = 0
    for key in ("prompt_tokens", "completion_tokens"):
        v = usage.get(key)
        if isinstance(v, int) and v >= 0:
            total += v
    return total


def _execute_tool(name: str, args, tool_map: dict, guard) -> str:
    """Run one allowed worker tool; never raises, always returns text."""
    fn = tool_map.get(name)
    if fn is None:
        return f"Error: tool not allowed for workers: {name}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception as e:
            return f"Error: bad args JSON: {e}"
    if not isinstance(args, dict):
        return "Error: tool args must be an object"
    try:
        out = fn(**args)
        out = "" if out is None else str(out)
    except TypeError as e:
        out = f"Error: bad arguments for {name}: {e}"
    except Exception as e:
        out = f"Error: {type(e).__name__}: {e}"
    if guard is not None:
        try:
            out = guard(name, out)
        except Exception as e:  # a guard must never kill the worker
            log.debug("worker guard failed for %s: %s", name, e)
    if len(out) > TOOL_RESULT_MAX:
        out = (out[:TOOL_RESULT_MAX]
               + f"\n... (truncated, {len(out)} total chars)")
    return out


def run_worker(task: str, *, backend, system: str, tools: list,
               tool_map: dict, max_iters: int = WORKER_ITERS,
               deadline_s: float = DEADLINE_S,
               max_tokens: int | None = None, guard=None,
               on_step=None, over_cap=None) -> WorkerResult:
    """Drive one worker to a final answer, within the step/time/token caps.

    Args:
        task: The self-contained instruction (already stripped by the caller).
        backend: Any object with ``step(system=, messages=, tools=,
            max_tokens=)`` returning an object with ``text`` and ``tool_calls``.
        system: The worker's role prompt.
        tools: Tool schemas (OpenAI style) to advertise to the worker.
        tool_map: name -> callable; names absent here are refused even if the
            model asks for them.
        max_iters: Step ceiling; clamped to [1, 12].
        deadline_s: Wall-clock ceiling for the whole worker.
        max_tokens: Per-step output ceiling.
        guard: Optional ``guard(name, text) -> text`` (injection/redaction).
        on_step: Optional callback for usage metering; exceptions ignored.
        over_cap: Optional ``() -> bool`` checked before every step.
    """
    task = (task or "").strip()
    if not task:
        return WorkerResult(task="", ok=False, error="empty task")

    messages = [{"role": "user", "text": task}]
    started = time.monotonic()
    try:
        max_iters = max(1, min(int(max_iters), 12))
    except (TypeError, ValueError):
        max_iters = WORKER_ITERS
    steps = 0
    used_tokens = 0
    last_text = ""

    for _ in range(max_iters):
        if time.monotonic() - started > float(deadline_s):
            return WorkerResult(task, False, last_text, steps,
                                f"worker timed out after {deadline_s:g}s")
        if over_cap is not None:
            try:
                if over_cap():
                    return WorkerResult(task, False, last_text, steps,
                                        "daily token cap reached")
            except Exception as e:
                log.debug("over_cap check failed: %s", e)
        try:
            step = backend.step(system=system, messages=messages,
                                tools=tools, max_tokens=max_tokens)
        except Exception as e:
            return WorkerResult(task, False, last_text, steps,
                                f"{type(e).__name__}: {e}")

        steps += 1
        if on_step is not None:
            try:
                on_step(step)
            except Exception as e:
                log.debug("on_step failed: %s", e)
        usage = getattr(step, "usage", {}) or {}
        used_tokens += _tokens_of(usage)

        text = getattr(step, "text", "") or ""
        if text:
            last_text = text
        calls = getattr(step, "tool_calls", None) or []
        if not calls:
            return WorkerResult(task, True, text, steps, usage=usage)
        # A slow model can spend the whole budget before it asks for a tool;
        # do not then run the tools past the deadline.
        if time.monotonic() - started > float(deadline_s):
            return WorkerResult(task, False, last_text, steps,
                                f"worker timed out after {deadline_s:g}s")

        for tc in calls:
            fn_info = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn_info.get("name", "") or ""
            args = fn_info.get("arguments", {}) or {}
            messages.append({
                "role": "tool_call", "tool": name, "args": args,
                "reasoning": getattr(step, "reasoning", "") or "",
                # Gemini 3 and friends reject a replayed call without its
                # signature; carry it exactly like the manager loop does.
                "thought_signature": (tc.get("thought_signature")
                                      if isinstance(tc, dict) else None),
            })
            result = _execute_tool(name, args, tool_map, guard)
            if result.startswith("Error:"):
                log.debug("worker tool %s failed: %s", name, result[:200])
            messages.append({"role": "tool_result", "tool": name,
                             "text": result})

    return WorkerResult(task, False, last_text, steps,
                        f"worker stopped after {max_iters} steps")


def run_many(tasks, *, backend_factory, system: str, tools: list,
             tool_map: dict, max_workers: int = MAX_WORKERS, **kw):
    """Run up to MAX_TASKS workers, at most ``max_workers`` at once.

    ``backend_factory`` is called once per task so concurrent workers never
    share mutable backend state. Returns results in the same order as the
    (trimmed) task list; a factory/worker exception becomes a failed result,
    never a raise.
    """
    cleaned = [str(t).strip() for t in (tasks or []) if str(t).strip()]
    cleaned = cleaned[:MAX_TASKS]
    if not cleaned:
        return []
    try:
        n = max(1, min(int(max_workers), MAX_WORKERS, len(cleaned)))
    except (TypeError, ValueError):
        n = MAX_WORKERS
    if n == 1:
        out = []
        for task in cleaned:
            try:
                be = backend_factory()
            except Exception as e:
                out.append(WorkerResult(task, False, error=
                                        f"backend unavailable: {e}"))
                continue
            out.append(run_worker(task, backend=be, system=system,
                                  tools=tools, tool_map=tool_map, **kw))
        return out

    results = [None] * len(cleaned)
    with _futures.ThreadPoolExecutor(max_workers=n) as ex:
        futures = {}
        for i, task in enumerate(cleaned):
            try:
                be = backend_factory()
            except Exception as e:
                results[i] = WorkerResult(task, False, error=
                                          f"backend unavailable: {e}")
                continue
            fut = ex.submit(run_worker, task, backend=be, system=system,
                            tools=tools, tool_map=tool_map, **kw)
            futures[fut] = i
        for fut in _futures.as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                results[i] = WorkerResult(cleaned[i], False, error=
                                          f"{type(e).__name__}: {e}")
    return results
