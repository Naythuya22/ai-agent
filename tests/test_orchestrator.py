"""Bounded worker loop for manager→worker delegation.

The worker loop is deliberately injectable, so these tests use fake backends
and fake tools — no network, no model. They pin the safety properties that
matter: a worker stops at its step/time/token caps, cannot call a tool it was
not given, has its results guarded and bounded, and parallel workers keep the
caller's order without sharing a backend.

Run:  sh tests/run.sh -p "test_orchestrator.py"
"""
from __future__ import annotations

import time
import unittest

from _harness import bootstrap

bootstrap()

from core import orchestrator  # noqa: E402
from core.orchestrator import WorkerResult, run_many, run_worker  # noqa: E402


class _Step:
    def __init__(self, text="", tool_calls=None, usage=None, reasoning=""):
        self.text = text
        self.tool_calls = tool_calls or []
        self.usage = usage if usage is not None else {}
        self.reasoning = reasoning


def _call(name, **args):
    return {"function": {"name": name, "arguments": args}}


class FakeBackend:
    """Returns scripted steps, recording the messages it was given."""

    def __init__(self, steps=()):
        self.steps = list(steps)
        self.seen: list[list[dict]] = []

    def step(self, *, system, messages, tools, max_tokens=None):
        self.seen.append([dict(m) for m in messages])
        if not self.steps:
            return _Step(text="(done)")
        return self.steps.pop(0)


class EchoBackend:
    """Answers with the task text, so run_many order is observable."""

    def step(self, *, system, messages, tools, max_tokens=None):
        return _Step(text=messages[0].get("text", ""))


def _run(backend, tool_map=None, **kw):
    kw.setdefault("system", "system")
    kw.setdefault("tools", [])
    return run_worker("do it", backend=backend, tool_map=tool_map or {}, **kw)


class WorkerResultTests(unittest.TestCase):
    def test_empty_task_fails_without_calling_backend(self):
        be = FakeBackend()
        r = run_worker("   ", backend=be, system="s", tools=[], tool_map={})
        self.assertFalse(r.ok)
        self.assertIn("empty task", r.error)
        self.assertEqual(be.seen, [])

    def test_final_text_ends_the_worker(self):
        be = FakeBackend([_Step(text="the answer", usage={"total_tokens": 3})])
        r = _run(be)
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "the answer")
        self.assertEqual(r.steps, 1)
        self.assertEqual(r.usage, {"total_tokens": 3})

    def test_tool_call_runs_and_result_is_fed_back(self):
        be = FakeBackend([
            _Step(tool_calls=[_call("read_file", path="a.txt")]),
            _Step(text="summarised"),
        ])
        calls = []
        r = _run(be, {"read_file": lambda path: calls.append(path) or "CONTENT"})
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "summarised")
        self.assertEqual(r.steps, 2)
        self.assertEqual(calls, ["a.txt"])
        fed = be.seen[1]
        tool_results = [m for m in fed if m.get("role") == "tool_result"]
        self.assertEqual(tool_results[-1]["text"], "CONTENT")

    def test_tool_absent_from_map_is_refused(self):
        be = FakeBackend([
            _Step(tool_calls=[_call("write_file", path="x.txt", content="hi")]),
            _Step(text="could not"),
        ])
        r = _run(be, {})  # write_file deliberately not allowed
        self.assertTrue(r.ok)  # refusal is an observation, not a crash
        fed = be.seen[1]
        tool_results = [m for m in fed if m.get("role") == "tool_result"]
        self.assertIn("not allowed for workers", tool_results[-1]["text"])

    def test_guard_applies_to_tool_output(self):
        be = FakeBackend([
            _Step(tool_calls=[_call("read_file", path="a")]),
            _Step(text="done"),
        ])
        r = _run(be, {"read_file": lambda path: "secret"},
                 guard=lambda name, text: text.upper())
        self.assertTrue(r.ok)
        tool_results = [m for m in be.seen[1] if m.get("role") == "tool_result"]
        self.assertEqual(tool_results[-1]["text"], "SECRET")

    def test_long_tool_output_is_truncated(self):
        be = FakeBackend([
            _Step(tool_calls=[_call("read_file", path="a")]),
            _Step(text="done"),
        ])
        r = _run(be, {"read_file": lambda path: "x" * 5000})
        self.assertTrue(r.ok)
        text = [m for m in be.seen[1]
                if m.get("role") == "tool_result"][-1]["text"]
        self.assertLess(len(text), 5000)
        self.assertIn("truncated", text)

    def test_step_cap_stops_a_looping_worker(self):
        loop = [_Step(tool_calls=[_call("read_file", path="a")])
                for _ in range(5)]
        be = FakeBackend(loop)
        r = _run(be, {"read_file": lambda path: "again"}, max_iters=2)
        self.assertFalse(r.ok)
        self.assertEqual(r.steps, 2)
        self.assertIn("stopped after 2", r.error)

    def test_deadline_stops_a_slow_worker(self):
        class Slow(FakeBackend):
            def step(self, *, system, messages, tools, max_tokens=None):
                time.sleep(0.15)
                return _Step(tool_calls=[_call("read_file", path="a")])

        r = _run(Slow(), {"read_file": lambda path: "x"},
                 max_iters=5, deadline_s=0.05)
        self.assertFalse(r.ok)
        self.assertIn("timed out", r.error)

    def test_daily_cap_stops_before_the_first_step(self):
        be = FakeBackend([_Step(text="never")])
        r = run_worker("t", backend=be, system="s", tools=[], tool_map={},
                       over_cap=lambda: True)
        self.assertFalse(r.ok)
        self.assertIn("daily token cap", r.error)
        self.assertEqual(be.seen, [])

    def test_step_exception_becomes_a_failed_result(self):
        class Broken:
            def step(self, *, system, messages, tools, max_tokens=None):
                raise RuntimeError("boom")

        r = _run(Broken())
        self.assertFalse(r.ok)
        self.assertIn("RuntimeError", r.error)
        self.assertIn("boom", r.error)

    def test_on_step_sees_each_step_and_its_failure_is_ignored(self):
        be = FakeBackend([_Step(text="hi", usage={"total_tokens": 4})])
        seen = []

        def on_step(step):
            seen.append(step)

        def on_step_bad(step):
            raise RuntimeError("meter down")

        r = _run(be, on_step=on_step)
        self.assertTrue(r.ok)
        self.assertEqual(len(seen), 1)

        be2 = FakeBackend([_Step(text="hi")])
        r2 = _run(be2, on_step=on_step_bad)
        self.assertTrue(r2.ok)  # a broken meter never fails the worker


class RunManyTests(unittest.TestCase):
    def test_caps_task_count_and_preserves_order(self):
        r = run_many(["a", "b", "c", "d", "e"],
                     backend_factory=EchoBackend, system="s", tools=[],
                     tool_map={}, max_workers=1)
        self.assertEqual(len(r), orchestrator.MAX_TASKS)
        self.assertEqual([w.text for w in r], ["a", "b", "c", "d"])

    def test_parallel_workers_keep_caller_order(self):
        r = run_many(["one", "two", "three"],
                     backend_factory=EchoBackend, system="s", tools=[],
                     tool_map={}, max_workers=2)
        self.assertEqual([w.text for w in r], ["one", "two", "three"])
        self.assertTrue(all(w.ok for w in r))

    def test_factory_failure_is_a_failed_result_not_a_raise(self):
        state = {"n": 0}

        def factory():
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("no backend")
            return EchoBackend()

        r = run_many(["x", "y"], backend_factory=factory, system="s",
                     tools=[], tool_map={}, max_workers=1)
        self.assertFalse(r[0].ok)
        self.assertIn("backend unavailable", r[0].error)
        self.assertTrue(r[1].ok)
        self.assertEqual(r[1].text, "y")

    def test_empty_or_blank_tasks_yield_nothing(self):
        self.assertEqual(run_many([], backend_factory=EchoBackend, system="s",
                                  tools=[], tool_map={}), [])
        self.assertEqual(run_many(["  ", ""], backend_factory=EchoBackend,
                                  system="s", tools=[], tool_map={}), [])


if __name__ == "__main__":
    unittest.main()
