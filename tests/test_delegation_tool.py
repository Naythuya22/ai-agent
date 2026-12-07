"""Delegation tools: schema carriers, manager interception, cloud-only gate.

The tools in tools/agents.py are advertisements; the real work happens when
AgentMode intercepts the call and runs workers on the turn's cloud backend.
These tests pin the wiring without touching a network: the stub refuses a
direct call, a disabled install hides the tools, Local Only is refused, and
_execute_tool routes delegate calls to _run_delegation (uncached).

Run:  sh tests/run.sh -p "test_delegation_tool.py"
"""
from __future__ import annotations

import unittest
from unittest import mock

from _harness import bootstrap

bootstrap()

import config  # noqa: E402
import modes.agent as agent_mod  # noqa: E402
from core.orchestrator import WorkerResult  # noqa: E402
from tools.agents import delegate_task, delegate_tasks  # noqa: E402


def _agent():
    """A real AgentMode without touching sessions, HTTP state, or a model."""
    with mock.patch.object(agent_mod, "SessionStore", None), \
            mock.patch.object(agent_mod.AgentMode, "_is_http",
                              return_value=False):
        return agent_mod.AgentMode(llm=None)


def _cloud_backend():
    be = mock.Mock()
    be.online.return_value = True
    be.usable.return_value = ["gemini"]
    return be


def _names(tools):
    return {t.get("name") for t in tools}


class StubToolTests(unittest.TestCase):
    def test_stub_tools_refuse_a_direct_call(self):
        self.assertTrue(delegate_task("x").startswith("Error:"))
        self.assertTrue(delegate_tasks(["a", "b"]).startswith("Error:"))


class ToolVisibilityTests(unittest.TestCase):
    def test_delegate_tools_visible_when_enabled(self):
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True):
            names = _names(_agent()._tools)
        self.assertIn("delegate_task", names)
        self.assertIn("delegate_tasks", names)

    def test_delegate_tools_hidden_when_disabled(self):
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", False):
            names = _names(_agent()._tools)
        self.assertNotIn("delegate_task", names)
        self.assertNotIn("delegate_tasks", names)


class DelegationGateTests(unittest.TestCase):
    def test_disabled_reports_the_flag(self):
        inst = _agent()
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", False):
            out = inst._run_delegation("delegate_task", {"task": "x"})
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("AI_AGENT_ORCHESTRATION", out)

    def test_local_only_is_refused_before_touching_the_backend(self):
        inst = _agent()
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                mock.patch.object(agent_mod.AgentMode, "_mode",
                                  return_value="local"), \
                mock.patch.object(agent_mod.AgentMode,
                                  "_backend_obj") as backend_obj:
            out = inst._run_delegation("delegate_task", {"task": "x"})
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("cloud", out)
        backend_obj.assert_not_called()

    def test_no_backend_is_refused(self):
        inst = _agent()
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                mock.patch.object(agent_mod.AgentMode, "_mode",
                                  return_value="cloud"), \
                mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                  return_value=None):
            out = inst._run_delegation("delegate_task", {"task": "x"})
        self.assertIn("unavailable", out)

    def test_offline_is_refused(self):
        inst = _agent()
        be = mock.Mock()
        be.online.return_value = False
        be.usable.return_value = ["gemini"]
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                mock.patch.object(agent_mod.AgentMode, "_mode",
                                  return_value="cloud"), \
                mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                  return_value=be):
            out = inst._run_delegation("delegate_task", {"task": "x"})
        self.assertIn("network", out)
        be.step.assert_not_called()

    def test_no_usable_provider_is_refused(self):
        inst = _agent()
        be = mock.Mock()
        be.online.return_value = True
        be.usable.return_value = []
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                mock.patch.object(agent_mod.AgentMode, "_mode",
                                  return_value="cloud"), \
                mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                  return_value=be):
            out = inst._run_delegation("delegate_task", {"task": "x"})
        self.assertIn("no usable cloud provider", out)


class DelegationRunTests(unittest.TestCase):
    def test_single_task_runs_one_readonly_worker(self):
        result = WorkerResult(task="find x", ok=True, text="found it",
                              steps=2, usage={"total_tokens": 7})
        with mock.patch("core.orchestrator.run_worker",
                        return_value=result) as worker:
            inst = _agent()
            be = _cloud_backend()
            with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                    mock.patch.object(agent_mod.AgentMode, "_mode",
                                      return_value="cloud"), \
                    mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                      return_value=be):
                out = inst._run_delegation("delegate_task",
                                          {"task": "find x",
                                           "role": "researcher"})

        self.assertIn("OK", out)
        self.assertIn("found it", out)
        self.assertEqual(worker.call_args.args[0], "find x")
        kw = worker.call_args.kwargs
        self.assertIs(kw["backend"], be)
        self.assertIn("researcher", kw["system"])
        # Workers never see the delegation tools or write/shell tools.
        tool_names = set(kw["tool_map"])
        self.assertNotIn("delegate_task", tool_names)
        self.assertNotIn("write_file", tool_names)
        self.assertIn("read_file", tool_names)

    def test_parallel_tasks_use_run_many_and_keep_order(self):
        results = [
            WorkerResult(task="a", ok=True, text="A"),
            WorkerResult(task="b", ok=False, error="bad"),
        ]
        with mock.patch("core.orchestrator.run_many",
                        return_value=results) as many:
            inst = _agent()
            be = _cloud_backend()
            with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                    mock.patch.object(agent_mod.AgentMode, "_mode",
                                      return_value="cloud"), \
                    mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                      return_value=be):
                out = inst._run_delegation("delegate_tasks",
                                          {"tasks": ["a", "b"]})

        self.assertEqual(many.call_args.args[0], ["a", "b"])
        self.assertIn("[worker 1/2] OK", out)
        self.assertIn("A", out)
        self.assertIn("[worker 2/2] FAILED", out)
        self.assertIn("bad", out)

    def test_non_string_tasks_refused_before_running(self):
        with mock.patch("core.orchestrator.run_many") as many:
            inst = _agent()
            be = _cloud_backend()
            with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                    mock.patch.object(agent_mod.AgentMode, "_mode",
                                      return_value="cloud"), \
                    mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                      return_value=be):
                out = inst._run_delegation(
                    "delegate_tasks", {"tasks": ["ok", {"bad": 1}]})
        self.assertIn("list of strings", out)
        many.assert_not_called()

    def test_too_many_tasks_refused_before_running(self):
        with mock.patch("core.orchestrator.run_many") as many:
            inst = _agent()
            be = _cloud_backend()
            with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                    mock.patch.object(agent_mod.AgentMode, "_mode",
                                      return_value="cloud"), \
                    mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                      return_value=be):
                out = inst._run_delegation(
                    "delegate_tasks", {"tasks": ["a", "b", "c", "d", "e"]})
        self.assertIn("at most", out)
        many.assert_not_called()


class _Step:
    def __init__(self, text="", tool_calls=None, usage=None, reasoning=""):
        self.text = text
        self.tool_calls = tool_calls or []
        self.usage = usage if usage is not None else {}
        self.reasoning = reasoning


class ScriptedBackend:
    """A cloud backend that answers with scripted steps, no network."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def online(self):
        return True

    def usable(self):
        return ["gemini"]

    def step(self, *, system, messages, tools, max_tokens=None):
        self.seen.append(list(messages))
        return self.steps.pop(0) if self.steps else _Step(text="(done)")


class EndToEndDelegationTests(unittest.TestCase):
    def test_single_worker_loop_runs_through_the_real_orchestrator(self):
        be = ScriptedBackend([
            _Step(tool_calls=[{"function": {
                "name": "no_such_tool", "arguments": {"x": 1}}}]),
            _Step(text="finished"),
        ])
        inst = _agent()
        with mock.patch.object(config, "ORCHESTRATION_ENABLED", True), \
                mock.patch.object(agent_mod.AgentMode, "_mode",
                                  return_value="cloud"), \
                mock.patch.object(agent_mod.AgentMode, "_backend_obj",
                                  return_value=be):
            out = inst._run_delegation("delegate_task", {"task": "go"})

        self.assertIn("OK", out)
        self.assertIn("finished", out)
        # Two steps: the refused tool call, then the final answer.
        self.assertEqual(len(be.seen), 2)
        fed = [m for m in be.seen[1] if m.get("role") == "tool_result"]
        self.assertIn("not allowed for workers", fed[-1]["text"])


class ExecuteToolInterceptionTests(unittest.TestCase):
    def _bare(self, delegate_result="WORKER DONE"):
        inst = object.__new__(agent_mod.AgentMode)
        inst._turn_tools = []
        inst._turn_errors = 0
        inst._guard_result = lambda name, text: text
        inst._run_delegation = lambda name, args: delegate_result
        return inst

    def test_delegate_is_intercepted_and_not_cached(self):
        inst = self._bare()
        out = inst._execute_tool("delegate_task", {"task": "x"})
        self.assertEqual(out, "WORKER DONE")
        self.assertEqual(inst._turn_tools, ["delegate_task"])
        self.assertEqual(inst._turn_errors, 0)

    def test_json_string_args_are_parsed_before_dispatch(self):
        seen = {}

        def run(name, args):
            seen.update(args)
            return "ok"

        inst = self._bare()
        inst._run_delegation = run
        inst._execute_tool("delegate_task", '{"task": "from json"}')
        self.assertEqual(seen, {"task": "from json"})

    def test_error_result_increments_the_error_count(self):
        inst = self._bare(delegate_result="Error: no cloud")
        out = inst._execute_tool("delegate_tasks", {"tasks": ["a", "b"]})
        self.assertTrue(out.startswith("Error:"))
        self.assertEqual(inst._turn_errors, 1)

    def test_exception_becomes_an_error_result_not_a_raise(self):
        def boom(name, args):
            raise RuntimeError("kaboom")

        inst = self._bare()
        inst._run_delegation = boom
        out = inst._execute_tool("delegate_task", {"task": "x"})
        self.assertIn("RuntimeError", out)
        self.assertEqual(inst._turn_errors, 1)


if __name__ == "__main__":
    unittest.main()
