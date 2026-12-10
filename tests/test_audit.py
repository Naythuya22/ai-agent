"""Log-stats regex in tools.audit must not invent errors from JSON bodies.

Session 2026-10-10: self_audit reported E=5 on the phone log tail while the
file contained zero bare ERROR lines. Every hit was either a JSON key
(`"error":` inside a 402 WARNING body) or a reflection note that quoted
`"Error: duplicate fact"`. The bare-token ERROR lines the logger itself
writes must still count.
"""
from __future__ import annotations

import unittest

from _harness import bootstrap

bootstrap()

import json  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import config  # noqa: E402
from tools import audit  # noqa: E402
from tools.audit import _ERR_RE, _WARN_RE  # noqa: E402


class ErrRegexTests(unittest.TestCase):
    def test_bare_error_tokens_still_count(self):
        for line in (
            "2026-10-10 ERROR   [MainThread] aiagent.server: boom",
            "2026-10-10 CRITICAL [MainThread] x",
            "2026-10-10 FATAL [MainThread] y",
            "2026-10-10 EXCEPTION [MainThread] z",
            "2026-10-10 TRACEBACK (most recent call last):",
        ):
            self.assertIsNotNone(_ERR_RE.search(line), msg=repr(line))

    def test_json_error_key_is_not_an_error(self):
        line = (
            'WARNING openrouter step failed (bad_response, status 402): '
            '{"error":{"message":"This request requires more credits"}}'
        )
        self.assertIsNone(_ERR_RE.search(line))
        # …but the WARNING itself still counts as a warning.
        self.assertIsNotNone(_WARN_RE.search(line))

    def test_quoted_error_message_is_not_an_error(self):
        line = (
            'reflect saved: The memory_write tool will return an '
            '"Error: duplicate fact" message'
        )
        self.assertIsNone(_ERR_RE.search(line))

    def test_e_slash_still_counts(self):
        # The compact syslog form "E/aiagent" / "W/aiagent" both scanners accept.
        self.assertIsNotNone(_ERR_RE.search("E/aiagent memory save failed"))
        self.assertIsNotNone(_WARN_RE.search("W/aiagent soft warning"))


class EvalHarnessProbeTests(unittest.TestCase):
    """The eval gap is derived from the tree, never declared.

    The hand-kept gap list claimed "eval_harness: not implemented"
    for months after Release 20 shipped eval/run_eval.py — the agent
    denied having the very harness its skill gate runs. In THIS tree
    the harness exists, so the audit must say so.
    """

    def test_harness_in_this_tree_is_not_a_gap(self):
        status = audit._eval_harness()
        self.assertTrue(status.endswith("cases"), status)
        self.assertNotIn("eval_harness", audit._gaps(status))
        self.assertNotIn("eval_harness", audit._collect()["gaps"])

    def test_capability_list_reports_it_as_present(self):
        out = audit.capability_list()
        self.assertIn("eval_harness: yes", out)
        self.assertNotIn("eval_harness: not implemented", out)

    def test_self_audit_reports_it_as_derived(self):
        out = audit.self_audit()
        self.assertIn("eval_harness: present", out)
        self.assertIn("derived", out)


class BaselineParityTests(unittest.TestCase):
    """_BASELINE_TOOLS is only a fallback — it must not drift from
    the live registry, or an import failure would silently shrink
    the agent's reported toolset (it once under-reported by 12,
    including the delegation lane)."""

    def test_baseline_tools_match_all_tools(self):
        from tools import ALL_TOOLS
        live = {t.__name__ for t in ALL_TOOLS
                if isinstance(getattr(t, "__name__", None), str)
                and not t.__name__.endswith("_TOOLS")}
        self.assertEqual(set(audit._BASELINE_TOOLS), live)
        self.assertEqual(set(audit._tool_names()), live)


class ContextWindowTests(unittest.TestCase):
    """The cloud model's number and the local engine's never merge.

    The old _context_window reported only the local 8000, which the
    agent then quoted as its window on 128K cloud turns.
    """

    def setUp(self):
        # Pin the learned-limit store to an empty temp file so the
        # registry's answers here are purely table-driven.
        from core import model_registry as MR
        self._mr = MR
        self._old_override = MR._PATH_OVERRIDE
        d = Path(tempfile.mkdtemp(prefix="audit-limits-"))
        MR._PATH_OVERRIDE = d / "model_limits.json"
        MR.reset_limits()

    def tearDown(self):
        MR = self._mr
        MR.reset_limits()
        MR._PATH_OVERRIDE = self._old_override
        MR.reset_limits()

    def _write_config(self, payload):
        d = Path(tempfile.mkdtemp(prefix="audit-config-"))
        p = d / "agent_config.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_no_config_means_active_unknown_not_local(self):
        missing = (Path(tempfile.mkdtemp(prefix="audit-config-"))
                   / "nope.json")
        with mock.patch.object(config, "keys_file", lambda: missing):
            ctx = audit._context_window()
        self.assertIn("active model: ?", ctx)
        # The local number survives only as its own labelled fact.
        self.assertIn("local engine: 8000 tokens", ctx)

    def test_configured_cloud_model_carries_its_source(self):
        p = self._write_config({
            "fallback": ["deepseek"],
            "providers": {"deepseek": {
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com/v1",
                "enabled": True}},
            "keys": {"deepseek": [{"key": "sk-test-12345678"}]},
        })
        with mock.patch.object(config, "keys_file", lambda: p):
            ctx = audit._context_window()
        # deepseek-chat resolves exactly from the registry table, and
        # the source label rides along so the number can be weighed.
        self.assertIn("deepseek-chat via deepseek: 64000 tokens", ctx)
        self.assertIn("(source: exact)", ctx)
        self.assertIn("local engine: 8000 tokens", ctx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
