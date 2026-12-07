"""Phase C: memory_search bridges memorygate ACTIVE entries.

One search surface for both stores — legacy facts/profile AND the
evidence-gated long-term memory. Quarantine must NOT surface as a
known fact; a broken gate must not break search (fail-open).

Run:  sh tests/run.sh -p "test_memory_search_bridge.py"
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _harness import bootstrap

bootstrap()

import config  # noqa: E402
from core import memorygate  # noqa: E402
from tools import memory as M  # noqa: E402
import memory as _mem_mod  # noqa: E402


class SearchBridgeBase(unittest.TestCase):
    def setUp(self):
        # Legacy memory store → temp file.
        self._tmp = Path(tempfile.mkdtemp(prefix="mem-search-bridge-"))
        self._saved_mem = (_mem_mod.MEMORY_DIR, _mem_mod.MEMORY_FILE)
        _mem_mod.MEMORY_DIR = self._tmp
        _mem_mod.MEMORY_FILE = self._tmp / "memory.json"
        _mem_mod.Memory().save()

        # memorygate → temp tree.
        self._saved_gate = {
            "MEMORY_DIR": memorygate.MEMORY_DIR,
            "ENTRIES_PATH": memorygate.ENTRIES_PATH,
            "EVIDENCE_PATH": memorygate.EVIDENCE_PATH,
            "AUDIT_PATH": memorygate.AUDIT_PATH,
        }
        memorygate.MEMORY_DIR = self._tmp / "gate" / "memory"
        memorygate.ENTRIES_PATH = memorygate.MEMORY_DIR / "entries.json"
        memorygate.EVIDENCE_PATH = self._tmp / "gate" / "memory-evidence.jsonl"
        memorygate.AUDIT_PATH = self._tmp / "gate" / "memory-audit.jsonl"
        self._saved_enabled = config.MEMORY_PROPOSALS_ENABLED
        config.MEMORY_PROPOSALS_ENABLED = True

        self.addCleanup(self._restore)

    def _restore(self):
        _mem_mod.MEMORY_DIR, _mem_mod.MEMORY_FILE = self._saved_mem
        for name, value in self._saved_gate.items():
            setattr(memorygate, name, value)
        config.MEMORY_PROPOSALS_ENABLED = self._saved_enabled

    def _active(self, key: str, text: str, evidence: str) -> dict:
        memorygate.record_evidence("owner", evidence)
        out = memorygate.propose(key, text, "owner", evidence=evidence)
        assert out.get("verdict") == "active", out
        return out["entry"]

    def _quarantine(self, key: str, text: str) -> dict:
        out = memorygate.propose(key, text, "inference",
                                 evidence="no such quote anywhere")
        assert out.get("verdict") == "quarantine", out
        return out["entry"]


class GatedSearchTests(SearchBridgeBase):
    def test_active_gated_entry_appears_in_search(self):
        self._active(
            "shell_state",
            "Shell commands are enabled on the phone",
            "shell ကို ဖွင့်ထားလိုက်ပြီ ကြာပြီ",
        )
        s = M.memory_search("shell commands")
        self.assertIn("gated:", s)
        self.assertIn("Shell commands are enabled", s)

    def test_gated_key_also_matches(self):
        self._active(
            "budget_limit",
            "Daily free credits are fifty",
            "free daily 50",
        )
        s = M.memory_search("budget_limit")
        self.assertIn("gated:", s)
        self.assertIn("budget_limit", s)

    def test_quarantine_never_surfaces_as_fact(self):
        self._quarantine("ghost_claim", "The agent once said something")
        s = M.memory_search("ghost_claim")
        # Either no matches, or at least not a bare gated hit for it.
        if s != "no matches":
            self.assertNotIn("gated: [ghost_claim]", s)
            self.assertNotIn("gated: The agent once said", s)

    def test_legacy_and_gated_both_hit(self):
        m = _mem_mod.Memory.load()
        m.add_fact("shell history lives in ~/.bash_history", source="manual")
        m.save()
        self._active(
            "shell_state",
            "Shell commands are enabled on the phone",
            "shell ကို ဖွင့်ထားလိုက်ပြီ",
        )
        s = M.memory_search("shell")
        self.assertIn("fact:", s)
        self.assertIn("gated:", s)

    def test_no_matches_when_both_stores_empty_of_query(self):
        self.assertEqual(M.memory_search("zzz-not-present"), "no matches")

    def test_broken_gate_fails_open(self):
        # Legacy hit must still work when the gate blows up.
        m = _mem_mod.Memory.load()
        m.add_fact("alpha project lives here", source="manual")
        m.save()
        memorygate.ENTRIES_PATH = self._tmp / "gate" / "missing-dir" / "x.json"
        # Force list_entries to fail by pointing at a directory-as-file.
        bad = self._tmp / "gate" / "bad-entries"
        bad.mkdir(parents=True, exist_ok=True)
        memorygate.ENTRIES_PATH = bad  # read_text on a dir → OSError
        s = M.memory_search("alpha project")
        self.assertIn("fact:", s)
        self.assertNotIn("Error:", s)


if __name__ == "__main__":
    unittest.main()
