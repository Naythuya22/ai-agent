"""R44 memory unification — audit fixes (2026-12-12).

Pins: (1) memory_write fact path goes through the gate (inference
quarantines, owner+evidence activates — no bypass, reflect included
by construction); (2) memory_forget spans legacy + gated + noticing,
identity only on explicit request; (3) facts/topics/projects caps
with importance/recency eviction, identity/preferences never evicted;
(4) secret scan on add_fact / gate propose / evidence owner text;
(5) audit no longer claims vector_memory gap, gated stats included.

Run:  sh tests/run.sh -p "test_memory_r44.py"
"""
from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

from _harness import bootstrap

bootstrap()

_TMP = tempfile.mkdtemp(prefix="ai-agent-test-r44-")
os.environ["HOME"] = _TMP
os.environ["NOTICING_LOG_PATH"] = str(Path(_TMP) / "noticing-log.json")

import memory as _mem_mod  # noqa: E402

_mem_mod.MEMORY_DIR = Path(_TMP) / ".ai-agent"
_mem_mod.MEMORY_FILE = _mem_mod.MEMORY_DIR / "memory.json"

from core import memorygate, noticing  # noqa: E402

memorygate.MEMORY_DIR = Path(_TMP) / ".ai-agent" / "memory"
memorygate.ENTRIES_PATH = memorygate.MEMORY_DIR / "entries.json"
memorygate.EVIDENCE_PATH = Path(_TMP) / ".ai-agent" / "memory-evidence.jsonl"
memorygate.AUDIT_PATH = Path(_TMP) / ".ai-agent" / "memory-audit.jsonl"

import config  # noqa: E402
from tools import audit as audit_tool  # noqa: E402
from tools import memory as M  # noqa: E402

SECRET = "sk-" + "a" * 32


class R44Base(unittest.TestCase):
    def setUp(self):
        # re-pin: other suites redirect gate paths module-wide
        _mem_mod.MEMORY_DIR = Path(_TMP) / ".ai-agent"
        _mem_mod.MEMORY_FILE = _mem_mod.MEMORY_DIR / "memory.json"
        memorygate.MEMORY_DIR = Path(_TMP) / ".ai-agent" / "memory"
        memorygate.ENTRIES_PATH = memorygate.MEMORY_DIR / "entries.json"
        memorygate.EVIDENCE_PATH = (Path(_TMP) / ".ai-agent"
                                    / "memory-evidence.jsonl")
        memorygate.AUDIT_PATH = (Path(_TMP) / ".ai-agent"
                                 / "memory-audit.jsonl")
        os.environ["NOTICING_LOG_PATH"] = str(
            Path(_TMP) / "noticing-log.json")
        for p in (_mem_mod.MEMORY_FILE, memorygate.ENTRIES_PATH,
                  memorygate.EVIDENCE_PATH, memorygate.AUDIT_PATH,
                  Path(os.environ["NOTICING_LOG_PATH"])):
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                p.unlink()
        self._saved = config.MEMORY_PROPOSALS_ENABLED
        config.MEMORY_PROPOSALS_ENABLED = True
        self.mem = _mem_mod.Memory()
        self.mem.save()

    def tearDown(self):
        config.MEMORY_PROPOSALS_ENABLED = self._saved


class GateRouting(R44Base):
    def test_inference_fact_quarantines_not_active(self):
        out = M.memory_write("owner probably likes tea", "fact")
        self.assertIn("UNVERIFIED", out)
        entries = memorygate.list_entries()
        self.assertEqual([e["status"] for e in entries], ["quarantine"])
        # and it did NOT land in legacy facts (no bypass)
        self.assertEqual(_mem_mod.Memory.load().data["facts"], [])

    def test_owner_evidence_fact_goes_active(self):
        memorygate.record_evidence("owner", "ငါ လက်ဖက်ရည် ကြိုက်တယ်")
        out = M.memory_write("owner likes tea", "fact",
                             source_kind="owner",
                             evidence="လက်ဖက်ရည် ကြိုက်တယ်")
        self.assertIn("Wrote fact:", out)
        self.assertEqual(memorygate.list_entries()[0]["status"], "active")

    def test_owner_without_evidence_quarantines(self):
        out = M.memory_write("owner likes coffee", "fact",
                             source_kind="owner", evidence="never said")
        self.assertIn("UNVERIFIED", out)


class ForgetAllStores(R44Base):
    def test_forget_spans_three_stores_identity_kept(self):
        self.mem.add_fact("zebra legacy fact")
        memorygate.record_evidence("owner", "zebra owner words here")
        M.memory_write("zebra gated fact", "fact", source_kind="owner",
                       evidence="zebra owner words")
        noticing.record(date(2026, 12, 12), "zebra noticing text")
        self.mem.set_identity("rule_x", "zebra rule stays")
        out = M.memory_forget("zebra")
        self.assertIn("Removed 3", out)
        self.assertEqual(_mem_mod.Memory.load().data["facts"], [])
        self.assertEqual(memorygate.list_entries(), [])
        self.assertEqual(noticing.entries(), [])
        # identity untouched by default
        self.assertIn("rule_x",
                      _mem_mod.Memory.load().data["identity"])
        # evidence log scrubbed of the forgotten text
        ev = memorygate.EVIDENCE_PATH.read_text(encoding="utf-8") \
            if memorygate.EVIDENCE_PATH.exists() else ""
        self.assertNotIn("zebra", ev)

    def test_forget_identity_only_when_explicit(self):
        self.mem.set_identity("rule_y", "walrus rule")
        self.assertEqual(M.memory_forget("walrus"), "no matches")
        # R46: identity forget asks first (machine confirm)
        ask = M.memory_forget("walrus", include_identity=True)
        self.assertIn("အတည်ပြုချက်", ask)
        memorygate.record_evidence("owner", "အတည်ပြုတယ် ဖျက်ပါ")
        out = M.memory_forget("walrus", include_identity=True)
        self.assertIn("identity:", out)
        self.assertNotIn("rule_y",
                         _mem_mod.Memory.load().data["identity"])


class Caps(R44Base):
    def test_facts_cap_evicts_old_unimportant_keeps_protected(self):
        m = self.mem
        m.data["facts"] = [
            {"text": f"fact {i}", "source": "manual",
             "ts": f"2026-01-{(i % 28) + 1:02d}T00:00:{i % 60:02d}"}
            for i in range(_mem_mod.MAX_FACTS + 10)]
        m.data["facts"][0]["importance"] = 9       # protected, oldest
        m.data["facts"][1]["source"] = "preference"  # protected
        m.save()
        ok, _ = m.add_fact("brand new fact")
        self.assertTrue(ok)
        facts = _mem_mod.Memory.load().data["facts"]
        self.assertLessEqual(len(facts), _mem_mod.MAX_FACTS)
        texts = [f["text"] for f in facts]
        self.assertIn("fact 0", texts)   # importance protected
        self.assertIn("fact 1", texts)   # preference protected
        self.assertIn("brand new fact", texts)

    def test_topics_and_projects_capped(self):
        for i in range(_mem_mod.MAX_TOPICS + 5):
            ok, _ = self.mem.add_topic(f"topic {i}")
            self.assertTrue(ok)
        self.assertEqual(
            len(_mem_mod.Memory.load().data["recent_topics"]),
            _mem_mod.MAX_TOPICS)
        for i in range(_mem_mod.MAX_PROJECTS + 5):
            ok, _ = self.mem.add_project(f"/tmp/p{i}")
            self.assertTrue(ok)
        self.assertEqual(
            len(_mem_mod.Memory.load().data["active_projects"]),
            _mem_mod.MAX_PROJECTS)


class SecretScan(R44Base):
    def test_add_fact_refuses_secret(self):
        ok, reason = self.mem.add_fact(f"the key is {SECRET}")
        self.assertFalse(ok)
        self.assertEqual(reason, "secret")

    def test_memory_write_refuses_secret(self):
        out = M.memory_write(f"token {SECRET}", "fact")
        self.assertIn("secret", out)

    def test_gate_propose_refuses_secret(self):
        with self.assertRaises(memorygate.MemoryGateError):
            memorygate.propose("k", f"key {SECRET}", "inference")

    def test_evidence_owner_text_redacted(self):
        memorygate.record_evidence("owner", f"my key {SECRET} ok")
        ev = memorygate.EVIDENCE_PATH.read_text(encoding="utf-8")
        self.assertNotIn(SECRET, ev)
        self.assertIn("[redacted]", ev)


class AuditTruth(R44Base):
    def test_no_vector_memory_gap_and_gated_stats(self):
        self.assertNotIn("vector_memory", audit_tool._DECLARED_GAPS)
        memorygate.record_evidence("owner", "audit zebra words here")
        M.memory_write("audit gated fact", "fact", source_kind="owner",
                       evidence="audit zebra words")
        # audit reads HOME/.ai-agent — point it at the temp tree
        saved = audit_tool._HOME
        audit_tool._HOME = Path(_TMP)
        audit_tool._MEMORY_FILE = _mem_mod.MEMORY_FILE
        try:
            stats = audit_tool._memory_stats()
            report = audit_tool.self_audit()
            caps = audit_tool.capability_list()
        finally:
            audit_tool._HOME = saved
        self.assertEqual(stats["gated_active"], 1)
        self.assertIn("gated_active=1", report)
        self.assertIn("memory_search: yes", caps)
        self.assertNotIn("vector_memory: not implemented", caps)


if __name__ == "__main__":
    unittest.main()
