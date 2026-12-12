"""R46 judgment layer — tiers, confirm tokens, write+run, noticing
importance, decision rules in _base.

Run:  sh tests/run.sh -p "test_judgment_r46.py"
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from _harness import bootstrap

bootstrap()

_TMP = tempfile.mkdtemp(prefix="ai-agent-test-r46-")
os.environ["CONFIRM_PENDING_PATH"] = str(Path(_TMP) / "confirm.json")
from core import memorygate as _mg  # noqa: E402
_mg.EVIDENCE_PATH = Path(_TMP) / "evidence.jsonl"
os.environ["CONFIRM_EVIDENCE_PATH"] = str(_mg.EVIDENCE_PATH)

from core import judgment, noticing  # noqa: E402


def _owner(text):
    with open(os.environ["CONFIRM_EVIDENCE_PATH"], "a",
              encoding="utf-8") as f:
        f.write(json.dumps(
            {"ts": datetime.now(timezone.utc).isoformat(),
             "kind": "owner", "text": text}, ensure_ascii=False) + "\n")


class Tiers(unittest.TestCase):
    def test_parallel_read_only(self):
        self.assertTrue(judgment.parallel_safe(
            ["read_file", "finance_balance"]))
        for bad in ("finance_delete", "speak", "screen_look",
                    "set_alarm", "set_routine", "write_file",
                    "memory_forget", "habit_delete", "unknown_tool"):
            self.assertFalse(
                judgment.parallel_safe(["read_file", bad]), bad)

    def test_all_baseline_tools_tiered(self):
        from tools.audit import _BASELINE_TOOLS
        for n in _BASELINE_TOOLS:
            self.assertIn(n, judgment.TOOL_TIERS, n)
        self.assertEqual(len(_BASELINE_TOOLS), 51)


class ConfirmToken(unittest.TestCase):
    def setUp(self):
        _mg.EVIDENCE_PATH = Path(_TMP) / "evidence.jsonl"
        Path(os.environ["CONFIRM_PENDING_PATH"]).unlink(missing_ok=True)
        Path(os.environ["CONFIRM_EVIDENCE_PATH"]).unlink(missing_ok=True)

    def test_no_token_no_delete(self):
        self.assertFalse(judgment.verify(
            "finance_delete", {"tx_id": 1, "amount": 5}))

    def test_original_request_is_not_confirm(self):
        _owner("နောက်ဆုံး စာရင်း ဖျက်ပါ")
        judgment.issue("finance_delete", {"tx_id": 1, "amount": 5})
        # model calls again same turn — still refused
        self.assertFalse(judgment.verify(
            "finance_delete", {"tx_id": 1, "amount": 5}))

    def test_owner_confirm_after_issue_single_use(self):
        judgment.issue("finance_delete", {"tx_id": 1, "amount": 5})
        _owner("ဟုတ်ကဲ့ ဖျက်ပါ")
        self.assertTrue(judgment.verify(
            "finance_delete", {"tx_id": 1, "amount": 5},
            consume=False))
        self.assertTrue(judgment.verify(
            "finance_delete", {"tx_id": 1, "amount": 5}))
        self.assertFalse(judgment.verify(
            "finance_delete", {"tx_id": 1, "amount": 5}))

    def test_binding_and_negation(self):
        judgment.issue("habit_delete", {"match": "x"})
        _owner("မဖျက်ဘူး ထားလိုက်ပါ")
        self.assertFalse(judgment.verify(
            "habit_delete", {"match": "x"}))
        _owner("အတည်ပြုတယ် ဖျက်ပါ")
        self.assertFalse(judgment.verify(
            "habit_delete", {"match": "y"}))
        self.assertTrue(judgment.verify(
            "habit_delete", {"match": "x"}))

    def test_request_or_verify_asks_first(self):
        refusal = judgment.request_or_verify(
            "habit_delete", {"match": "z"}, "ဖျက်မလား?")
        self.assertIn("အတည်ပြုချက်", refusal)
        _owner("အတည်ပြုတယ်")
        self.assertIsNone(judgment.request_or_verify(
            "habit_delete", {"match": "z"}, "ဖျက်မလား?"))

    def test_check_tool_gate(self):
        self.assertIsNotNone(judgment.check_tool(
            "finance_delete", {"tx_id": 9, "amount": 1}))
        self.assertIsNone(judgment.check_tool("read_file", {}))
        self.assertIsNone(judgment.check_tool(
            "memory_forget", {"match": "a"}))
        self.assertIsNotNone(judgment.check_tool(
            "memory_forget", {"match": "a", "include_identity": True}))


class WriteRunGuard(unittest.TestCase):
    def setUp(self):
        _mg.EVIDENCE_PATH = Path(_TMP) / "evidence.jsonl"
        Path(os.environ["CONFIRM_EVIDENCE_PATH"]).unlink(missing_ok=True)
        judgment._written.clear()

    def test_fresh_file_needs_owner_word(self):
        _owner("script တစ်ခု ရေးပေး")
        judgment.record_written("/tmp/fresh_r46.py")
        self.assertIsNotNone(judgment.run_guard("/tmp/fresh_r46.py"))
        _owner("အတည်ပြုတယ်")
        self.assertIsNone(judgment.run_guard("/tmp/fresh_r46.py"))

    def test_owner_asked_run_and_old_files_pass(self):
        _owner("ရေးပြီး run ကြည့်ပါ")
        judgment.record_written("/tmp/fresh2_r46.py")
        self.assertIsNone(judgment.run_guard("/tmp/fresh2_r46.py"))
        self.assertIsNone(judgment.run_guard("/tmp/never_written.py"))


class NoticingImportance(unittest.TestCase):
    def test_deadline_first_in_digest(self):
        now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        snap = {
            "kind": "nyi-bridge-snapshot",
            "exportedAt": now.isoformat(),
            "totals": {"walletsTotal": 1, "receivable": 0,
                       "payable": 0, "netWorth": 1},
            "months": [], "goals": [],
            "debts": [{"person": "A", "direction": "i_owe",
                       "remaining": 100, "dueDate": "2027-06-01"},
                      {"person": "B", "direction": "i_owe",
                       "remaining": 100, "dueDate": "2026-12-13"}],
            "recentTransactions": [
                {"date": "2026-12-12", "type": "expense",
                 "amount": 5, "category": "x", "note": ""}],
        }
        p = Path(_TMP) / "snap.json"
        p.write_text(json.dumps(snap), encoding="utf-8")
        os.environ["FINANCE_SNAPSHOT_PATH"] = str(p)
        try:
            digest = noticing.build_digest(now)
        finally:
            del os.environ["FINANCE_SNAPSHOT_PATH"]
        lines = digest.splitlines()
        self.assertIn("B", lines[0])          # due tomorrow first
        self.assertLess(digest.index("B"), digest.index("A"))


class PromptRules(unittest.TestCase):
    def test_decision_rules_in_every_tier(self):
        from core import prompts
        prompts.clear_cache()
        for tier in prompts.TIERS:
            text = prompts.load_prompt(tier)
            self.assertIn("JUDGMENT", text, tier)
            self.assertIn("deadline > money", text, tier)


if __name__ == "__main__":
    unittest.main()
