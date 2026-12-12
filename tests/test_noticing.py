"""R43 proactive noticing guardrails."""
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from core import noticing, routines


def _snapshot(age_hours=1):
    ts = datetime.now(timezone.utc) - timedelta(hours=age_hours)
    return {
        "kind": "nyi-bridge-snapshot",
        "exportedAt": ts.isoformat(),
        "totals": {"walletsTotal": 2000000, "receivable": 0,
                   "payable": 6412000, "netWorth": -4412000},
        "months": [{"month": "2026-12", "income": 1900000,
                    "expense": 6135000, "net": -4235000}],
        "debts": [{"direction": "i_owe", "person": "ကိုမျိုး",
                   "remaining": 500000, "principal": 500000,
                   "dueDate": "2026-12-15"}],
        "goals": [],
        "recentTransactions": [{"date": "2026-12-11", "type": "expense",
                                "amount": 30000, "category": "ဆီဖိုး/ခရီး",
                                "note": ""}],
    }


class Noticing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {
            "NOTICING_LOG_PATH": str(Path(self.tmp.name) / "log.json"),
            "FINANCE_SNAPSHOT_PATH": str(Path(self.tmp.name) / "snap.json"),
        })
        self.env.start()
        Path(self.tmp.name, "snap.json").write_text(
            json.dumps(_snapshot(), ensure_ascii=False), encoding="utf-8")
        self.now = datetime(2026, 12, 12, 6, 30)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_prompt_has_silence_instruction_and_evidence(self):
        block = noticing.prompt_block(self.now)
        self.assertIn("add NOTHING extra", block)
        self.assertIn("never invented", block)
        self.assertIn(noticing.MARKER, block)
        self.assertIn("6,412,000", block)  # real number from data
        self.assertIn("2026-12-15", block)

    def test_wake_prompt_carries_block_other_kinds_do_not(self):
        self.assertIn("Proactive noticing",
                      routines.compose_prompt("wake", self.now))
        self.assertNotIn("Proactive noticing",
                         routines.compose_prompt("lunch", self.now))

    def test_one_per_day_dedupe(self):
        self.assertTrue(noticing.record(date(2026, 12, 12), "တစ်ခုခု"))
        self.assertFalse(noticing.record(date(2026, 12, 12), "နောက်တစ်ခု"))
        # R45: noticing silent today, habit block still rides along
        block = noticing.prompt_block(self.now)
        self.assertNotIn("Proactive noticing", block)
        self.assertIn("Habit learning", block)

    def test_off_switch(self):
        noticing.set_enabled(False)
        self.assertEqual(noticing.prompt_block(self.now), "")
        noticing.set_enabled(True)
        self.assertIn("Proactive noticing", noticing.prompt_block(self.now))

    def test_stale_snapshot_no_finance(self):
        Path(self.tmp.name, "snap.json").write_text(
            json.dumps(_snapshot(age_hours=72), ensure_ascii=False),
            encoding="utf-8")
        self.assertEqual(noticing.finance_digest(self.now), "")

    def test_feedback_fed_back(self):
        noticing.record(date(2026, 12, 11), "အကြွေး နီးပြီ")
        noticing.set_feedback("wrong")
        block = noticing.prompt_block(self.now)
        self.assertIn("အကြွေး နီးပြီ", block)
        self.assertIn("မှားတယ်", block)

    def test_compose_records_noticing_once(self):
        class FakeStep:
            text = ("အကို မင်္ဂလာနံနက်ခင်းပါ။ " + noticing.MARKER +
                    " ပေးစရာ ၆,၄၁၂,၀၀၀ ကျပ် ကျန်နေတယ်။")
        class FakeBackend:
            def step(self, **kw):
                return FakeStep()
        text = routines.compose_line("wake", self.now,
                                     backend=FakeBackend())
        self.assertIn(noticing.MARKER, text)
        self.assertTrue(noticing.said_on(date(2026, 12, 12)))
        # second compose same day: prompt carries no noticing block
        self.assertNotIn("Proactive noticing",
                         routines.compose_prompt("wake", self.now))

    def test_tools(self):
        from tools.noticing_tools import proactive_feedback, proactive_toggle
        self.assertIn("ပိတ်", proactive_toggle(False))
        self.assertFalse(noticing.is_enabled())
        proactive_toggle(True)
        self.assertIn("မရှိသေး", proactive_feedback("wrong"))
        noticing.record(date(2026, 12, 12), "စမ်း")
        self.assertIn("မှတ်ထားပြီ", proactive_feedback("useful"))


if __name__ == "__main__":
    unittest.main()
