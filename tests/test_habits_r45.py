"""R45 habit learning guardrails."""
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from _harness import bootstrap

bootstrap()

import config
from core import habits, memorygate

D0 = date(2026, 12, 1)
PATTERN = "မနက် ဈေးဝယ်စာရင်း မေးတတ်တယ်"


class Habits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "HABITS_PATH": str(root / "habits.json"),
            "NOTICING_LOG_PATH": str(root / "log.json"),
        })
        self.env.start()
        self._saved = {n: getattr(memorygate, n) for n in (
            "MEMORY_DIR", "ENTRIES_PATH", "EVIDENCE_PATH", "AUDIT_PATH")}
        memorygate.MEMORY_DIR = root / "memory"
        memorygate.ENTRIES_PATH = memorygate.MEMORY_DIR / "entries.json"
        memorygate.EVIDENCE_PATH = root / "evidence.jsonl"
        memorygate.AUDIT_PATH = root / "audit.jsonl"
        self._enabled = config.MEMORY_PROPOSALS_ENABLED
        config.MEMORY_PROPOSALS_ENABLED = True

    def tearDown(self):
        config.MEMORY_PROPOSALS_ENABLED = self._enabled
        for n, v in self._saved.items():
            setattr(memorygate, n, v)
        self.env.stop()
        self.tmp.cleanup()

    def _observe3(self):
        for i in range(3):
            h = habits.observe(PATTERN, day=D0 + timedelta(days=i))
        return h

    def test_three_distinct_days_required(self):
        h = habits.observe(PATTERN, day=D0)
        h = habits.observe(PATTERN, day=D0)  # same day: still 1
        self.assertEqual(len(h["observations"]), 1)
        self.assertEqual(h["status"], "candidate")
        h = habits.observe(PATTERN, day=D0 + timedelta(days=1))
        self.assertEqual(h["status"], "candidate")
        h = habits.observe(PATTERN, day=D0 + timedelta(days=2))
        self.assertEqual(h["status"], "quarantine")
        gated = [e for e in memorygate.list_entries()
                 if e["key"].startswith("habit-")]
        self.assertEqual(len(gated), 1)
        self.assertEqual(gated[0]["status"], "quarantine")
        self.assertIn("2026-12-01", gated[0]["text"])

    def test_promotion_after_quarantine_still_observed(self):
        self._observe3()  # quarantine since Dec 3
        habits.observe(PATTERN, day=D0 + timedelta(days=13))
        out = habits.sweep(D0 + timedelta(days=17))  # 14d served
        self.assertEqual(len(out["promoted"]), 1)
        self.assertEqual(habits.active_habits()[0]["text"], PATTERN)
        gated = [e for e in memorygate.list_entries()
                 if e["key"].startswith("habit-")]
        self.assertEqual(gated[0]["status"], "active")

    def test_no_promotion_if_pattern_stopped(self):
        self._observe3()
        out = habits.sweep(D0 + timedelta(days=30))
        self.assertEqual(out["promoted"], [])

    def test_owner_confirm_promotes_now(self):
        self._observe3()
        h = habits.confirm("ဈေးဝယ်")
        self.assertEqual(h["status"], "active")

    def test_sensitive_and_secret_refused(self):
        for bad in ("wife နဲ့ ရန်ဖြစ်တတ်တယ်", "health ဆေးသောက်တတ်တယ်",
                    "နိုင်ငံရေး အမြင် ပြင်းတယ်",
                    "key sk-1234567890abcdefghij သုံးတတ်တယ်"):
            with self.assertRaises(habits.HabitError):
                habits.observe(bad, day=D0)
        self.assertEqual(habits.list_habits(), [])

    def test_decay_on_contradiction_and_unseen(self):
        self._observe3()
        habits.observe(PATTERN, day=D0 + timedelta(days=5),
                       contradicts=True)
        h = habits.observe(PATTERN, day=D0 + timedelta(days=6),
                           contradicts=True)
        self.assertEqual(h["status"], "decayed")
        gated = [e for e in memorygate.list_entries()
                 if e["key"].startswith("habit-")]
        self.assertEqual(gated[0]["status"], "killed")
        habits.observe("ညနေ လမ်းလျှောက်တတ်တယ်", day=D0)
        out = habits.sweep(D0 + timedelta(days=46))
        self.assertEqual(len(out["decayed"]), 1)

    def test_cap_evicts_candidates_not_active(self):
        self._observe3()
        habits.confirm("ဈေးဝယ်")
        for i in range(35):
            habits.observe(f"pattern number {i} daily",
                           day=D0 + timedelta(days=i % 5))
        items = habits.list_habits()
        self.assertLessEqual(len(items), habits.MAX_HABITS)
        self.assertEqual(len(habits.active_habits()), 1)

    def test_extract_strips_marker_and_records(self):
        spoken = f"မင်္ဂလာပါ အကို။\nHABIT: {PATTERN}"
        cleaned = habits.extract_and_record(spoken, day=D0)
        self.assertEqual(cleaned, "မင်္ဂလာပါ အကို။")
        self.assertEqual(len(habits.list_habits()), 1)

    def test_prompt_block_and_tools(self):
        self._observe3()
        habits.confirm("ဈေးဝယ်")
        block = habits.prompt_block(D0 + timedelta(days=3))
        self.assertIn(PATTERN, block)
        self.assertIn("HABIT:", block)
        from tools import ALL_TOOLS
        names = [t.__name__ for t in ALL_TOOLS]
        for n in ("habit_observe", "habit_list", "habit_confirm",
                  "habit_delete"):
            self.assertIn(n, names)
        self.assertEqual(len(ALL_TOOLS), 51)
        from tools.habit_tools import habit_list, habit_delete
        self.assertIn(PATTERN, habit_list())
        # R46: habit_delete asks first (machine confirm)
        ask = habit_delete("ဈေးဝယ်")
        self.assertIn("အတည်ပြုချက်", ask)
        from core import memorygate as _mg
        _mg.record_evidence("owner", "အတည်ပြုတယ် ဖျက်ပါ")
        habit_delete("ဈေးဝယ်")
        self.assertEqual(habits.list_habits(), [])

    def test_forget_spans_habits(self):
        habits.observe(PATTERN, day=D0)
        removed = habits.forget_match("ဈေးဝယ်")
        self.assertEqual(len(removed), 1)
        self.assertEqual(habits.list_habits(), [])


if __name__ == "__main__":
    unittest.main()
