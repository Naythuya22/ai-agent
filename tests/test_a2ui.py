"""A2UI-lite Stage 2 tests. Run: python3 -m unittest tests.test_a2ui"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import a2ui
from tools import finance

SNAPSHOT = {
    "kind": "nyi-bridge-snapshot",
    "exportedAt": "2026-12-11T09:00:00+00:00",
    "totals": {"walletsTotal": 2230000, "receivable": 50000,
               "payable": 20000, "netWorth": 2260000},
    "wallets": [{"name": "လက်ငွေ", "balance": 2000000},
                {"name": "KPay", "balance": 230000}],
    "months": [{"month": "2026-12", "income": 1900000, "expense": 5905000,
                "net": -4005000,
                "byUnit": [{"unit": "shop", "income": 400000,
                            "expense": 170000, "net": 230000}],
                "byCategory": [
                    {"category": "ဆီဖိုး/ခရီး", "kind": "expense",
                     "total": 1500000},
                    {"category": "မနက်ဈေးဖိုး", "kind": "expense",
                     "total": 170000},
                    {"category": "ဆိုင်ဝင်ငွေ", "kind": "income",
                     "total": 400000}]}],
    "debts": [{"person": "ကိုမျိုး", "direction": "i_owe", "principal": 30000,
               "remaining": 20000, "dueDate": "2026-12-20"},
              {"person": "ကိုနေအောင်", "direction": "owe_me",
               "principal": 50000, "remaining": 50000, "dueDate": None}],
    "goals": [{"name": "ချစ်သဲတုံးလေး", "target": 10000000, "saved": 2500000,
               "remaining": 7500000, "pct": 25, "done": False}],
    "recentTransactions": [
        {"id": 42, "date": "2026-12-11", "time": "16:17", "type": "expense", "category": "ဆီဖိုး/ခရီး",
         "wallet": "လက်ငွေ", "amount": 30000, "note": "ဆီဖိုး",
         "source": "nyi"},
        {"id": 41, "date": "2026-12-11", "time": "15:00", "type": "income", "category": "ဆိုင်ဝင်ငွေ",
         "wallet": "လက်ငွေ", "amount": 400000, "note": "",
         "source": "manual"}],
}


def run_tool(fn, *args):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "finance-snapshot.json"
        p.write_text(json.dumps(SNAPSHOT), encoding="utf-8")
        os.environ["FINANCE_SNAPSHOT_PATH"] = str(p)
        try:
            return fn(*args)
        finally:
            del os.environ["FINANCE_SNAPSHOT_PATH"]


class CardTests(unittest.TestCase):
    def setUp(self):
        a2ui.drain_cards()

    def test_balance_card_v2(self):
        card = a2ui.build_finance_balance_card(SNAPSHOT, "(snapshot: လတ်တလော)")
        ok, err = a2ui.validate_card(card)
        self.assertTrue(ok, err)
        self.assertEqual(card["v"], 2)
        self.assertEqual([b["action"] for b in card["buttons"]],
                         ["finance_month", "finance_debts", "finance_goals"])

    def test_v1_balance_still_valid(self):
        card = a2ui.build_finance_balance_card(SNAPSHOT, "")
        card["v"] = 1
        card["buttons"] = card["buttons"][:2]
        self.assertTrue(a2ui.validate_card(card)[0])

    def test_month_card_bars(self):
        card = a2ui.build_finance_month_card(SNAPSHOT["months"][0], "")
        self.assertTrue(a2ui.validate_card(card)[0])
        self.assertEqual(card["categories"][0]["pct"], 100)
        self.assertEqual(card["categories"][1]["pct"], 27)

    def test_debts_goals_recent_confirm_cards(self):
        for card in (a2ui.build_finance_debts_card(SNAPSHOT, ""),
                     a2ui.build_finance_goals_card(SNAPSHOT, ""),
                     a2ui.build_finance_recent_card(SNAPSHOT, ""),
                     a2ui.build_confirm_card("ဒီစာရင်း ဖျက်မလား?")):
            ok, err = a2ui.validate_card(card)
            self.assertTrue(ok, f"{card['type']}: {err}")
        recent = a2ui.build_finance_recent_card(SNAPSHOT, "")
        self.assertEqual(recent["rows"][0]["source"], "nyi")
        self.assertEqual(recent["rows"][0]["time"], "16:17")

    def test_rejects_bad_cards(self):
        base = a2ui.build_finance_month_card(SNAPSHOT["months"][0], "")
        for mutate in (
            lambda c: c.update(type="evil"),
            lambda c: c.update(v=3),
            lambda c: c.update(v=1),  # v1 month card never existed
            lambda c: c["buttons"].append(
                {"action": "run_shell", "label": "x"}),
            lambda c: c["buttons"][0].update(label="<script>"),
            lambda c: c.update(income="1900000"),
            lambda c: c["categories"][0].update(pct=101),
            lambda c: c["categories"][0].update(kind="evil"),
        ):
            bad = json.loads(json.dumps(base))
            mutate(bad)
            self.assertFalse(a2ui.validate_card(bad)[0])
            self.assertFalse(a2ui.emit_card(bad))
        confirm = a2ui.build_confirm_card("ဖျက်မလား?")
        confirm["buttons"] = confirm["buttons"][::-1]
        self.assertFalse(a2ui.validate_card(confirm)[0])
        self.assertEqual(a2ui.drain_cards(), [])

    def test_each_tool_emits_card_and_short_note(self):
        cases = [(finance.finance_balance, "finance_balance"),
                 (finance.finance_month, "finance_month"),
                 (finance.finance_debts, "finance_debts"),
                 (finance.finance_goals, "finance_goals"),
                 (finance.finance_recent, "finance_recent")]
        for fn, ctype in cases:
            text = run_tool(fn)
            cards = a2ui.drain_cards()
            self.assertEqual(len(cards), 1, ctype)
            self.assertEqual(cards[0]["type"], ctype)
            self.assertIn(a2ui.SHORT_NOTE, text)
            self.assertNotIn("finance_month\"", text)

    def test_missing_snapshot_no_card_no_note(self):
        os.environ["FINANCE_SNAPSHOT_PATH"] = "/nonexistent/x.json"
        try:
            text = finance.finance_month()
        finally:
            del os.environ["FINANCE_SNAPSHOT_PATH"]
        self.assertTrue(text.startswith("Error:"))
        self.assertNotIn(a2ui.SHORT_NOTE, text)
        self.assertEqual(a2ui.drain_cards(), [])


class DeleteTests(unittest.TestCase):
    def setUp(self):
        a2ui.drain_cards()

    def test_delete_last_emits_confirm_card_only(self):
        text = run_tool(finance.finance_delete_last)
        cards = a2ui.drain_cards()
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["type"], "confirm")
        self.assertIn("16:17", cards[0]["question"])
        self.assertIn("tx_id=42", text)
        self.assertIn("မဖျက်သေးဘူး", text)

    def test_delete_writes_request_and_validates(self):
        with tempfile.TemporaryDirectory() as td:
            inbox = Path(td) / "inbox"
            os.environ["FINANCE_INBOX_DIR"] = str(inbox)
            try:
                bad = run_tool(finance.finance_delete, 41, 400000)
                self.assertTrue(bad.startswith("Error:"))  # manual entry
                bad2 = run_tool(finance.finance_delete, 42, 1)
                self.assertTrue(bad2.startswith("Error:"))  # amount mismatch
                self.assertFalse(inbox.exists())
                # R46: no confirm token yet -> refused
                refused = run_tool(finance.finance_delete, 42, 30000)
                self.assertTrue(refused.startswith("Error:"))
                # card shown (token issued), owner taps ဖျက်မည်
                run_tool(finance.finance_delete_last)
                from core import memorygate as _mg
                _mg.record_evidence("owner", "ဟုတ်ကဲ့ ဖျက်ပါ")
                ok = run_tool(finance.finance_delete, 42, 30000)
            finally:
                del os.environ["FINANCE_INBOX_DIR"]
            self.assertIn("Finance app ဖွင့်", ok)
            files = list(inbox.glob("*.json"))
            self.assertEqual(len(files), 1)
            payload = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertEqual(payload["kind"], "nyi-delete")
            self.assertEqual(payload["txId"], 42)
            self.assertEqual(payload["amount"], 30000)


if __name__ == "__main__":
    unittest.main()
