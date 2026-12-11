import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import finance  # noqa: E402


def sample(exported_at):
    return {
        "app": "kohtet-finance", "kind": "nyi-bridge-snapshot",
        "schemaVersion": 1, "exportedAt": exported_at, "currency": "MMK",
        "totals": {"walletsTotal": 2000000, "receivable": 350000,
                   "payable": 500000, "netWorth": 1850000},
        "wallets": [{"id": 1, "name": "လက်ငွေ", "type": "cash", "balance": 1000000},
                    {"id": 2, "name": "KPay", "type": "kpay", "balance": 1000000}],
        "categories": [],
        "months": [{"month": "2026-12", "income": 800000, "expense": 300000,
                    "fees": 0, "net": 500000,
                    "byUnit": [{"unit": "shop", "income": 800000,
                                "expense": 200000, "net": 600000},
                               {"unit": "car", "income": 0,
                                "expense": 100000, "net": -100000}],
                    "byCategory": [{"category": "မနက်ဈေးဖိုး", "kind": "expense",
                                    "total": 150000}]}],
        "debts": [{"id": 1, "person": "ကိုမျိုး", "direction": "i_owe",
                   "unit": "personal", "principal": 5000000, "paid": 2000000,
                   "remaining": 3000000, "openedDate": "2026-11-06",
                   "dueDate": None, "note": ""},
                  {"id": 2, "person": "ကိုနေအောင်", "direction": "owe_me",
                   "unit": "shop", "principal": 350000, "paid": 0,
                   "remaining": 350000, "openedDate": "2026-12-01",
                   "dueDate": "2026-12-20", "note": ""}],
        "goals": [{"id": 1, "name": "ကား အသစ်", "target": 10000000,
                   "saved": 3200000, "remaining": 6800000, "pct": 32,
                   "done": False, "deadline": None}],
        "recentTransactions": [
            {"id": 2, "date": "2026-12-11", "type": "expense", "unit": "shop",
             "wallet": "လက်ငွေ", "toWallet": None, "category": "မနက်ဈေးဖိုး",
             "amount": 30000, "fee": 0, "payee": None, "note": "",
             "source": "manual"},
            {"id": 1, "date": "2026-12-11", "type": "transfer",
             "unit": "personal", "wallet": "လက်ငွေ", "toWallet": "KPay",
             "category": None, "amount": 1000000, "fee": 0, "payee": None,
             "note": "", "source": "manual"}],
    }


class FinanceToolsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = Path(self.dir) / "finance-snapshot.json"
        os.environ["FINANCE_SNAPSHOT_PATH"] = str(self.path)

    def tearDown(self):
        os.environ.pop("FINANCE_SNAPSHOT_PATH", None)

    def write(self, data):
        self.path.write_text(json.dumps(data, ensure_ascii=False),
                             encoding="utf-8")

    def fresh(self):
        return datetime.now(timezone.utc).isoformat()

    def test_balance(self):
        self.write(sample(self.fresh()))
        out = finance.finance_balance()
        self.assertIn("2,000,000 ကျပ်", out)
        self.assertIn("KPay: 1,000,000 ကျပ်", out)
        self.assertIn("အသားတင် ပိုင်ဆိုင်မှု: 1,850,000 ကျပ်", out)
        self.assertIn("လတ်တလော", out)

    def test_month_default_and_named(self):
        self.write(sample(self.fresh()))
        out = finance.finance_month()
        self.assertIn("2026-12", out)
        self.assertIn("ဆိုင်", out)
        self.assertIn("မနက်ဈေးဖိုး", out)
        self.assertIn("Error", finance.finance_month("2026-09"))

    def test_debts_directions(self):
        self.write(sample(self.fresh()))
        out = finance.finance_debts()
        self.assertIn("ရစရာ စုစုပေါင်း 350,000 ကျပ်", out)
        self.assertIn("ပေးစရာ စုစုပေါင်း 3,000,000 ကျပ်", out)
        self.assertIn("2026-12-20", out)

    def test_goals_and_recent(self):
        self.write(sample(self.fresh()))
        self.assertIn("32%", finance.finance_goals())
        out = finance.finance_recent(1)
        self.assertIn("-30,000 ကျပ်", out)
        self.assertNotIn("⇄", out)
        self.assertIn("လက်ငွေ→KPay", finance.finance_recent(10))

    def test_stale_warning(self):
        old = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        self.write(sample(old))
        self.assertIn("⚠", finance.finance_balance())

    def test_missing_and_wrong_file(self):
        self.assertIn("Error", finance.finance_balance())
        self.write({"kind": "other"})
        self.assertIn("Error", finance.finance_balance())

    def test_read_only(self):
        self.write(sample(self.fresh()))
        before = self.path.read_bytes()
        for fn in finance.ALL_TOOLS:
            if fn.__name__.startswith("finance_delete"):
                continue  # delete tools write a request, not read-only
            fn()
        self.assertEqual(before, self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
