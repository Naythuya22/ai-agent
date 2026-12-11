import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.finance_add import finance_add, parse_amount  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_amounts(self):
        cases = {"၃ သောင်း": 30000, "၅ သိန်း": 500000, "၁ သိန်း ခွဲ": 150000,
                 "၃သောင်းခွဲ": 35000, "1.5 သိန်း": 150000, "30000": 30000,
                 "၁၅၀၀၀၀": 150000, "၂ သိန်း ၅ သောင်း": 250000,
                 "30,000 ကျပ်": 30000, 45000: 45000}
        for text, want in cases.items():
            self.assertEqual(parse_amount(text), want, text)

    def test_bad_amounts(self):
        for bad in ["", "abc", "၃ သောင်း သိန်း", 0, -5, 1.5, None]:
            self.assertIsNone(parse_amount(bad), repr(bad))


class AddTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.environ["FINANCE_INBOX_DIR"] = self.dir
        os.environ.pop("FINANCE_SNAPSHOT_PATH", None)

    def tearDown(self):
        os.environ.pop("FINANCE_INBOX_DIR", None)
        os.environ.pop("FINANCE_SNAPSHOT_PATH", None)

    def test_writes_draft(self):
        out = finance_add("၃ သောင်း", category="ဆီဖိုး/ခရီး", wallet="kpay",
                          unit="ကား", note="ဆီ", date="2026-12-11")
        self.assertIn("30,000", out)
        self.assertIn("လက်ခံပြီး သိမ်းမည်", out)
        files = list(Path(self.dir).glob("*.json"))
        self.assertEqual(len(files), 1)
        d = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(d["kind"], "nyi-entry")
        self.assertEqual(d["amount"], 30000)
        self.assertEqual(d["wallet"], "KPay")
        self.assertEqual(d["unit"], "car")
        self.assertEqual(files[0].stem, d["id"])

    def test_defaults_and_errors_write_nothing(self):
        out = finance_add(5000)
        self.assertIn("အခြားထွက်ငွေ", out)
        self.assertTrue(finance_add("abc").startswith("Error"))
        self.assertTrue(finance_add(100, type="transfer").startswith("Error"))
        self.assertTrue(finance_add(100, date="2026-02-30").startswith("Error"))
        self.assertEqual(len(list(Path(self.dir).glob("*.json"))), 1)

    def test_unknown_category_rejected_against_snapshot(self):
        snap = Path(self.dir) / "snap.json"
        snap.write_text(json.dumps({
            "kind": "nyi-bridge-snapshot",
            "wallets": [{"name": "လက်ငွေ"}],
            "categories": [{"name": "စားစရိတ်", "kind": "expense"}]}),
            encoding="utf-8")
        os.environ["FINANCE_SNAPSHOT_PATH"] = str(snap)
        out = finance_add(1000, category="မရှိအမျိုး")
        self.assertTrue(out.startswith("Error"))
        self.assertIn("စားစရိတ်", out)
        self.assertEqual(list(Path(self.dir).glob("20*.json")), [])


if __name__ == "__main__":
    unittest.main()
