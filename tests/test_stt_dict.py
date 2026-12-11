"""R42 STT dictionary correction tests (hermetic, temp file)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import stt_dict


class CorrectText(unittest.TestCase):
    def test_seed_applies(self):
        self.assertEqual(stt_dict.correct_text("အင်ယ်မ လာပြီ"), "အငယ်မ လာပြီ")

    def test_longest_match_first(self):
        pairs = {"ကိုခန်": "X", "ကိုခန့်ကို": "Y"}
        self.assertEqual(stt_dict.correct_text("ကိုခန့်ကို ပြော", pairs), "Y ပြော")

    def test_replacement_not_rescanned_no_loop(self):
        pairs = {"a": "b", "b": "a"}
        self.assertEqual(stt_dict.correct_text("a", pairs), "b")
        self.assertEqual(stt_dict.correct_text("ab", pairs), "ba")

    def test_empty_and_no_match(self):
        self.assertEqual(stt_dict.correct_text(""), "")
        self.assertEqual(stt_dict.correct_text("မင်္ဂလာပါ", {}), "မင်္ဂလာပါ")


class DictFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "stt_dict.json"
        self.env = mock.patch.dict(os.environ, {"STT_DICT_PATH": str(self.path)})
        self.env.start()
        stt_dict._cache, stt_dict._cache_sig = None, None

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()
        stt_dict._cache, stt_dict._cache_sig = None, None

    def test_add_list_remove_roundtrip(self):
        from tools.stt_dict_tools import stt_dict_add, stt_dict_list, stt_dict_remove
        self.assertIn("မှတ်ထားပြီ", stt_dict_add("ရွှေမင်းဝံ့", "ရွှေမင်းဝံ"))
        self.assertEqual(stt_dict.correct_text("ရွှေမင်းဝံ့ ဂိတ်"), "ရွှေမင်းဝံ ဂိတ်")
        self.assertIn("ရွှေမင်းဝံ့ -> ရွှေမင်းဝံ", stt_dict_list())
        self.assertIn("ဖျက်ပြီးပြီ", stt_dict_remove("ရွှေမင်းဝံ့"))
        self.assertEqual(stt_dict.correct_text("ရွှေမင်းဝံ့"), "ရွှေမင်းဝံ့")
        self.assertFalse(stt_dict.remove_pair("ရွှေမင်းဝံ့"))

    def test_owner_overrides_seed_and_hand_edit_reloads(self):
        self.path.write_text(json.dumps({"ကိုထတ်": "ကိုထက်ကြီး"},
                                        ensure_ascii=False), encoding="utf-8")
        self.assertEqual(stt_dict.correct_text("ကိုထတ်"), "ကိုထက်ကြီး")

    def test_corrupt_file_seed_only_no_crash(self):
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(stt_dict.correct_text("အင်ယ်မ"), "အငယ်မ")

    def test_validation(self):
        for wrong, right in [("", "x"), ("x", ""), ("x", "x"), ("x" * 101, "y")]:
            with self.assertRaises(ValueError):
                stt_dict.add_pair(wrong, right)

    def test_transcribe_path_corrects(self):
        # Fake session like test_stt: ids decode to a misheard name.
        import sys
        import types
        from core import stt
        try:
            import numpy  # noqa
        except ImportError:
            self.skipTest("numpy missing")
        stt_dict.add_pair("ကိုထတ်", "ကိုထက်")
        vocab = {1: "ကိုထတ်"}
        fake = types.SimpleNamespace(
            run=lambda _n, _i: [[[0.0, 1.0]]])
        # decode path: ndim<=2 branch needs flat ids; give 2-D array
        import numpy as np
        fake.run = lambda _n, _i: [np.array([[1, 1, 0]])]
        import io, wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000)
        with mock.patch.object(stt, "_load_session",
                               return_value=(fake, "audio", vocab)):
            self.assertEqual(stt.transcribe_wav(buf.getvalue()), "ကိုထက်")


if __name__ == "__main__":
    unittest.main()
