"""Release 36: voice routine reminders — store, TTS text cleaning,
compose/fire orchestration, HTTP endpoints, chat tools.

Hermetic: CONFIG_DIR retargets to a temp dir per test; LLM compose
and TTS are mocked at the fire() seam; no model files, no network.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

from _harness import bootstrap, get_app

bootstrap()

import config  # noqa: E402
from core import auth, routines, voice_tts  # noqa: E402
from tools.routines import list_routines, set_routine  # noqa: E402

client = get_app().test_client()


class _TempConfigDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._saved = config.CONFIG_DIR
        config.CONFIG_DIR = Path(self._tmp.name)
        self.addCleanup(setattr, config, "CONFIG_DIR", self._saved)


class StoreDefaults(_TempConfigDir):
    def test_defaults_seeded_in_memory_without_writing(self):
        data = routines.load()
        self.assertEqual(len(data["standing"]), 5)
        self.assertEqual(data["standing"], routines.DEFAULT_TIMES)
        self.assertEqual(data["standing"]["wake"], "06:30")
        # Read must not create the file (lazy write, no side effects).
        self.assertFalse(routines.store_path().exists())

    def test_first_edit_writes_atomically_and_persists(self):
        routines.set_standing("wake", "6:45")
        self.assertTrue(routines.store_path().exists())
        self.assertEqual(routines.load()["standing"]["wake"], "06:45")
        leftovers = list(Path(self._tmp.name).glob("*.tmp*"))
        self.assertEqual(len(leftovers), 0)

    def test_corrupt_file_degrades_to_defaults_untouched(self):
        routines.store_path().write_text("{not json", encoding="utf-8")
        self.assertEqual(routines.load()["standing"],
                         routines.DEFAULT_TIMES)
        self.assertEqual(
            routines.store_path().read_text(encoding="utf-8"), "{not json")

    def test_unknown_keys_survive_round_trip(self):
        routines.store_path().write_text(json.dumps({
            "version": 99, "future_field": {"x": 1},
            "standing": {"wake": "05:30", "bogus": "01:00"},
        }), encoding="utf-8")
        routines.set_standing("lunch", "12:30")
        data = json.loads(
            routines.store_path().read_text(encoding="utf-8"))
        self.assertEqual(data["future_field"], {"x": 1})
        self.assertEqual(data["standing"]["wake"], "05:30")
        self.assertNotIn("bogus", data["standing"])
        self.assertEqual(len(data["standing"]), 5)

    def test_invalid_kind_and_time_rejected(self):
        with self.assertRaises(ValueError):
            routines.set_standing("nap", "13:00")
        with self.assertRaises(ValueError):
            routines.set_standing("wake", "25:00")
        with self.assertRaises(ValueError):
            routines.set_skip("nap", date.today())


class OverrideSkipExpiry(_TempConfigDir):
    def test_override_applies_only_that_day(self):
        tomorrow = date.today() + timedelta(days=1)
        routines.set_override("wake", "05:00", tomorrow)
        data = routines.load()
        today_entries = {e["kind"]: e for e in
                         routines.effective_day(data, date.today())}
        tomorrow_entries = {e["kind"]: e for e in
                            routines.effective_day(data, tomorrow)}
        self.assertEqual(len(today_entries), 5)
        self.assertEqual(today_entries["wake"]["time"], "06:30")
        self.assertEqual(today_entries["wake"]["source"], "standing")
        self.assertEqual(tomorrow_entries["wake"]["time"], "05:00")
        self.assertEqual(tomorrow_entries["wake"]["source"], "override")

    def test_skip_listed_not_hidden_and_override_unskips(self):
        today = date.today()
        routines.set_skip("dinner", today)
        entries = {e["kind"]: e for e in
                   routines.effective_day(routines.load(), today)}
        self.assertEqual(len(entries), 5)
        self.assertTrue(entries["dinner"]["skipped"])
        routines.set_override("dinner", "19:00", today)
        entries = {e["kind"]: e for e in
                   routines.effective_day(routines.load(), today)}
        self.assertFalse(entries["dinner"]["skipped"])
        self.assertEqual(entries["dinner"]["time"], "19:00")

    def test_past_overrides_pruned_on_edit(self):
        yesterday = date.today() - timedelta(days=1)
        routines.store_path().write_text(json.dumps({
            "version": 1,
            "standing": dict(routines.DEFAULT_TIMES),
            "overrides": {yesterday.isoformat(): {"wake": "04:00"}},
            "skips": {yesterday.isoformat(): ["lunch"]},
        }), encoding="utf-8")
        routines.set_standing("wake", "06:30")
        data = routines.load()
        self.assertEqual(len(data["overrides"]), 0)
        self.assertEqual(len(data["skips"]), 0)

    def test_next_firing_skips_skipped_and_past(self):
        # Relative to today: set_skip prunes past dates, so a hardcoded
        # day turns into a time-bomb the next morning (R40 fix).
        today = date.today()
        now = datetime.combine(today, datetime.min.time()).replace(hour=6)
        data = routines.load()
        nxt = routines.next_firing(data, now)
        self.assertEqual(nxt["kind"], "wake")
        self.assertEqual(nxt["at"], f"{today.isoformat()}T06:30:00")
        routines.set_skip("wake", today)
        nxt = routines.next_firing(routines.load(), now)
        self.assertEqual(nxt["kind"], "breakfast")
        # After bedtime, next is tomorrow's wake.
        nxt = routines.next_firing(
            routines.load(), now.replace(hour=23))
        self.assertEqual(nxt["kind"], "wake")
        self.assertEqual(nxt["date"],
                         (today + timedelta(days=1)).isoformat())


class TextCleaning(unittest.TestCase):
    def test_markdown_and_code_stripped(self):
        raw = ("**အကို** ထလို့ရပါပြီ။\n```python\nprint('x')\n```\n"
               "- `မနက်စာ` စားပါ [link](https://example.com) "
               "https://example.com/a")
        cleaned = voice_tts.clean_text(raw)
        self.assertNotIn("*", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("print", cleaned)
        self.assertNotIn("http", cleaned)
        self.assertIn("အကို", cleaned)
        self.assertIn("မနက်စာ", cleaned)

    def test_empty_after_cleaning(self):
        self.assertEqual(voice_tts.clean_text("```code```"), "")
        with self.assertRaises(ValueError):
            voice_tts.synthesize_wav("```code```")

    def test_missing_model_is_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = config.CONFIG_DIR
            config.CONFIG_DIR = Path(tmp)
            try:
                with mock.patch.object(
                        voice_tts, "model_candidates",
                        return_value=[Path(tmp) / "voice" / "htet-myat"]):
                    with self.assertRaises(voice_tts.VoiceUnavailable) as cm:
                        voice_tts.synthesize_wav("အကို ထလို့ရပါပြီ။")
                self.assertIn("htet-myat", str(cm.exception))
            finally:
                config.CONFIG_DIR = saved

    def test_latin_dropped_without_english_g2p(self):
        # Burmese path must not require misaki/espeak.
        from core.voice_frontend.english import to_tokens
        self.assertEqual(to_tokens("အကို hello ထပါ"), "အကို ထပါ")


class ComposeAndFire(_TempConfigDir):
    def test_fire_composes_synthesizes_and_logs(self):
        result = routines.fire(
            "wake", datetime.combine(date.today(), datetime.min.time()).replace(hour=6, minute=30),
            compose_fn=lambda kind, now: "အကို မနက် ခြောက်နာရီခွဲ ထိုးပါပြီ။",
            tts_fn=lambda text: b"RIFFfake-wav")
        self.assertEqual(result["wav"], b"RIFFfake-wav")
        lines = routines.log_path().read_text(
            encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertTrue(entry["ok"])
        self.assertEqual(entry["kind"], "wake")
        self.assertIn("ခြောက်နာရီခွဲ", entry["text"])

    def test_fire_failure_logs_and_raises_no_template(self):
        def boom(kind, now):
            raise RuntimeError("provider down")
        with self.assertRaises(RuntimeError):
            routines.fire("lunch", compose_fn=boom,
                          tts_fn=lambda text: b"x")
        entry = json.loads(routines.log_path().read_text(
            encoding="utf-8").strip().splitlines()[-1])
        self.assertFalse(entry["ok"])
        self.assertIn("provider down", entry["error"])
        self.assertIsNone(entry["text"])

    def test_compose_line_uses_backend_step_bounded(self):
        class FakeStep:
            text = "အကို ညစာ စားချိန် ရောက်ပါပြီ။ " * 40
        class FakeBackend:
            def step(self, **kw):
                assert kw["tools"] == []
                assert kw["max_tokens"] == routines.COMPOSE_MAX_TOKENS
                return FakeStep()
        text = routines.compose_line(
            "dinner", datetime.combine(date.today(), datetime.min.time()).replace(hour=18, minute=30),
            backend=FakeBackend())
        self.assertLessEqual(len(text), routines.COMPOSE_MAX_CHARS)
        self.assertTrue(text.endswith("။"))
        # R36.1: budget must cover reasoning + line (220 starved Ember).
        self.assertGreaterEqual(routines.COMPOSE_MAX_TOKENS, 1024)

    def test_compose_retries_once_on_empty_then_succeeds(self):
        class FakeStep:
            def __init__(self, text, finish_reason=""):
                self.text = text
                self.finish_reason = finish_reason
                self.usage = {"completion_tokens": 220}
                self.reasoning = "thinking…"
        steps = [FakeStep("", "length"),
                 FakeStep("အကို အိပ်ချိန် ရောက်ပါပြီ။", "stop")]
        calls = []

        class FakeBackend:
            def step(self, **kw):
                calls.append(kw)
                return steps[len(calls) - 1]
        text = routines.compose_line(
            "bedtime", datetime.combine(date.today(), datetime.min.time()).replace(hour=22, minute=30),
            backend=FakeBackend())
        self.assertEqual(len(calls), 2)
        self.assertIn("အိပ်ချိန်", text)

    def test_compose_empty_twice_raises_with_diagnosis(self):
        class FakeStep:
            text = ""
            finish_reason = "length"
            usage = {"completion_tokens": 2048}
            reasoning = "x" * 500
        calls = []

        class FakeBackend:
            def step(self, **kw):
                calls.append(kw)
                return FakeStep()
        with self.assertRaises(ValueError) as cm:
            routines.compose_line(
                "bedtime", datetime.combine(date.today(), datetime.min.time()).replace(hour=22, minute=30),
                backend=FakeBackend())
        self.assertEqual(len(calls), 2)
        msg = str(cm.exception)
        self.assertIn("finish_reason='length'", msg)
        self.assertIn("completion_tokens", msg)
        self.assertIn("reasoning_chars=500", msg)


class Endpoints(_TempConfigDir):
    def test_get_routines_shape(self):
        resp = client.get("/api/routines")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(len(body["standing"]), 5)
        self.assertEqual(len(body["today"]["routines"]), 5)
        self.assertEqual(len(body["tomorrow"]["routines"]), 5)
        self.assertIn("next", body)

    def test_trigger_returns_wav(self):
        fake = {"kind": "wake", "text": "x", "wav": b"RIFFdata",
                "at": f"{date.today().isoformat()}T06:30:00"}
        with mock.patch.object(routines, "fire", return_value=fake):
            resp = client.post("/api/routines/trigger",
                               json={"kind": "wake"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.mimetype, "audio/wav")
        self.assertEqual(resp.data, b"RIFFdata")
        self.assertEqual(resp.headers["X-Routine-Kind"], "wake")

    def test_trigger_bad_kind_400_and_failure_502(self):
        resp = client.post("/api/routines/trigger", json={"kind": "nap"})
        self.assertEqual(resp.status_code, 400)
        with mock.patch.object(
                routines, "fire",
                side_effect=RuntimeError("provider down")):
            resp = client.post("/api/routines/trigger",
                               json={"kind": "wake"})
        self.assertEqual(resp.status_code, 502)
        self.assertIn("provider down", resp.get_json()["error"])

    def test_auth_required_when_token_configured(self):
        saved = os.environ.get(auth.ENV_TOKEN)
        os.environ[auth.ENV_TOKEN] = "test-token-r36"
        try:
            self.assertEqual(client.get("/api/routines").status_code, 401)
            self.assertEqual(
                client.post("/api/routines/trigger",
                            json={"kind": "wake"}).status_code, 401)
            resp = client.get(
                "/api/routines",
                headers={"X-Agent-Token": "test-token-r36"})
            self.assertEqual(resp.status_code, 200)
        finally:
            if saved is None:
                os.environ.pop(auth.ENV_TOKEN, None)
            else:
                os.environ[auth.ENV_TOKEN] = saved


class ChatTools(_TempConfigDir):
    def test_list_and_set_round_trip(self):
        out = set_routine("wake", "05:00", "tomorrow")
        self.assertIn("05:00", out)
        out = set_routine("wake", "06:45", "standing")
        self.assertIn("06:45", out)
        out = set_routine("dinner", "skip", "today")
        self.assertIn("skipped", out)
        listing = list_routines()
        self.assertIn("06:45", listing)
        self.assertIn("05:00", listing)
        self.assertIn("skipped", listing)
        self.assertIn("Next:", listing)

    def test_tool_errors_are_strings_not_raises(self):
        self.assertTrue(set_routine("nap", "05:00").startswith("Error:"))
        self.assertTrue(
            set_routine("wake", "skip", "standing").startswith("Error:"))
        self.assertTrue(
            set_routine("wake", "05:00", "yesterday-ish")
            .startswith("Error:"))

    def test_tools_registered(self):
        from tools import ALL_TOOLS
        names = [fn.__name__ for fn in ALL_TOOLS]
        self.assertEqual(names.count("list_routines"), 1)
        self.assertEqual(names.count("set_routine"), 1)


if __name__ == "__main__":
    unittest.main()
