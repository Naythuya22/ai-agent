"""Release 37: speak tool engine, schedule revision stamp,
pre-compose cache. Hermetic: fake compose/TTS/player, temp
CONFIG_DIR, no model files, no network."""
from __future__ import annotations

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

from _harness import bootstrap

bootstrap()

import config  # noqa: E402
from core import routines, speak as speak_core  # noqa: E402
from tools.routines import speak as speak_tool  # noqa: E402

FAKE_WAV = b"RIFF" + b"\x00" * 100


class _TempConfigDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._saved = config.CONFIG_DIR
        config.CONFIG_DIR = Path(self._tmp.name)
        self.addCleanup(setattr, config, "CONFIG_DIR", self._saved)
        routines._precomposed.clear()
        routines._precomposing.clear()
        self.addCleanup(routines._precomposed.clear)


class SpeakEngine(_TempConfigDir):
    def test_dictated_text_spoken_verbatim(self):
        played = []
        out = speak_core.speak(
            text="အကို ထမင်းစားတော့လေ",
            tts_fn=lambda t: FAKE_WAV,
            play_fn=played.append)
        self.assertEqual(out["text"], "အကို ထမင်းစားတော့လေ")
        self.assertEqual(played, [FAKE_WAV])

    def test_composes_own_line_when_no_text(self):
        out = speak_core.speak(
            prompt="မနက်စာ",
            compose_fn=lambda p: "အကို မနက်စာ စားရအောင်",
            tts_fn=lambda t: FAKE_WAV,
            play_fn=lambda wav: None)
        self.assertIn("မနက်စာ", out["text"])

    def test_empty_compose_raises_no_template(self):
        with self.assertRaises(ValueError):
            speak_core.speak(compose_fn=lambda p: "  ",
                             tts_fn=lambda t: FAKE_WAV,
                             play_fn=lambda wav: None)

    def test_missing_player_is_honest_error(self):
        with mock.patch.object(speak_core.shutil, "which",
                               return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                speak_core.play_wav_bytes(FAKE_WAV)
        self.assertIn("termux-media-player", str(ctx.exception))

    def test_player_failure_raises(self):
        proc = mock.Mock(returncode=1, stderr="boom")
        with self.assertRaises(RuntimeError):
            speak_core.play_wav_bytes(
                FAKE_WAV, player="/bin/fake",
                run_fn=lambda *a, **k: proc)

    def test_tool_registered_and_error_is_string(self):
        from tools import ALL_TOOLS
        names = [fn.__name__ for fn in ALL_TOOLS]
        self.assertEqual(names.count("speak"), 1)
        with mock.patch("core.speak.speak",
                        side_effect=RuntimeError("no voice")):
            out = speak_tool()
        self.assertTrue(out.startswith("Error:"))


class ScheduleRevision(_TempConfigDir):
    def test_revision_bumps_and_view_exposes_it(self):
        self.assertEqual(routines.schedule_view()["revision"], 0)
        routines.set_standing("wake", "06:45")
        view = routines.schedule_view()
        self.assertEqual(view["revision"], 1)
        self.assertTrue(view["updated_at"])
        routines.set_skip("dinner", datetime.now().date())
        self.assertEqual(routines.schedule_view()["revision"], 2)


class Precompose(_TempConfigDir):
    def _firing(self, kind="dinner", day=None, time="18:30"):
        day = day or date.today().isoformat()  # set_override prunes past
        return {"kind": kind, "date": day, "time": time,
                "at": f"{day}T{time}:00", "label": "ညစာ"}

    def test_fire_consumes_precomposed_without_composing(self):
        now = datetime.combine(date.today(), datetime.min.time()).replace(hour=18, minute=30)
        ok = routines.precompose_now(
            self._firing(), now,
            compose_fn=lambda k, n: "အကို ညစာ စားရအောင်",
            tts_fn=lambda t: FAKE_WAV)
        self.assertTrue(ok)
        # fire() with real compose would hit the LLM; patch it to
        # explode so only the cache path can succeed.
        with mock.patch.object(
                routines, "compose_line",
                side_effect=AssertionError("composed at bell")):
            out = routines.fire("dinner", now)
        self.assertEqual(out["wav"], FAKE_WAV)
        self.assertIn("ညစာ", out["text"])

    def test_edited_time_invalidates_cache(self):
        now = datetime.combine(date.today(), datetime.min.time()).replace(hour=18, minute=30)
        routines.precompose_now(
            self._firing(), now,
            compose_fn=lambda k, n: "အကို ညစာ",
            tts_fn=lambda t: FAKE_WAV)
        # Owner moves dinner: cached 18:30 line must not match.
        routines.set_override("dinner", "19:00", now.date())
        self.assertIsNone(routines._take_precomposed("dinner", now))

    def test_precompose_failure_is_not_fatal(self):
        def boom(kind, now):
            raise RuntimeError("provider down")
        ok = routines.precompose_now(
            self._firing(), datetime.combine(date.today(), datetime.min.time()).replace(hour=18, minute=10),
            compose_fn=boom, tts_fn=lambda t: FAKE_WAV)
        self.assertFalse(ok)
        self.assertEqual(routines._precomposed, {})

    def test_maybe_precompose_only_when_near(self):
        far = datetime.combine(date.today(), datetime.min.time()).replace(hour=10)
        self.assertFalse(routines.maybe_precompose(far))


if __name__ == "__main__":
    unittest.main()
