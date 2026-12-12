"""R50: long dictated text spoken in full, chunked, sequential."""
import unittest
from _harness import bootstrap
bootstrap()
from core import speak as speak_core

class SpeakFull(unittest.TestCase):
    def test_long_text_all_chunks_no_trim(self):
        parts = [f"အပိုင်း {i} " + "က" * 150 + "။" for i in range(8)]
        text = " ".join(parts)
        seen, played = [], []
        out = speak_core.speak(text=text,
            tts_fn=lambda t: seen.append(t) or b"RIFF" + b"\x00" * 50,
            play_fn=played.append)
        self.assertEqual(out["chunks_spoken"], out["chunks"])
        self.assertGreater(out["chunks"], 4)
        self.assertEqual(len(played), out["chunks"])
        self.assertEqual(out["chars"], len(text))
        joined = " ".join(seen)
        for i in range(8):
            self.assertIn(f"အပိုင်း {i}", joined)
        self.assertTrue(all(len(c) <= 200 for c in seen))

    def test_tts_failure_reports_partial_count(self):
        calls = [0]
        def tts(t):
            calls[0] += 1
            return b"" if calls[0] == 2 else b"RIFF" + b"\x00" * 10
        with self.assertRaises(RuntimeError) as ctx:
            speak_core.speak(text="က" * 500, tts_fn=tts,
                             play_fn=lambda w: None)
        self.assertIn("spoken 1 of", str(ctx.exception))

    def test_too_long_honest_error(self):
        with self.assertRaises(ValueError):
            speak_core.speak(text="က" * 20001,
                             tts_fn=lambda t: b"x",
                             play_fn=lambda w: None)

if __name__ == "__main__":
    unittest.main()
