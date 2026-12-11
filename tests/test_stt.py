"""Release 39: Burmese STT — WAV validation, CTC decode, endpoints,
model download verification. Hermetic: fake session, no network,
no model files (CONFIG_DIR retargets to a temp dir per test)."""
from __future__ import annotations

import array
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from _harness import bootstrap, get_app

bootstrap()

import config  # noqa: E402
from core import auth, stt  # noqa: E402

client = get_app().test_client()


def make_wav(seconds=1.0, rate=16000, channels=1, width=2, value=1000):
    frames = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        if width == 2:
            samples = array.array("h", [value] * frames * channels)
            w.writeframes(samples.tobytes())
        else:
            w.writeframes(bytes([128] * frames * channels * width))
    return buf.getvalue()


class _TempConfigDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._saved = config.CONFIG_DIR
        config.CONFIG_DIR = Path(self._tmp.name)
        self.addCleanup(setattr, config, "CONFIG_DIR", self._saved)
        stt._session = None
        stt._session_dir = None


class WavValidation(unittest.TestCase):
    def test_16k_mono_decodes(self):
        samples = stt.decode_wav(make_wav(1.0))
        self.assertEqual(len(samples), 16000)
        self.assertAlmostEqual(samples[0], 1000 / 32768.0, places=6)

    def test_stereo_downmix_and_resample(self):
        samples = stt.decode_wav(make_wav(0.5, rate=48000, channels=2))
        self.assertEqual(len(samples), 8000)  # 0.5 s at 16 kHz

    def test_rejects_garbage_and_empty(self):
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(b"not a wav at all")
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(b"")

    def test_rejects_short_long_and_8bit(self):
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(make_wav(0.1))
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(make_wav(61.0, rate=8000))
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(make_wav(1.0, width=1))

    def test_rejects_oversize(self):
        with self.assertRaises(stt.SttBadAudio):
            stt.decode_wav(b"R" * (stt.MAX_WAV_BYTES + 1))


class CtcDecode(unittest.TestCase):
    def test_collapse_repeats_drop_blank_join(self):
        vocab = {1: "မ", 2: "င်", 3: "ဂ", 4: "လာ"}
        ids = [0, 1, 1, 0, 2, 3, 3, 0, 4, 4, 0]
        self.assertEqual(stt.decode_ids(ids, vocab), "မင်ဂလာ")

    def test_unknown_ids_skipped(self):
        self.assertEqual(stt.decode_ids([9, 1], {1: "က"}), "က")

    def test_vocab_both_orientations(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vocab.json"
            p.write_text(json.dumps({"က": 1, "ခ": 2}), encoding="utf-8")
            self.assertEqual(stt.load_vocab(p), {1: "က", 2: "ခ"})
            p.write_text(json.dumps({"1": "က", "2": "ခ"}), encoding="utf-8")
            self.assertEqual(stt.load_vocab(p), {1: "က", 2: "ခ"})


class _FakeSession:
    """Stands in for the ONNX session: fixed ids out."""

    def __init__(self, ids):
        self._ids = ids
        self.seen_shape = None

    def run(self, _outputs, feed):
        import numpy as np
        audio = next(iter(feed.values()))
        self.seen_shape = audio.shape
        return [np.asarray([self._ids], dtype=np.int64)]


class Transcribe(_TempConfigDir):
    def test_missing_model_is_actionable(self):
        with self.assertRaises(stt.SttUnavailable) as cm:
            stt.transcribe_wav(make_wav(1.0))
        self.assertIn("/api/stt/download", str(cm.exception))

    @unittest.skipUnless(importlib.util.find_spec("numpy"),
                         "numpy not installed (Termux pkg / CI pip)")
    def test_fake_session_transcribes(self):
        d = stt.model_dir()
        d.mkdir(parents=True)
        (d / "freococo.onnx").write_bytes(b"fake")
        (d / "vocab.json").write_text(
            json.dumps({"1": "မင်္ဂ", "2": "လာပါ"}), encoding="utf-8")
        fake = _FakeSession([0, 1, 1, 0, 2, 0])
        with mock.patch.object(
                stt, "_load_session",
                return_value=(fake, "audio", {1: "မင်္ဂ", 2: "လာပါ"})):
            text = stt.transcribe_wav(make_wav(1.0))
        self.assertEqual(text, "မင်္ဂလာပါ")
        self.assertEqual(fake.seen_shape, (1, 16000))


class Download(_TempConfigDir):
    def test_download_verifies_sha256_and_installs(self):
        payloads = {name: f"bytes-of-{name}".encode()
                    for name in stt.MODEL_FILES}
        hashes = {n: hashlib.sha256(b).hexdigest()
                  for n, b in payloads.items()}

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_open(req, timeout=None):
            name = req.full_url.rsplit("/", 1)[-1]
            return FakeResp(payloads[name])

        with mock.patch.dict(stt.MODEL_SHA256, hashes), \
                mock.patch.object(stt.urllib.request, "urlopen", fake_open):
            out = stt.download_model()
        self.assertTrue(out["available"])
        for name, blob in payloads.items():
            self.assertEqual((stt.model_dir() / name).read_bytes(), blob)
        self.assertEqual(list(stt.model_dir().glob("*.part")), [])

    def test_download_hash_mismatch_deleted_never_installed(self):
        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with mock.patch.object(
                stt.urllib.request, "urlopen",
                lambda req, timeout=None: FakeResp(b"tampered")):
            with self.assertRaises(stt.SttUnavailable):
                stt.download_model()
        self.assertFalse(stt.model_present())
        self.assertEqual(list(stt.model_dir().glob("*")), [])


class Endpoints(_TempConfigDir):
    def test_status_reports_missing_model(self):
        resp = client.get("/api/stt/status")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.get_json()["available"])

    def test_post_wav_returns_text(self):
        with mock.patch.object(stt, "transcribe_wav",
                               return_value="မင်္ဂလာပါ") as m:
            resp = client.post("/api/stt", data=make_wav(1.0),
                               content_type="audio/wav")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json(), {"text": "မင်္ဂလာပါ"})
        self.assertTrue(m.called)

    def test_bad_audio_400_missing_model_503_oversize_413(self):
        resp = client.post("/api/stt", data=b"junk",
                           content_type="audio/wav")
        self.assertEqual(resp.status_code, 400)
        resp = client.post("/api/stt", data=make_wav(1.0),
                           content_type="audio/wav")
        self.assertEqual(resp.status_code, 503)
        self.assertFalse(resp.get_json()["available"])
        resp = client.post("/api/stt",
                           data=b"R" * (stt.MAX_WAV_BYTES + 1),
                           content_type="audio/wav")
        self.assertEqual(resp.status_code, 413)

    def test_auth_required_when_token_configured(self):
        saved = os.environ.get(auth.ENV_TOKEN)
        os.environ[auth.ENV_TOKEN] = "test-token-r39"
        try:
            self.assertEqual(client.get("/api/stt/status").status_code, 401)
            self.assertEqual(
                client.post("/api/stt", data=make_wav(1.0)).status_code, 401)
            resp = client.get("/api/stt/status",
                              headers={"X-Agent-Token": "test-token-r39"})
            self.assertEqual(resp.status_code, 200)
        finally:
            if saved is None:
                os.environ.pop(auth.ENV_TOKEN, None)
            else:
                os.environ[auth.ENV_TOKEN] = saved


if __name__ == "__main__":
    unittest.main()
