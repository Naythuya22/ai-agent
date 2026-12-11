"""Burmese speech-to-text — freococo ONNX, on-device (Release 39).

The owner speaks Burmese, ညီ hears it: freococo/myanmar_asr (Apache
2.0, 23.8M-param Conformer trained on ~1.66M Burmese utterances) via
the ONNX export thura2/freococo-myanmar-asr-onnx — the same ~78 MB
model NC Voice ships in the browser. Spike-proven 2026-12-10
(STT-SPIKE-REPORT.md): near-exact on clean synthetic Burmese,
~0.05 s inference per 5 s utterance in the VM; real voice in a real
room will be worse (~12% syllable error on web audio per the model
card), which is why the transcript only ever FILLS the composer for
the owner to review — it is never auto-sent.

Model weights are NOT in git (78 MB). They live in
``<CONFIG_DIR>/stt/`` (freococo.onnx + vocab.json), fetched once by
download_model() with sha256 verification against the hashes the
spike verified against the model card. A missing model or runtime
raises SttUnavailable with the actionable reason — honest 503 at the
endpoint, no cloud fallback (owner decision: on-device only).

Input contract: WAV, 16-bit PCM. The Launcher records 16 kHz mono;
the web UI records at the device rate and the server resamples
linearly to 16 kHz here, so both paths share one validation gate
(size + duration caps) before any inference runs.

numpy and onnxruntime are imported lazily, mirroring core.voice_tts,
so importing this module — and the test suite on a machine without
them — stays free.
"""
from __future__ import annotations

import array
import hashlib
import io
import json
import os
import sys
import threading
import urllib.request
import wave
from pathlib import Path

from core.log import get_logger

log = get_logger("stt")

SAMPLE_RATE = 16000
MODEL_FILES = ("freococo.onnx", "vocab.json")
MAX_WAV_BYTES = 8 * 1024 * 1024     # 60 s stereo 44.1 kHz 16-bit ≈ 10 MB; cap below
MAX_SECONDS = 60.0
MIN_SECONDS = 0.3
MIN_RATE, MAX_RATE = 8000, 48000

# thura2/freococo-myanmar-asr-onnx (Apache-2.0). Hashes verified
# against the model card in the 2026-12-10 spike; a download that
# does not match is deleted, never loaded.
MODEL_URLS = {
    "freococo.onnx":
        "https://huggingface.co/thura2/freococo-myanmar-asr-onnx"
        "/resolve/main/freococo.onnx",
    "vocab.json":
        "https://huggingface.co/thura2/freococo-myanmar-asr-onnx"
        "/resolve/main/vocab.json",
}
MODEL_SHA256 = {
    "freococo.onnx":
        "07f445eb6fd7b558e3d59accd8bdbd579f4af13ef15cd2efb8d271eca0209a3c",
    "vocab.json":
        "5154e188dec1e665f0d6411f003ba91bbdf62757f45c5188f39d018e058a4e8e",
}


class SttUnavailable(RuntimeError):
    """Model/runtime missing — message says what to install where."""


class SttBadAudio(ValueError):
    """Uploaded audio failed validation — message is owner-readable."""


def _config_dir() -> Path:
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def model_dir() -> Path:
    return _config_dir() / "stt"


def _dict_path() -> str:
    try:
        from core import stt_dict
        return str(stt_dict.dict_path())
    except Exception:
        return ""


def model_present() -> bool:
    d = model_dir()
    return all((d / name).is_file() for name in MODEL_FILES)


def status() -> dict:
    return {
        "available": model_present(),
        "model_dir": str(model_dir()),
        "files": list(MODEL_FILES),
        "dict_path": _dict_path(),
    }


# ── one-time model download (sha256-verified, atomic) ──────────────

_download_lock = threading.Lock()


def _fetch_verified(name: str, dest: Path) -> None:
    url = MODEL_URLS[name]
    want = MODEL_SHA256[name]
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "ai-agent-stt"})
    with urllib.request.urlopen(req, timeout=120) as resp, \
            open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            digest.update(chunk)
            fh.write(chunk)
    if digest.hexdigest() != want:
        tmp.unlink(missing_ok=True)
        raise SttUnavailable(
            f"{name} download sha256 mismatch — deleted, not installed; "
            "check the connection and retry")
    tmp.replace(dest)


def download_model() -> dict:
    """Fetch any missing model file; verify before it can be loaded."""
    with _download_lock:
        d = model_dir()
        d.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            dest = d / name
            if dest.is_file() and _sha256_file(dest) == MODEL_SHA256[name]:
                continue
            log.info("downloading STT model file %s", name)
            _fetch_verified(name, dest)
    return status()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ── WAV validation + decode (stdlib only, hermetic-testable) ───────

def decode_wav(data: bytes) -> list[float]:
    """WAV bytes -> mono float samples in [-1, 1] at 16 kHz.

    Raises SttBadAudio on anything outside the contract: not a WAV,
    not 16-bit PCM, sample rate outside 8-48 kHz, duration outside
    0.3-60 s, or over the byte cap. Stereo is downmixed; other rates
    are linearly resampled (the spike's approach; plenty for ASR).
    """
    if not data:
        raise SttBadAudio("empty audio upload")
    if len(data) > MAX_WAV_BYTES:
        raise SttBadAudio(
            f"audio too large ({len(data)} bytes, max {MAX_WAV_BYTES})")
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            frames = w.getnframes()
            raw = w.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise SttBadAudio(f"not a readable WAV file: {exc}") from exc
    if width != 2:
        raise SttBadAudio(f"need 16-bit PCM WAV, got {width * 8}-bit")
    if channels not in (1, 2):
        raise SttBadAudio(f"need mono or stereo WAV, got {channels} channels")
    if not (MIN_RATE <= rate <= MAX_RATE):
        raise SttBadAudio(f"sample rate {rate} outside {MIN_RATE}-{MAX_RATE}")
    seconds = frames / float(rate) if rate else 0.0
    if seconds < MIN_SECONDS:
        raise SttBadAudio(f"audio too short ({seconds:.2f}s, min {MIN_SECONDS}s)")
    if seconds > MAX_SECONDS:
        raise SttBadAudio(f"audio too long ({seconds:.1f}s, max {MAX_SECONDS:.0f}s)")

    samples = array.array("h")
    samples.frombytes(raw[: frames * channels * 2])
    if sys.byteorder == "big":  # WAV is little-endian
        samples.byteswap()
    if channels == 2:
        mono = [(samples[i] + samples[i + 1]) / 65536.0
                for i in range(0, len(samples) - 1, 2)]
    else:
        mono = [s / 32768.0 for s in samples]
    if rate != SAMPLE_RATE:
        mono = _resample(mono, rate, SAMPLE_RATE)
    return mono


def _resample(samples: list[float], src: int, dst: int) -> list[float]:
    if not samples:
        return []
    out_len = max(1, int(len(samples) * dst / src))
    step = src / dst
    out = []
    for i in range(out_len):
        pos = i * step
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


# ── CTC decode (pure) ───────────────────────────────────────────────

def load_vocab(path: Path) -> dict[int, str]:
    vocab = json.loads(path.read_text(encoding="utf-8"))
    if vocab and all(str(k).lstrip("-").isdigit()
                     for k in list(vocab)[:5]):
        return {int(k): str(v) for k, v in vocab.items()}
    return {int(v): str(k) for k, v in vocab.items()}


def decode_ids(ids, id2tok: dict[int, str]) -> str:
    """Greedy CTC: collapse repeats, drop blank 0, join syllables.

    Burmese has no word spacing in the model's output (space-
    separated syllables); joining is what the spike validated and
    what the chat model reads best.
    """
    out: list[str] = []
    prev = None
    for raw in ids:
        i = int(raw)
        if i != prev and i != 0:
            tok = id2tok.get(i)
            if tok:
                out.append(tok)
        prev = i
    return "".join(out).strip()


# ── inference (lazy numpy/onnxruntime, cached session) ─────────────

_session_lock = threading.Lock()
_session = None          # (onnxruntime session, input name, id2tok)
_session_dir: str | None = None


def _load_session():
    global _session, _session_dir
    d = model_dir()
    if not model_present():
        raise SttUnavailable(
            "STT model not downloaded yet — POST /api/stt/download "
            f"once (78 MB) to install {' + '.join(MODEL_FILES)} "
            f"under {d}")
    with _session_lock:
        if _session is not None and _session_dir == str(d):
            return _session
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise SttUnavailable(
                "onnxruntime is not installed in Termux "
                "(pip install onnxruntime)") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        sess = ort.InferenceSession(
            str(d / "freococo.onnx"), options,
            providers=["CPUExecutionProvider"])
        _session = (sess, sess.get_inputs()[0].name,
                    load_vocab(d / "vocab.json"))
        _session_dir = str(d)
        return _session


def transcribe_wav(data: bytes) -> str:
    """WAV bytes -> Burmese transcript (may be empty for silence)."""
    samples = decode_wav(data)          # validation before model load
    sess, input_name, id2tok = _load_session()
    try:
        import numpy as np
    except ImportError as exc:
        raise SttUnavailable("numpy is not installed in Termux") from exc
    audio = np.asarray(samples, dtype=np.float32).reshape(1, -1)
    with _session_lock:
        out = sess.run(None, {input_name: audio})[0]
    ids = out.reshape(-1) if out.ndim <= 2 else out.argmax(axis=-1).reshape(-1)
    text = decode_ids(ids, id2tok)
    # R42: instant dictionary correction (names/shop words), no LLM.
    try:
        from core import stt_dict
        text = stt_dict.correct_text(text)
    except Exception:
        log.warning("stt_dict correction failed; raw transcript used", exc_info=True)
    return text
