"""Htet Myat voice TTS — Nara Mini v1 ONNX, on-device (Release 36).

ညီ speaks with the Htet Myat voice (owner's pick, 2026-12-10) from
Nara Mini v1 by YeeNyunn (Apache 2.0; Kokoro-based). The Burmese text
frontend is vendored in core/voice_frontend/ with its LICENSE/NOTICE.
The synthesis loop below is adapted from upstream ``synthesize.py``
(same licence): encoder -> durations/prosody/text, decoder over the
duration-expanded tensors, 24 kHz mono out.

Model weights are NOT in git (181 MB). They are resolved on device,
first hit wins:

  1. ``<CONFIG_DIR>/voice/htet-myat/``   (the installed home)
  2. ``~/voice-spike/onnx/htet-myat/``   (the 2026-12-10 spike copy)

each holding ``encoder.onnx``, ``decoder.onnx``, ``voice.json``.
Device-proven 2026-12-10: 3.17 s of audio in 1.54 s wall on the
owner's Xiaomi 15 Pro (onnxruntime 1.32.0, numpy present). numpy and
onnxruntime are imported lazily so importing this module — and the
whole test suite on a machine without them — stays free; a missing
runtime or model raises VoiceUnavailable with the actionable reason,
never a bare ImportError from deep in a request handler.

Burmese-only text never touches the optional misaki/espeak English
G2P (vendored english.py drops Latin runs when it is absent).
Composed text is cleaned of markdown/code before synthesis, and each
synthesized WAV is cached under ``<CONFIG_DIR>/voice_cache/`` keyed
by the text hash, so a repeated firing of the same line is instant
and the cache doubles as an audible record beside routine_log.jsonl.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import wave
from pathlib import Path

from core.log import get_logger

log = get_logger("voice_tts")

VOICE = "htet-myat"
SAMPLE_RATE = 24000
MODEL_FILES = ("encoder.onnx", "decoder.onnx", "voice.json")
CACHE_KEEP = 60          # newest WAVs kept; older pruned on write
MAX_TEXT_CHARS = 600     # hard bound before synthesis (compose caps lower)


class VoiceUnavailable(RuntimeError):
    """Model/runtime missing — message says what to install where."""


def _config_dir() -> Path:
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def model_candidates() -> list[Path]:
    return [
        _config_dir() / "voice" / VOICE,
        Path.home() / "voice-spike" / "onnx" / VOICE,
    ]


def find_model_dir() -> Path | None:
    """First candidate holding all three model files, else None."""
    for cand in model_candidates():
        if all((cand / name).is_file() for name in MODEL_FILES):
            return cand
    return None


# ── text cleaning ────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_CHARS_RE = re.compile(r"[*_#>|~]+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-+•]|\d+[.)])\s+")
_URL_RE = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    """Strip markdown/code/URLs so TTS speaks words, not syntax.

    Fenced code blocks vanish entirely (code read aloud is noise);
    inline code keeps its words; emphasis/heading markers, bullets
    and link targets go. Whitespace collapses. Bounded to
    MAX_TEXT_CHARS at a sentence boundary where possible.
    """
    text = _FENCE_RE.sub(" ", text or "")
    text = _URL_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _BULLET_RE.sub("", text)
    text = _MD_CHARS_RE.sub("", text)
    text = " ".join(text.split())
    if len(text) > MAX_TEXT_CHARS:
        cut = text[:MAX_TEXT_CHARS]
        idx = max(cut.rfind("။"), cut.rfind("၊"), cut.rfind("."))
        text = (cut[:idx + 1] if idx >= MAX_TEXT_CHARS // 3
                else cut).strip()
    return text


def split_speech(text: str, limit: int = 200) -> list[str]:
    """Chunk into <=limit-char pieces on Burmese sentence/clause
    boundaries (upstream synthesize.py, unchanged logic)."""
    units = []
    for sentence in re.split(r"(?<=[။!?…\n])\s*", text):
        for clause in re.split(r"(?<=၊)\s*", sentence):
            while len(clause) > limit:
                cut = clause.rfind(" ", 0, limit)
                if cut <= 0:
                    cut = limit
                units.append(clause[:cut])
                clause = clause[cut:].strip()
            if clause.strip():
                units.append(clause.strip())
    pieces: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 1 + len(unit) > limit:
            pieces.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        pieces.append(current)
    return pieces


# ── synthesis ────────────────────────────────────────────────────────

_lock = threading.Lock()
_sessions: dict = {}     # model_dir str -> (encoder, decoder, metadata)


def _load_sessions(model_dir: Path):
    """ONNX sessions + voice metadata, cached per model dir.

    Loading 181 MB per firing would dwarf the 1.5 s synthesis; the
    server is long-lived, so sessions live for the process. The lock
    also serialises synthesis (one voice at a time is plenty).
    """
    key = str(model_dir)
    cached = _sessions.get(key)
    if cached is not None:
        return cached
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise VoiceUnavailable(
            "onnxruntime is not installed in Termux "
            "(pip install onnxruntime)") from exc
    metadata = json.loads(
        (model_dir / "voice.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(
        str(model_dir / "encoder.onnx"), options,
        providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(
        str(model_dir / "decoder.onnx"), options,
        providers=["CPUExecutionProvider"])
    _sessions[key] = (encoder, decoder, metadata)
    return _sessions[key]


def _synthesize_samples(text: str, model_dir: Path):
    """Float32 samples at 24 kHz (upstream loop, adapted)."""
    try:
        import numpy as np
    except ImportError as exc:
        raise VoiceUnavailable(
            "numpy is not installed in Termux (pip install numpy)"
        ) from exc
    from core.voice_frontend.english import to_tokens
    from core.voice_frontend.my_numbers import verbalize
    from core.voice_frontend.nara_frontend import (
        phonemize, prepare_names)

    encoder, decoder, metadata = _load_sessions(model_dir)
    audio = []
    for piece in split_speech(verbalize(text)):
        chars = phonemize(to_tokens(prepare_names(piece)))
        tokens = [metadata["vocab"][c] for c in chars
                  if c in metadata["vocab"]]
        if not tokens:
            raise ValueError("a passage produced no phonemes")
        if len(tokens) > 508:
            raise ValueError("a passage exceeds the phoneme context limit")
        index = int(np.argmin(
            np.abs(np.asarray(metadata["centers"]) - len(tokens))))
        style = np.asarray([metadata["styles"][index]], dtype=np.float32)
        durations, prosody, encoded_text = encoder.run(
            ["durations", "prosody", "text"],
            {"tokens": np.asarray([[0, *tokens, 0]], dtype=np.int64),
             "style": style})
        if durations.min() < 1 or not 1 <= durations.sum() <= 20000:
            raise ValueError("invalid predicted duration")
        samples = decoder.run(None, {
            "prosody": np.repeat(prosody, durations[0], axis=2),
            "text": np.repeat(encoded_text, durations[0], axis=2),
            "style": style,
        })[0].reshape(-1)
        if samples.size < 2400 or not np.isfinite(samples).all():
            raise ValueError("the model produced invalid audio")
        if audio:
            audio.append(np.zeros(4800, dtype=np.float32))  # 0.2 s gap
        audio.append(samples)
    if not audio:
        raise ValueError("nothing to speak after cleaning")
    return np.clip(np.concatenate(audio), -1, 1)


def _wav_bytes(samples) -> bytes:
    import numpy as np
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        out.writeframes((samples * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _cache_path(text: str) -> Path:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
    return _config_dir() / "voice_cache" / f"{VOICE}-{digest}.wav"


def _cache_store(path: Path, wav: bytes) -> None:
    """Write-through cache + prune to the newest CACHE_KEEP files.
    Best-effort: a cache failure never fails the firing."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_bytes(wav)
        os.replace(str(tmp), str(path))
        files = sorted(path.parent.glob("*.wav"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in files[CACHE_KEEP:]:
            stale.unlink(missing_ok=True)
    except OSError:
        log.warning("voice cache store failed", exc_info=True)


def synthesize_wav(text: str) -> bytes:
    """Clean, synthesize (or reuse cache), return WAV bytes.

    Raises VoiceUnavailable when the model/runtime is missing and
    ValueError when nothing speakable remains after cleaning.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("nothing to speak after cleaning")
    cache = _cache_path(cleaned)
    try:
        if cache.is_file() and cache.stat().st_size > 44:
            return cache.read_bytes()
    except OSError:
        pass
    model_dir = find_model_dir()
    if model_dir is None:
        looked = ", ".join(str(p) for p in model_candidates())
        raise VoiceUnavailable(
            f"Htet Myat voice model not found — expected "
            f"{'/'.join(MODEL_FILES)} under one of: {looked}")
    with _lock:
        wav = _wav_bytes(_synthesize_samples(cleaned, model_dir))
    _cache_store(cache, wav)
    return wav
