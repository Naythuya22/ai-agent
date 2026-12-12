"""Speak out loud on demand — the `speak` tool's engine (Release 37).

Device-proven gap 2026-12-10: owner asked ညီ "အသံနဲ့ စမ်းပြောကြည့်ပါ"
and it had no way to speak outside a routine firing — it tried
termux-tts-speak and was blocked. This module is that way: compose a
short Burmese line through the normal cloud seat (or speak the exact
words the owner dictated), synthesize with the Htet Myat voice
(core/voice_tts.py), and play it on the phone speaker via
termux-media-player.

Screen-on path only, stated honestly: HyperOS defers Termux playback
with the screen off (device-proven), so a speak call while the screen
is off may produce no audible sound — routine firings go through the
Launcher APK instead. No template fallback: compose/TTS/player
failure raises with the reason.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from core.log import get_logger
from core.routines import COMPOSE_MAX_TOKENS, trim_spoken

log = get_logger("speak")

SPEAK_MAX_CHARS = 400  # composed lines only; dictated text is chunked, never trimmed
CHUNK_CHARS = 180        # safely under voice_tts MAX_TEXT_CHARS=600 and phoneme limit
MAX_DICTATED_CHARS = 20000
PLAYER = "termux-media-player"
PLAYER_TIMEOUT_S = 120.0

_SPEAK_SYSTEM = (
    "You are ညီ, KoHtet's personal phone agent, speaking out loud to "
    "him in Burmese. Compose ONE short spoken line. Rules: Burmese "
    "only; address him as အကို; 1-3 short sentences, warm and "
    "natural; no markdown, no lists, no emoji, no English; write "
    "numbers as Burmese words; output ONLY the spoken line."
)

_lock = threading.Lock()


def _config_dir() -> Path:
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def compose_speak_line(prompt: str = "", now: datetime | None = None,
                       backend=None) -> str:
    """Compose the spoken line; one retry on empty (R36.1 lesson)."""
    now = now or datetime.now()
    if backend is None:
        from core.agent_backend import AgentBackend
        backend = AgentBackend()
    ask = (prompt or "").strip()
    user = (
        f"Local time now: {now:%Y-%m-%d %H:%M} ({now:%A}), Asia/Yangon. "
        + (f"The owner wants you to say something about: {ask}"
           if ask else
           "The owner asked you to speak and test your voice. "
           "Say a short natural line to him.")
    )
    last_step = None
    for _attempt in range(2):
        step = backend.step(
            system=_SPEAK_SYSTEM,
            messages=[{"role": "user", "content": user}],
            tools=[],
            max_tokens=COMPOSE_MAX_TOKENS,
        )
        text = trim_spoken(getattr(step, "text", "") or "",
                           SPEAK_MAX_CHARS)
        if text:
            return text
        last_step = step
    raise ValueError(
        "model composed an empty line after 2 attempts "
        f"(finish_reason={getattr(last_step, 'finish_reason', '')!r}, "
        f"max_tokens={COMPOSE_MAX_TOKENS})")


def play_wav_bytes(wav: bytes, *, player: str | None = None,
                   run_fn=None) -> Path:
    """Write WAV under CONFIG_DIR and play it; raise honestly if the
    player is missing or fails. Returns the file played."""
    exe = player or shutil.which(PLAYER)
    if not exe:
        raise RuntimeError(
            f"{PLAYER} not found — install Termux:API "
            f"(pkg install termux-api) so ညီ can play its voice")
    import uuid
    path = _config_dir() / f"speak-{uuid.uuid4().hex[:12]}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav)
    run = run_fn or subprocess.run
    proc = run([exe, "play", str(path)],
               capture_output=True, text=True,
               timeout=PLAYER_TIMEOUT_S)
    if getattr(proc, "returncode", 1) != 0:
        err = (getattr(proc, "stderr", "") or "").strip()[:200]
        raise RuntimeError(f"{PLAYER} failed: {err or 'nonzero exit'}")
    # termux-media-player play is async: wait the WAV duration so the
    # next chunk never talks over / replaces this one (R50: parts
    # were skipped when sequential speak calls overwrote one file).
    try:
        import io, wave as _wave
        with _wave.open(io.BytesIO(wav)) as w:
            dur = w.getnframes() / float(w.getframerate() or 24000)
        time.sleep(min(dur + 0.3, PLAYER_TIMEOUT_S))
    except Exception:
        pass
    return path


def speak(text: str = "", prompt: str = "", *,
          now: datetime | None = None, compose_fn=None,
          tts_fn=None, play_fn=None) -> dict:
    """Compose (or take dictated text) -> TTS -> play. Serialised so
    two speak calls never talk over each other. Returns
    {text, wav_bytes, at}. Raises on any failure — no substitute."""
    with _lock:
        started = time.monotonic()
        dictated = " ".join((text or "").split())
        if dictated:
            if len(dictated) > MAX_DICTATED_CHARS:
                raise ValueError(
                    f"text too long to speak in full "
                    f"({len(dictated)} > {MAX_DICTATED_CHARS} chars)")
            line = dictated
        else:
            if compose_fn is not None:
                line = trim_spoken(compose_fn(prompt) or "",
                                   SPEAK_MAX_CHARS)
            else:
                line = compose_speak_line(prompt, now)
            if not line:
                raise ValueError("composed line was empty")
        from core.voice_tts import split_speech
        chunks = split_speech(line, CHUNK_CHARS) or [line]
        spoken = 0
        total_wav = 0
        for chunk in chunks:
            if tts_fn is None:
                from core import voice_tts
                wav = voice_tts.synthesize_wav(chunk)
            else:
                wav = tts_fn(chunk)
            if not wav:
                raise RuntimeError(
                    f"TTS produced no audio at chunk "
                    f"{spoken + 1}/{len(chunks)} — spoken {spoken} "
                    f"of {len(chunks)} chunks")
            if play_fn is not None:
                play_fn(wav)
            else:
                play_wav_bytes(wav)
            spoken += 1
            total_wav += len(wav)
        if spoken != len(chunks):
            raise RuntimeError(
                f"spoken {spoken} of {len(chunks)} chunks")
        result = {
            "text": line,
            "wav_bytes": total_wav,
            "chunks": len(chunks),
            "chunks_spoken": spoken,
            "chars": len(line),
            "at": (now or datetime.now()).isoformat(timespec="seconds"),
            "elapsed_s": round(time.monotonic() - started, 2),
        }
        log.info("spoke %d/%d chunks: %s", spoken, len(chunks), line)
        return result
