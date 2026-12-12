"""Voice routine reminders — schedule store, compose, fire (Release 36).

The owner asked ညီ itself to wake him and remind him of meals and
bedtime by voice: no Android alarm app, no fixed template text, no
fallback line. When a routine fires, ညီ composes the Burmese line
itself through its normal cloud seat machinery and speaks it with the
Htet Myat voice (core/voice_tts.py). Exact-to-the-second timing is
explicitly not required — the caller may prepare ahead.

Who fires it: screen-off playback from Termux is impossible on the
owner's HyperOS (device-proven 2026-12-10: wake-lock and notification
both defer until the screen turns on), so the separate Launcher APK
owns the clock and the speaker. This module is the ညီ side: the
schedule store the owner edits by chatting (tools/routines.py), the
effective-schedule view the APK polls (GET /api/routines), and the
trigger that composes + synthesizes one firing into a WAV
(POST /api/routines/trigger). Nothing here plays audio.

Store: ``<CONFIG_DIR>/routines.json`` — standing times, one-day
overrides, one-day skips. Defaults seed on first use. Writes are
atomic (tmp + os.replace, the usage_store/key_manager pattern) and
construction touches no filesystem: the file appears on first write,
so importing this module is side-effect free. A corrupt or
future-version file degrades to defaults in memory and is left alone
on disk until the next explicit edit (migration-safe: unknown keys
survive a round trip).

Every firing appends one JSON line to
``<CONFIG_DIR>/routine_log.jsonl`` (time, kind, composed text,
success/failure) — the honest record, including LLM/TTS failures.
There is deliberately NO template fallback: if composition fails,
the caller gets the error and the log says so (owner's decision).
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

from core.log import get_logger

log = get_logger("routines")

STORE_NAME = "routines.json"
LOG_NAME = "routine_log.jsonl"
DATA_VERSION = 1

# Routine kinds in day order, with the owner's Burmese labels. The
# kind strings are the wire format (APK + tool + log); labels are for
# the owner and for the compose prompt.
KINDS = ("wake", "breakfast", "lunch", "dinner", "bedtime")
LABELS = {
    "wake": "မနက်နှိုးချိန်",
    "breakfast": "မနက်စာ",
    "lunch": "နေ့လယ်စာ",
    "dinner": "ညစာ",
    "bedtime": "အိပ်ချိန်",
}
# Owner-approved defaults (2026-12-10): wake 06:30 named by him, the
# rest seeded as sensible defaults he will adjust by chatting.
DEFAULT_TIMES = {
    "wake": "06:30",
    "breakfast": "07:30",
    "lunch": "12:00",
    "dinner": "18:30",
    "bedtime": "22:30",
}

# Compose bounds: a spoken line, not an essay. The model is asked for
# 1-3 short sentences; anything longer is trimmed at a sentence
# boundary before TTS so a rambling generation cannot speak for a
# minute. Timeout bounds the whole compose call (the backend's own
# per-attempt socket timeouts still apply underneath).
COMPOSE_MAX_CHARS = 400
COMPOSE_TIMEOUT_S = 90.0
# R36.1 (device-proven 2026-12-10): 220 was consumed entirely by
# Ember's reasoning — trigger returned 502 "model composed an empty
# line" while chat on the same seat worked, because chat steps get
# config.agent_max_tokens() (8192). Reasoning tokens count against
# max_tokens on OpenRouter, so the budget must cover thinking PLUS
# the line. 2048 matches the other bounded one-shot call in
# modes/agent.py (min(2048, agent_max_tokens)); the spoken text is
# still trimmed to COMPOSE_MAX_CHARS before TTS.
COMPOSE_MAX_TOKENS = 2048

_lock = threading.RLock()


def _config_dir() -> Path:
    """config.CONFIG_DIR, resolved late so tests can retarget it."""
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def store_path() -> Path:
    return _config_dir() / STORE_NAME


def log_path() -> Path:
    return _config_dir() / LOG_NAME


def parse_hhmm(value) -> str | None:
    """Normalise "6:30" / "06:30" / "18:30" to "HH:MM", else None."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


def _default_data() -> dict:
    return {
        "version": DATA_VERSION,
        # R37: freshness stamp for the Launcher poll. revision bumps
        # on every edit; updated_at is the wall-clock of that edit.
        "revision": 0,
        "updated_at": None,
        "standing": dict(DEFAULT_TIMES),
        # {"2026-12-11": {"wake": "05:00"}} — one-day time overrides.
        "overrides": {},
        # {"2026-12-11": ["dinner"]} — one-day skips.
        "skips": {},
    }


def _clean_day_map(raw, *, values_are_times: bool) -> dict:
    """Keep only well-formed {date: {kind: HH:MM}} / {date: [kind]}."""
    out: dict = {}
    if not isinstance(raw, dict):
        return out
    for day, entry in raw.items():
        try:
            date.fromisoformat(str(day))
        except ValueError:
            continue
        if values_are_times:
            if not isinstance(entry, dict):
                continue
            kept = {}
            for kind, hhmm in entry.items():
                norm = parse_hhmm(hhmm)
                if kind in KINDS and norm:
                    kept[kind] = norm
            if kept:
                out[str(day)] = kept
        else:
            if not isinstance(entry, (list, tuple)):
                continue
            kept = [k for k in entry if k in KINDS]
            if kept:
                out[str(day)] = kept
    return out


def _normalise(data) -> dict:
    """Coerce whatever was on disk into the current shape.

    Unknown top-level keys are preserved (a newer build's fields must
    survive an older build's edit); known fields are validated kind
    by kind so one bad entry cannot take the whole schedule down.
    """
    if not isinstance(data, dict):
        return _default_data()
    out = dict(data)
    standing = dict(DEFAULT_TIMES)
    raw_standing = data.get("standing")
    if isinstance(raw_standing, dict):
        for kind in KINDS:
            norm = parse_hhmm(raw_standing.get(kind))
            if norm:
                standing[kind] = norm
    out["standing"] = standing
    out["overrides"] = _clean_day_map(data.get("overrides"),
                                      values_are_times=True)
    out["skips"] = _clean_day_map(data.get("skips"),
                                  values_are_times=False)
    rev = data.get("revision")
    out["revision"] = rev if isinstance(rev, int) and rev >= 0 else 0
    upd = data.get("updated_at")
    out["updated_at"] = upd if isinstance(upd, str) and upd else None
    out["version"] = DATA_VERSION
    return out


def load() -> dict:
    """The schedule data; defaults when absent/corrupt. Never raises,
    never writes (seeding happens on first edit, not first read)."""
    try:
        raw = store_path().read_text(encoding="utf-8")
    except OSError:
        return _default_data()
    try:
        return _normalise(json.loads(raw))
    except (ValueError, TypeError):
        log.warning("routines.json is not valid JSON — using defaults "
                    "in memory, file left untouched")
        return _default_data()


def _save(data: dict) -> None:
    """Atomic write: tmp file in the same dir, then os.replace.
    Every save is an edit: bump revision + updated_at (R37) so the
    Launcher poll can tell the schedule changed."""
    data["revision"] = int(data.get("revision") or 0) + 1
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(str(tmp), str(path))


def _prune_past(data: dict, today: date) -> None:
    """Drop override/skip days before today (they can never fire)."""
    for field in ("overrides", "skips"):
        days = data.get(field) or {}
        for day in [d for d in days if d < today.isoformat()]:
            del days[day]


def set_standing(kind: str, hhmm: str) -> dict:
    """Change a routine's everyday time. Returns the new data."""
    norm = _require(kind, hhmm)
    with _lock:
        data = load()
        data["standing"][kind] = norm
        _prune_past(data, date.today())
        _save(data)
        return data


def set_override(kind: str, hhmm: str, day: date) -> dict:
    """One-day time override (e.g. tomorrow wake at 05:00)."""
    norm = _require(kind, hhmm)
    with _lock:
        data = load()
        data["overrides"].setdefault(day.isoformat(), {})[kind] = norm
        # An explicit time for that day un-skips it.
        skipped = data["skips"].get(day.isoformat()) or []
        if kind in skipped:
            skipped.remove(kind)
            if not skipped:
                data["skips"].pop(day.isoformat(), None)
        _prune_past(data, date.today())
        _save(data)
        return data


def set_skip(kind: str, day: date) -> dict:
    """Skip one routine on one day."""
    if kind not in KINDS:
        raise ValueError(f"unknown routine kind: {kind!r} "
                         f"(valid: {', '.join(KINDS)})")
    with _lock:
        data = load()
        skipped = data["skips"].setdefault(day.isoformat(), [])
        if kind not in skipped:
            skipped.append(kind)
        # A skip supersedes a same-day override for that kind.
        over = data["overrides"].get(day.isoformat()) or {}
        over.pop(kind, None)
        if not over:
            data["overrides"].pop(day.isoformat(), None)
        _prune_past(data, date.today())
        _save(data)
        return data


def _require(kind: str, hhmm: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown routine kind: {kind!r} "
                         f"(valid: {', '.join(KINDS)})")
    norm = parse_hhmm(hhmm)
    if not norm:
        raise ValueError(f"invalid time {hhmm!r} — use HH:MM (24h)")
    return norm


def effective_day(data: dict, day: date) -> list[dict]:
    """One day's effective routines, in time order.

    Each entry: {kind, label, time ("HH:MM"), source
    ("standing"|"override"), skipped (bool)}. Skipped entries stay
    listed (the owner/APK should see the skip, not a silent hole).
    """
    iso = day.isoformat()
    overrides = (data.get("overrides") or {}).get(iso) or {}
    skipped = set((data.get("skips") or {}).get(iso) or [])
    entries = []
    for kind in KINDS:
        if kind in overrides:
            hhmm, source = overrides[kind], "override"
        else:
            hhmm, source = data["standing"][kind], "standing"
        entries.append({
            "kind": kind,
            "label": LABELS[kind],
            "time": hhmm,
            "source": source,
            "skipped": kind in skipped,
        })
    entries.sort(key=lambda e: (e["time"], KINDS.index(e["kind"])))
    return entries


def next_firing(data: dict, now: datetime) -> dict | None:
    """The next non-skipped routine strictly after ``now``.

    Searches today + the next 7 days (overrides/skips are one-day, so
    a standing routine always exists within a day unless every kind
    is skipped for a week — then None, stated honestly).
    Returns {kind, label, date, time, at (ISO local datetime)}.
    """
    for offset in range(8):
        day = now.date() + timedelta(days=offset)
        for entry in effective_day(data, day):
            if entry["skipped"]:
                continue
            hour, minute = (int(p) for p in entry["time"].split(":"))
            at = datetime.combine(day, dtime(hour, minute))
            if at > now:
                return {
                    "kind": entry["kind"],
                    "label": entry["label"],
                    "date": day.isoformat(),
                    "time": entry["time"],
                    "at": at.isoformat(timespec="seconds"),
                }
    return None


def schedule_view(now: datetime | None = None) -> dict:
    """The GET /api/routines payload: standing, today, tomorrow,
    overrides, skips, next firing. Pure read."""
    now = now or datetime.now()
    data = load()
    today, tomorrow = now.date(), now.date() + timedelta(days=1)
    return {
        "revision": data.get("revision", 0),
        "updated_at": data.get("updated_at"),
        "standing": {k: data["standing"][k] for k in KINDS},
        "labels": dict(LABELS),
        "today": {"date": today.isoformat(),
                  "routines": effective_day(data, today)},
        "tomorrow": {"date": tomorrow.isoformat(),
                     "routines": effective_day(data, tomorrow)},
        "overrides": data["overrides"],
        "skips": data["skips"],
        "next": next_firing(data, now),
        "now": now.isoformat(timespec="seconds"),
    }


# ── compose ──────────────────────────────────────────────────────────

_COMPOSE_SYSTEM = (
    "You are ညီ, KoHtet's personal phone agent, speaking out loud to "
    "him in Burmese. You compose ONE short spoken reminder line for a "
    "daily routine moment. Rules: Burmese only; address him as အကို; "
    "1-3 short sentences, warm and natural, different every time; no "
    "markdown, no lists, no emoji, no English; write numbers as "
    "Burmese words; output ONLY the spoken line, nothing else."
)


def compose_prompt(kind: str, now: datetime) -> str:
    """The user turn handed to the cloud seat for one firing."""
    weekday = now.strftime("%A")
    prompt = (
        f"Routine moment: {kind} ({LABELS[kind]}). "
        f"Local time now: {now:%Y-%m-%d %H:%M} ({weekday}), Asia/Yangon. "
        f"Compose the spoken Burmese line for this moment."
    )
    if kind == "wake":
        # R48 team-brief auto-pull piggybacks wake compose, in a
        # background thread (once/day, explicit URL only) so the
        # wake voice never waits on the network.
        try:
            from core import team_brief
            team_brief.maybe_auto_sync_async()
        except Exception:
            log.exception("team-brief auto-sync hook failed; "
                          "wake line only")
        # R43 proactive noticing piggybacks this compose call.
        try:
            from core import noticing
            prompt += noticing.prompt_block(now)
        except Exception:
            log.exception("noticing prompt block failed; wake line only")
    return prompt


def trim_spoken(text: str, max_chars: int = COMPOSE_MAX_CHARS) -> str:
    """Bound a composed line at a sentence boundary (။/၊/.)."""
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    for sep in ("။", "၊", "."):
        idx = cut.rfind(sep)
        if idx >= max_chars // 3:
            return cut[:idx + 1].strip()
    return cut.strip()


def compose_line(kind: str, now: datetime | None = None,
                 backend=None) -> str:
    """Compose the spoken line via the normal cloud seat machinery.

    ``backend`` is injectable for tests; by default a fresh
    AgentBackend (the same one-shot pattern as reflect/summarize).
    Raises on any failure — no template substitute, by owner's
    decision. Bounded by COMPOSE_TIMEOUT_S around the step call.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown routine kind: {kind!r}")
    now = now or datetime.now()
    if backend is None:
        from core.agent_backend import AgentBackend
        backend = AgentBackend()
    deadline = time.monotonic() + COMPOSE_TIMEOUT_S
    # One retry on an empty line: a reasoning seat can still spend a
    # whole budget thinking (finish_reason="length", empty text), and
    # a fresh attempt usually lands. Still no template substitute —
    # a second empty raises with the diagnosis attached.
    last_step = None
    for _attempt in range(2):
        step = backend.step(
            system=_COMPOSE_SYSTEM,
            messages=[{"role": "user",
                       "content": compose_prompt(kind, now)}],
            tools=[],
            max_tokens=COMPOSE_MAX_TOKENS,
        )
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"compose exceeded {COMPOSE_TIMEOUT_S:.0f}s bound")
        # Wake line may carry one noticing paragraph (R43).
        limit = 700 if kind == "wake" else COMPOSE_MAX_CHARS
        raw = getattr(step, "text", "") or ""
        if kind == "wake":
            # R45: a trailing HABIT: line is an observation for the
            # habit store, never spoken aloud.
            try:
                from core import habits
                raw = habits.extract_and_record(raw, day=now.date())
            except Exception:
                log.exception("habit extract failed; line kept")
        text = trim_spoken(raw, limit)
        if text:
            if kind == "wake":
                try:
                    from core import noticing
                    note = noticing.extract_noticing(text)
                    if note:
                        noticing.record(now.date(), note)
                except Exception:
                    log.exception("noticing record failed")
            return text
        last_step = step
    raise ValueError(
        "model composed an empty line after 2 attempts "
        f"(finish_reason={getattr(last_step, 'finish_reason', '')!r}, "
        f"usage={getattr(last_step, 'usage', {})!r}, "
        f"reasoning_chars={len(getattr(last_step, 'reasoning', '') or '')}, "
        f"max_tokens={COMPOSE_MAX_TOKENS})")


# ── pre-compose cache (R37) ──────────────────────────────────────────
# Compose+TTS latency is 10-60 s; at 06:30 that is a late wake line.
# The server has no scheduler thread, so pre-composition piggybacks
# on the Launcher's schedule poll (GET /api/routines, every ~15 min
# from v0.3): when the next firing is within PRECOMPOSE_WINDOW_S, a
# background thread composes + synthesizes ahead and caches the WAV
# keyed by (kind, date, scheduled time). fire() consumes a fresh
# cache entry instead of composing at the bell. A schedule edit
# changes the key, so a stale line for an old time never plays; the
# entry also expires. Failure to pre-compose is logged and fire()
# composes live as before — still no template substitute.

PRECOMPOSE_WINDOW_S = 30 * 60
PRECOMPOSE_TTL_S = 45 * 60

_precomposed: dict[tuple, dict] = {}
_precomposing: set[tuple] = set()


def _precompose_key(firing: dict) -> tuple:
    return (firing["kind"], firing["date"], firing["time"])


def precompose_now(firing: dict, now: datetime | None = None, *,
                   compose_fn=None, tts_fn=None) -> bool:
    """Compose+synthesize one firing into the cache (synchronous;
    the async wrapper below is what the poll path calls)."""
    key = _precompose_key(firing)
    now = now or datetime.now()
    with _lock:
        if key in _precomposing:
            return False
        _precomposing.add(key)
    try:
        kind = firing["kind"]
        if compose_fn is None:
            text = compose_line(kind, now)
        else:
            text = trim_spoken(compose_fn(kind, now) or "")
            if not text:
                raise ValueError("composed line was empty")
        if tts_fn is None:
            from core import voice_tts
            wav = voice_tts.synthesize_wav(text)
        else:
            wav = tts_fn(text)
        if not wav:
            raise ValueError("TTS produced no audio")
    except Exception as exc:
        log.warning("pre-compose %s failed: %s", key,
                    f"{type(exc).__name__}: {exc}")
        return False
    finally:
        with _lock:
            _precomposing.discard(key)
    with _lock:
        _precomposed[key] = {
            "text": text, "wav": wav,
            "expires": time.monotonic() + PRECOMPOSE_TTL_S,
        }
    log.info("pre-composed %s: %s", key, text)
    return True


def maybe_precompose(now: datetime | None = None) -> bool:
    """Poll-path hook: if the next firing is near and not cached,
    start a background pre-compose. Returns True if one started."""
    now = now or datetime.now()
    firing = next_firing(load(), now)
    if not firing:
        return False
    at = datetime.fromisoformat(firing["at"])
    if not (0 < (at - now).total_seconds() <= PRECOMPOSE_WINDOW_S):
        return False
    key = _precompose_key(firing)
    with _lock:
        entry = _precomposed.get(key)
        if entry and entry["expires"] > time.monotonic():
            return False
        if key in _precomposing:
            return False
    threading.Thread(
        target=precompose_now, args=(firing, now),
        name=f"precompose-{firing['kind']}", daemon=True).start()
    return True


def _take_precomposed(kind: str, now: datetime) -> dict | None:
    """Fresh cache entry for this kind firing now, else None.
    Matches on kind+date with the scheduled time within the TTL
    window before now, so an edited-away time cannot match."""
    today = now.date()
    effective = {e["kind"]: e["time"]
                 for e in effective_day(load(), today)}
    want = (kind, today.isoformat(), effective.get(kind))
    with _lock:
        for key in list(_precomposed):
            if _precomposed[key]["expires"] <= time.monotonic():
                del _precomposed[key]
        return _precomposed.pop(want, None)


# ── fire ─────────────────────────────────────────────────────────────

def _append_log(entry: dict) -> None:
    """One JSON line per firing; a log failure never breaks firing."""
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        log.warning("routine log append failed", exc_info=True)


def fire(kind: str, now: datetime | None = None, *,
         compose_fn=None, tts_fn=None) -> dict:
    """Compose + synthesize one routine firing.

    Returns {kind, text, wav (bytes), at}. Raises ValueError for an
    unknown kind and whatever compose/TTS raise otherwise — after
    logging the failure. ``compose_fn(kind, now) -> str`` and
    ``tts_fn(text) -> bytes`` are injectable for tests; defaults are
    the real LLM compose and the Htet Myat TTS.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown routine kind: {kind!r} "
                         f"(valid: {', '.join(KINDS)})")
    now = now or datetime.now()
    entry = {
        "at": now.isoformat(timespec="seconds"),
        "kind": kind,
        "label": LABELS[kind],
        "text": None,
        "ok": False,
        "error": None,
    }
    try:
        cached = (_take_precomposed(kind, now)
                  if compose_fn is None and tts_fn is None else None)
        if cached is not None:
            text, wav = cached["text"], cached["wav"]
            entry["precomposed"] = True
        else:
            if compose_fn is None:
                text = compose_line(kind, now)
            else:
                text = trim_spoken(compose_fn(kind, now) or "")
                if not text:
                    raise ValueError("composed line was empty")
            if tts_fn is None:
                from core import voice_tts
                wav = voice_tts.synthesize_wav(text)
            else:
                wav = tts_fn(text)
            if not wav:
                raise ValueError("TTS produced no audio")
        entry["text"] = text
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        _append_log(entry)
        log.warning("routine %s firing failed: %s", kind, entry["error"])
        raise
    entry["ok"] = True
    entry["wav_bytes"] = len(wav)
    _append_log(entry)
    log.info("routine %s fired: %s", kind, text)
    return {"kind": kind, "text": text, "wav": wav,
            "at": entry["at"]}
