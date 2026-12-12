"""Habit learning (R45) — ညီ notices KoHtet's patterns himself.

Owner's design (2026-12-12, stage 3): not named tasks. ညီ watches
for repeated patterns — times, routines, preferences, repeated
requests, finance patterns — and remembers them, within guardrails:

- a habit needs >= 3 observations on DISTINCT days, each with its
  evidence date recorded mechanically here (the model proposes an
  observation; it cannot fabricate the count);
- at 3 observations the habit enters the memory gate as an
  INFERENCE (quarantine, unverified) — never straight to active;
- promotion to active only after the 14-day quarantine with the
  pattern still alive, or by owner confirmation in chat;
- never secret, never sensitive inference (health, family conflict,
  politics, religion) — refused at intake;
- capped (30), decays when contradicted twice or unseen 45 days;
- owner can list / confirm / delete habits by chat
  (tools/habit_tools.py); memory_forget spans this store too;
- no extra token call: observations ride the wake compose (a
  trailing HABIT: line, stripped before speaking) or a normal chat
  turn's habit_observe tool call; the promote/decay sweep rides
  the wake prompt build.

Store: ``<CONFIG_DIR>/habits.json``. Import/construction touches no
filesystem; a corrupt file degrades to empty in memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from core.log import get_logger

log = get_logger("habits")

STORE_NAME = "habits.json"
DATA_VERSION = 1
MIN_OBSERVATIONS = 3
QUARANTINE_DAYS = 14
DECAY_UNSEEN_DAYS = 45
MAX_HABITS = 30
TEXT_MAX = 200
MARKER = "HABIT:"

_lock = threading.RLock()
_KEY_RE = re.compile(r"[^a-z0-9]+")

# Sensitive inference is never learned, however often observed.
_SENSITIVE = (
    "health", "illness", "disease", "diagnos", "depress", "anxiety",
    "wife", "husband", "marriage", "divorce", "family conflict",
    "politic", "religion", "religious", "ethnic", "sexual",
    "ကျန်းမာရေး", "ရောဂါ", "မိန်းမ", "ယောက်ျား", "အိမ်ထောင်",
    "ကွာရှင်း", "နိုင်ငံရေး", "ဘာသာရေး", "လူမျိုး",
)


class HabitError(ValueError):
    """An intake refusal the caller should surface."""


def _config_dir() -> Path:
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def store_path() -> Path:
    env = os.environ.get("HABITS_PATH")
    if env:
        return Path(env).expanduser()
    return _config_dir() / STORE_NAME


def _default() -> dict:
    return {"version": DATA_VERSION, "habits": []}


def _load() -> dict:
    try:
        raw = json.loads(store_path().read_text(encoding="utf-8"))
    except Exception:
        return _default()
    if not isinstance(raw, dict) or not isinstance(
            raw.get("habits"), list):
        return _default()
    return {"version": DATA_VERSION,
            "habits": [h for h in raw["habits"] if isinstance(h, dict)]}


def _save(data: dict) -> None:
    p = store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, p)


def slug(text: str) -> str:
    s = _KEY_RE.sub("-", (text or "").strip().lower()).strip("-")
    if not s:  # Burmese-only text: stable hash slug
        s = "h" + hashlib.sha256(
            (text or "").strip().encode("utf-8")).hexdigest()[:10]
    return s[:41].strip("-") or "habit"


def _check_intake(text: str) -> str:
    text = " ".join((text or "").split())[:TEXT_MAX]
    if not text:
        raise HabitError("habit text must not be empty")
    low = text.lower()
    for word in _SENSITIVE:
        if word in low:
            raise HabitError(
                "sensitive inference (health/family/politics/"
                "religion) is never learned as a habit")
    from memory import contains_secret
    if contains_secret(text):
        raise HabitError("credential-shaped secret — refused")
    return text


def _find(data: dict, key: str) -> dict | None:
    for h in data["habits"]:
        if h.get("key") == key:
            return h
    return None


def _gate_key(h: dict) -> str:
    return ("habit-" + h["key"])[:41].strip("-")


def _enter_quarantine(h: dict) -> None:
    """3rd distinct-day observation: propose to the memory gate as
    inference. Failure leaves the habit a candidate (retried on the
    next observation), never breaks the caller."""
    try:
        from core import memorygate
        out = memorygate.propose(
            _gate_key(h),
            f"အလေ့အထ: {h['text']} "
            f"(သတိထားမိ {len(h['observations'])} ကြိမ်: "
            f"{', '.join(h['observations'])})",
            "inference",
            evidence="habit observations " +
                     ", ".join(h["observations"]))
        h["gate_id"] = out["entry"]["id"]
        h["status"] = "quarantine"
        h["quarantine_since"] = h["observations"][-1]
    except Exception as e:
        log.warning("habit quarantine propose failed (%s: %s)",
                    type(e).__name__, e)


def observe(text: str, day: date | None = None,
            contradicts: bool = False) -> dict:
    """Record one observation of a pattern. Same-day repeats count
    once. Returns the habit dict (status candidate/quarantine/
    active/decayed). Raises HabitError on sensitive/secret text."""
    text = _check_intake(text)
    day = day or date.today()
    iso = day.isoformat()
    key = slug(text)
    with _lock:
        data = _load()
        h = _find(data, key)
        if h is None:
            if contradicts:
                raise HabitError("no such habit to contradict")
            h = {"id": "hab_" + hashlib.sha256(
                     key.encode()).hexdigest()[:10],
                 "key": key, "text": text, "observations": [],
                 "contradictions": 0, "status": "candidate",
                 "gate_id": None, "quarantine_since": None}
            data["habits"].append(h)
        if contradicts:
            h["contradictions"] = int(h.get("contradictions", 0)) + 1
            if h["contradictions"] >= 2:
                _decay(h)
        else:
            if iso not in h["observations"]:
                h["observations"].append(iso)
                h["observations"].sort()
            if h["status"] == "decayed":
                h["status"] = "candidate"
                h["contradictions"] = 0
            if (h["status"] == "candidate"
                    and len(h["observations"]) >= MIN_OBSERVATIONS):
                _enter_quarantine(h)
        _enforce_cap(data)
        _save(data)
        return dict(h)


def _decay(h: dict) -> None:
    h["status"] = "decayed"
    if h.get("gate_id"):
        try:
            from core import memorygate
            memorygate.kill(h["gate_id"])
        except Exception:
            pass
        h["gate_id"] = None


def _enforce_cap(data: dict) -> None:
    """Cap 30: decayed first, then oldest-seen candidates; active
    and quarantined habits are never evicted by the cap."""
    while len(data["habits"]) > MAX_HABITS:
        pool = [h for h in data["habits"]
                if h.get("status") in ("decayed", "candidate")]
        if not pool:
            break
        pool.sort(key=lambda h: (h.get("status") != "decayed",
                                 (h.get("observations") or [""])[-1]))
        data["habits"].remove(pool[0])


def sweep(today: date | None = None) -> dict:
    """Promote/decay pass. Rides the wake prompt build — no token
    call of its own. Promotion: quarantine >= 14 days, pattern
    still observed within those 14 days, contradictions < 2.
    Decay: unseen > 45 days (candidates and active alike)."""
    today = today or date.today()
    promoted, decayed = [], []
    with _lock:
        data = _load()
        changed = False
        for h in data["habits"]:
            obs = h.get("observations") or []
            if not obs or h.get("status") == "decayed":
                continue
            last = date.fromisoformat(obs[-1])
            if (today - last).days > DECAY_UNSEEN_DAYS:
                _decay(h)
                decayed.append(h["key"])
                changed = True
                continue
            if h.get("status") == "quarantine" and \
                    h.get("quarantine_since"):
                since = date.fromisoformat(h["quarantine_since"])
                if (today - since).days >= QUARANTINE_DAYS and \
                        (today - last).days <= QUARANTINE_DAYS and \
                        int(h.get("contradictions", 0)) < 2:
                    if _promote(h):
                        promoted.append(h["key"])
                        changed = True
        if changed:
            _save(data)
    return {"promoted": promoted, "decayed": decayed}


def _promote(h: dict) -> bool:
    try:
        from core import memorygate
        if h.get("gate_id"):
            memorygate.promote(h["gate_id"],
                               "habit quarantine served, pattern "
                               "still observed")
        h["status"] = "active"
        return True
    except Exception as e:
        log.warning("habit promote failed (%s: %s)",
                    type(e).__name__, e)
        return False


def confirm(match: str) -> dict:
    """Owner confirmation by chat: promote now, whatever the stage
    (still needs the 3-observation evidence unless the owner is
    confirming a candidate he himself described — owner word is
    the evidence then)."""
    m = (match or "").strip().lower()
    with _lock:
        data = _load()
        for h in data["habits"]:
            if m and (m in h.get("key", "") or
                      m in h.get("text", "").lower()):
                if h.get("status") == "candidate":
                    _enter_quarantine(h)
                if not _promote(h):
                    raise HabitError("promotion failed — see log")
                _save(data)
                return dict(h)
    raise HabitError(f"no habit matching {match!r}")


def delete(match: str) -> list:
    m = (match or "").strip().lower()
    if not m:
        return []
    with _lock:
        data = _load()
        removed, kept = [], []
        for h in data["habits"]:
            if m in h.get("key", "") or m in h.get("text", "").lower():
                if h.get("gate_id"):
                    try:
                        from core import memorygate
                        memorygate.kill(h["gate_id"])
                    except Exception:
                        pass
                removed.append(f"habit: {h.get('text', '')}")
            else:
                kept.append(h)
        if removed:
            data["habits"] = kept
            _save(data)
        return removed


def forget_match(match: str) -> list:
    """memory_forget spans this store too (R45)."""
    return delete(match)


def list_habits() -> list:
    with _lock:
        return [dict(h) for h in _load()["habits"]]


def active_habits() -> list:
    return [h for h in list_habits() if h.get("status") == "active"]


def prompt_block(today: date | None = None) -> str:
    """Wake-compose section: active habits to use, candidates being
    watched, and the HABIT: observation line instruction. Runs the
    promote/decay sweep first (piggyback, no token call)."""
    try:
        sweep(today)
    except Exception:
        log.exception("habit sweep failed")
    habits = list_habits()
    active = [h for h in habits if h.get("status") == "active"]
    watching = [h for h in habits
                if h.get("status") in ("candidate", "quarantine")]
    lines = []
    if active:
        lines.append("KoHtet's known habits (use them naturally, "
                     "prepare ahead where it helps):")
        lines += [f"- {h['text']}" for h in active[:10]]
    if watching:
        lines.append("Patterns being watched (not yet habits — do "
                     "not rely on them):")
        lines += [f"- {h['text']} (seen "
                  f"{len(h.get('observations') or [])}x)"
                  for h in watching[:10]]
    lines.append(
        "Habit learning: if the data above shows a repeated "
        "pattern in KoHtet's times, routines, preferences, "
        "requests or finance behaviour, append ONE final line "
        f"'{MARKER} <short pattern>' — it is recorded silently, "
        "never spoken. Only a genuine repeated pattern; if none, "
        "append nothing. Never health, family, politics or "
        "religion patterns.")
    return "\n\n" + "\n".join(lines)


def extract_and_record(spoken: str, day: date | None = None) -> str:
    """Strip a trailing HABIT: line from a composed wake line and
    record it as today's observation. Returns the spoken text."""
    text = spoken or ""
    idx = text.rfind(MARKER)
    if idx < 0:
        return text
    pattern = text[idx + len(MARKER):].strip().splitlines()
    cleaned = text[:idx].rstrip()
    if pattern and pattern[0].strip():
        try:
            observe(pattern[0].strip(), day=day)
        except HabitError as e:
            log.info("habit observation refused: %s", e)
        except Exception:
            log.exception("habit observation failed")
    return cleaned
