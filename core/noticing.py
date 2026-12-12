"""Proactive noticing (R43) — ညီ looks at his own data once a day.

Owner's design (2026-12-12): not named tasks. At the wake routine,
ညီ itself reviews a compact digest of his data and decides whether
there is something KoHtet should know — including things KoHtet did
not notice. Guardrails agreed with the owner:

- at most ONE proactive paragraph per day (piggybacks the wake
  compose call — no extra token call, no Launcher change);
- evidence-based: numbers/dates from the data, never invented;
- if nothing is genuinely worth saying, say nothing extra;
- stale finance snapshot (>48h) => no finance claims at all;
- a noticing log records what was said, is fed back into the next
  compose (no repeats), and carries owner feedback (wrong/useful)
  so ညီ learns what not to say again;
- off switch by chat (tools/noticing_tools.py).

Store: ``<CONFIG_DIR>/noticing-log.json`` — {enabled, entries[]}.
Construction/import touches no filesystem; corrupt file degrades to
defaults in memory and is left alone until the next explicit write.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, timezone
from pathlib import Path

from core.log import get_logger

log = get_logger("noticing")

STORE_NAME = "noticing-log.json"
DATA_VERSION = 1
STALE_FINANCE_HOURS = 48
MAX_ENTRIES = 60
DIGEST_MAX_CHARS = 2500
MARKER = "သတိထားမိတာ:"

_lock = threading.RLock()

_SNAPSHOT_CANDIDATES = (
    "/storage/emulated/0/Download/FinanceBridge/finance-snapshot.json",
    "~/storage/downloads/FinanceBridge/finance-snapshot.json",
    "/sdcard/Download/FinanceBridge/finance-snapshot.json",
)


def _config_dir() -> Path:
    try:
        import config
        return Path(config.CONFIG_DIR)
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"


def store_path() -> Path:
    env = os.environ.get("NOTICING_LOG_PATH")
    if env:
        return Path(env).expanduser()
    return _config_dir() / STORE_NAME


def _default() -> dict:
    return {"version": DATA_VERSION, "enabled": True, "entries": []}


def _load() -> dict:
    p = store_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return _default()
    if not isinstance(raw, dict):
        return _default()
    data = _default()
    data["enabled"] = bool(raw.get("enabled", True))
    entries = raw.get("entries")
    if isinstance(entries, list):
        data["entries"] = [e for e in entries if isinstance(e, dict)][-MAX_ENTRIES:]
    return data


def _save(data: dict) -> None:
    p = store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, p)


def is_enabled() -> bool:
    with _lock:
        return _load()["enabled"]


def set_enabled(on: bool) -> bool:
    with _lock:
        data = _load()
        data["enabled"] = bool(on)
        _save(data)
        return data["enabled"]


def entries() -> list:
    with _lock:
        return list(_load()["entries"])


def said_on(day: date) -> bool:
    """True if a noticing paragraph was already recorded that day."""
    iso = day.isoformat()
    return any(e.get("date") == iso for e in entries())


def record(day: date, text: str) -> bool:
    """Record today's noticing paragraph. One per day — second call
    for the same date is refused (returns False)."""
    text = " ".join((text or "").split())[:500]
    if not text:
        return False
    with _lock:
        data = _load()
        if any(e.get("date") == day.isoformat() for e in data["entries"]):
            return False
        data["entries"].append(
            {"date": day.isoformat(), "text": text, "feedback": None})
        data["entries"] = data["entries"][-MAX_ENTRIES:]
        _save(data)
        return True


def set_feedback(mark: str) -> dict | None:
    """Mark the most recent entry 'wrong' or 'useful'. Returns it."""
    if mark not in ("wrong", "useful"):
        raise ValueError(f"unknown feedback mark: {mark!r}")
    with _lock:
        data = _load()
        if not data["entries"]:
            return None
        data["entries"][-1]["feedback"] = mark
        _save(data)
        return dict(data["entries"][-1])


def forget_match(match: str) -> list:
    """Remove noticing entries containing ``match`` (R44 — forget
    spans all three memory stores). Returns removed descriptions."""
    m = (match or "").strip().lower()
    if not m:
        return []
    with _lock:
        data = _load()
        removed = [f"noticing: {e.get('date', '?')} {e.get('text', '')}"
                   for e in data["entries"]
                   if m in str(e.get("text", "")).lower()]
        if removed:
            data["entries"] = [
                e for e in data["entries"]
                if m not in str(e.get("text", "")).lower()]
            _save(data)
        return removed


def extract_noticing(spoken: str) -> str:
    """The noticing paragraph from a composed wake line, or ''."""
    idx = (spoken or "").find(MARKER)
    if idx < 0:
        return ""
    return spoken[idx + len(MARKER):].strip()


# ── data digest ──────────────────────────────────────────────────────

def _snapshot() -> dict | None:
    env = os.environ.get("FINANCE_SNAPSHOT_PATH")
    paths = [Path(env).expanduser()] if env else [
        Path(c).expanduser() for c in _SNAPSHOT_CANDIDATES]
    for p in paths:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and \
                        data.get("kind") == "nyi-bridge-snapshot":
                    return data
                return None
        except Exception:
            return None
    return None


def _snapshot_age_hours(data: dict, now: datetime) -> float | None:
    try:
        ts = datetime.fromisoformat(
            str(data.get("exportedAt") or "").replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (now.astimezone(timezone.utc) - ts).total_seconds() / 3600
    except Exception:
        return None


def _kyat(n) -> str:
    try:
        return f"{int(n):,} ကျပ်"
    except Exception:
        return f"{n} ကျပ်"


def finance_digest(now: datetime) -> str:
    """Compact finance section, or '' when missing/stale (>48h)."""
    data = _snapshot()
    if data is None:
        return ""
    age = _snapshot_age_hours(data, now)
    if age is None or age > STALE_FINANCE_HOURS:
        return ""
    t = data.get("totals") or {}
    lines = [f"ငွေစာရင်း (snapshot {age:.0f} နာရီ အရင်က): "
             f"လက်ကျန် {_kyat(t.get('walletsTotal', 0))}, "
             f"ရစရာ {_kyat(t.get('receivable', 0))}, "
             f"ပေးစရာ {_kyat(t.get('payable', 0))}, "
             f"အသားတင် {_kyat(t.get('netWorth', 0))}"]
    months = data.get("months") or []
    if months:
        m = months[0]
        lines.append(
            f"ဒီလ ({m.get('month')}): ဝင်ငွေ {_kyat(m.get('income', 0))}, "
            f"ထွက်ငွေ {_kyat(m.get('expense', 0))}, "
            f"ကျန် {_kyat(m.get('net', 0))}")
    for d in (data.get("debts") or [])[:8]:
        due = f", ပေးရမည့်ရက် {d['dueDate']}" if d.get("dueDate") else ""
        kind = "ရစရာ" if d.get("direction") == "owe_me" else "ပေးစရာ"
        lines.append(f"အကြွေး {kind}: {d.get('person')} "
                     f"ကျန် {_kyat(d.get('remaining', 0))}{due}")
    for g in (data.get("goals") or [])[:4]:
        lines.append(f"ပန်းတိုင်: {g.get('name')} "
                     f"{_kyat(g.get('saved', 0))}/{_kyat(g.get('target', 0))} "
                     f"({g.get('pct', 0)}%)")
    for tx in (data.get("recentTransactions") or [])[:5]:
        lines.append(f"စာရင်း: {tx.get('date')} {tx.get('type')} "
                     f"{_kyat(tx.get('amount', 0))} "
                     f"{tx.get('category') or ''} {tx.get('note') or ''}".strip())
    return "\n".join(lines)


def memory_digest() -> str:
    p = _config_dir() / "memory.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return ""
    facts = raw.get("facts") or []
    texts = []
    for f in facts[-8:]:
        texts.append(str(f.get("text") if isinstance(f, dict) else f))
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    return "မှတ်ထားတာတွေ:\n" + "\n".join(f"- {t[:160]}" for t in texts)


def _importance(line: str, now: datetime) -> int:
    """R46 importance weight: deadline > money > convenience.
    Debt lines with a due date inside 7 days rank first; then other
    debts/payable, month totals, goals, recent entries, memory."""
    import re
    if line.startswith("အကြွေး"):
        m = re.search(r"ပေးရမည့်ရက် (\d{4}-\d{2}-\d{2})", line)
        if m:
            try:
                due = datetime.fromisoformat(m.group(1)).date()
                days = (due - now.date()).days
                if days < 0:
                    return 100          # overdue
                if days <= 7:
                    return 90 - days    # due soon
                return 60
            except Exception:
                return 60
        return 65
    if line.startswith("ငွေစာရင်း"):
        return 70
    if line.startswith("ဒီလ"):
        return 50
    if line.startswith("ပန်းတိုင်"):
        return 40
    if line.startswith("စာရင်း"):
        return 30
    return 10


def build_digest(now: datetime) -> str:
    """Digest ordered by importance BEFORE truncation, so the cap
    can never silently drop the most important line (R46)."""
    lines = []
    for part in (finance_digest(now), memory_digest()):
        lines.extend(ln for ln in part.splitlines() if ln.strip())
    lines.sort(key=lambda ln: -_importance(ln, now))
    return "\n".join(lines)[:DIGEST_MAX_CHARS]


def prompt_block(now: datetime) -> str:
    """Extra compose-prompt section for the wake routine, or '' when
    proactive is off / already said today / no data to look at."""
    if not is_enabled():
        return ""
    # R45 habit learning rides the same compose call (no extra
    # token call): active habits + HABIT: observation instruction,
    # present even when noticing itself stays silent today.
    try:
        from core import habits
        habit_block = habits.prompt_block(now.date())
    except Exception:
        log.exception("habit prompt block failed")
        habit_block = ""
    if said_on(now.date()):
        return habit_block
    digest = build_digest(now)
    if not digest:
        return habit_block
    past = entries()[-7:]
    past_lines = []
    for e in past:
        fb = {"wrong": " [အကို: မှားတယ်]",
              "useful": " [အကို: အကျိုးရှိတယ်]"}.get(e.get("feedback"), "")
        past_lines.append(f"- {e.get('date')}: {e.get('text')}{fb}")
    past_text = ("\nအရင် ပြောဖူးတာတွေ (ထပ်မပြောနဲ့, မှားတယ်လို့ "
                 "မှတ်ထားတာမျိုး ရှောင်):\n" + "\n".join(past_lines)
                 if past_lines else "")
    return (
        "\n\nProactive noticing: below is a digest of KoHtet's own "
        "data. Look at it yourself and decide — is there ONE thing "
        "genuinely worth him knowing today, something useful or "
        "something he may not have noticed? If yes, after the wake "
        f"line add ONE short paragraph starting exactly with "
        f"'{MARKER}' citing the actual numbers/dates from the data "
        "(evidence, never invented). If nothing is genuinely worth "
        "saying, add NOTHING extra — silence is correct and "
        "preferred over filler. Choose by importance: deadline "
        "first, then money at risk, then convenience. Never repeat "
        "a past noticing. "
        "This is at most once a day.\n"
        f"Data digest:\n{digest}{past_text}"
    ) + habit_block
