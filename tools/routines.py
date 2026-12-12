"""Voice routine reminder tools for agent mode (Release 36).

The owner edits his wake/meal/bedtime voice reminders by chatting:
"မနက်ဖြန် ၅ နာရီ နှိုး" (one-day override), "နှိုးချိန်ကို ၆ ခွဲ
ပြောင်းလိုက်" (standing change), "ဒီနေ့ ညစာ သတိမပေးနဲ့" (skip),
"သတိပေးချိန်တွေ ပြကြည့်" (list). These two tools are that surface;
the store and firing live in core/routines.py. The Launcher APK
reads the same store over HTTP and does the actual waking/speaking.
"""
from __future__ import annotations

from datetime import date, timedelta

from core import routines


def _fmt_day(day: date, entries: list[dict]) -> str:
    parts = []
    for e in entries:
        mark = ""
        if e["skipped"]:
            mark = " (skipped)"
        elif e["source"] == "override":
            mark = " (one-day override)"
        parts.append(f"{e['label']} [{e['kind']}] {e['time']}{mark}")
    return f"{day.isoformat()}: " + "; ".join(parts)


def list_routines() -> str:
    """Show the voice routine reminder schedule (သတိပေးချိန်ဇယား):
    standing wake/breakfast/lunch/dinner/bedtime times, today's and
    tomorrow's effective times including one-day overrides and
    skips, and the next firing.

    Use when the owner asks what time he will be woken/reminded
    (e.g. "သတိပေးချိန်တွေ ပြကြည့်", "မနက်ဖြန် ဘယ်နာရီ နှိုးမလဲ").
    """
    try:
        view = routines.schedule_view()
        today = date.fromisoformat(view["today"]["date"])
        tomorrow = date.fromisoformat(view["tomorrow"]["date"])
        lines = [
            "Standing: " + "; ".join(
                f"{routines.LABELS[k]} [{k}] {view['standing'][k]}"
                for k in routines.KINDS),
            _fmt_day(today, view["today"]["routines"]),
            _fmt_day(tomorrow, view["tomorrow"]["routines"]),
        ]
        nxt = view["next"]
        lines.append(
            f"Next: {nxt['label']} [{nxt['kind']}] at {nxt['at']}"
            if nxt else "Next: none in the next 7 days")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def set_routine(kind: str, time: str = "", when: str = "standing") -> str:
    """Change a voice routine reminder time (သတိပေးချိန် ပြင်ရန်).

    Args:
        kind: Which routine: "wake" (မနက်နှိုးချိန်), "breakfast"
            (မနက်စာ), "lunch" (နေ့လယ်စာ), "dinner" (ညစာ), or
            "bedtime" (အိပ်ချိန်).
        time: New time "HH:MM" 24-hour (e.g. "05:00", "18:30"), or
            "skip" to skip that routine on the given day. Required
            unless when is a skip via time="skip".
        when: "standing" for the everyday time (default), "today"
            or "tomorrow" for a one-day override/skip, or an ISO
            date "YYYY-MM-DD" for a specific day.

    Examples: owner says "မနက်ဖြန် ၅ နာရီ နှိုး" ->
    set_routine("wake", "05:00", "tomorrow"). "နှိုးချိန်ကို ၆ ခွဲ
    ပြောင်းလိုက်" -> set_routine("wake", "06:30", "standing").
    "ဒီနေ့ ညစာ သတိမပေးနဲ့" -> set_routine("dinner", "skip",
    "today").
    """
    try:
        kind = (kind or "").strip().lower()
        when = (when or "standing").strip().lower()
        time = (time or "").strip().lower()
        if kind not in routines.KINDS:
            return (f"Error: kind must be one of "
                    f"{', '.join(routines.KINDS)}, got {kind!r}")
        if when == "standing":
            if time == "skip":
                return ("Error: a standing routine cannot be skipped; "
                        "skip a specific day (when=today/tomorrow) or "
                        "set a different standing time")
            routines.set_standing(kind, time)
            return (f"{routines.LABELS[kind]} [{kind}] standing time "
                    f"set to {routines.parse_hhmm(time)} every day.")
        if when == "today":
            day = date.today()
        elif when == "tomorrow":
            day = date.today() + timedelta(days=1)
        else:
            try:
                day = date.fromisoformat(when)
            except ValueError:
                return (f"Error: when must be standing, today, "
                        f"tomorrow, or YYYY-MM-DD, got {when!r}")
            if day < date.today():
                return f"Error: {day.isoformat()} is in the past"
        if time == "skip":
            routines.set_skip(kind, day)
            return (f"{routines.LABELS[kind]} [{kind}] skipped on "
                    f"{day.isoformat()} only.")
        routines.set_override(kind, time, day)
        return (f"{routines.LABELS[kind]} [{kind}] set to "
                f"{routines.parse_hhmm(time)} on {day.isoformat()} "
                f"only (standing time unchanged).")
    except ValueError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def speak(text: str = "", prompt: str = "") -> str:
    """Speak out loud now in ညီ's own voice (အသံနဲ့ ပြောရန်).

    Use whenever the owner asks to hear your voice or to say
    something aloud (e.g. "အသံနဲ့ ပြောကြည့်ပါ", "အသံနဲ့
    စမ်းပြောကြည့်", "ဒါကို အသံထွက် ဖတ်ပြ"). You compose the
    Burmese line yourself — there is no template. Plays on the
    phone speaker; works with the screen on (screen-off speaking
    is the routine alarm's job).

    Args:
        text: Exact words to speak in FULL, however long —
            chunked and spoken sequentially, never trimmed.
            Put the WHOLE topic in ONE call, do not split it
            across calls. Only when the owner dictates verbatim. Leave empty to compose your own line.
        prompt: What to talk about when composing (e.g. "မနက်စာ
            စားဖို့ သတိပေး"). Leave both empty for a natural
            voice-test line.
    """
    try:
        from core import speak as speak_core
        result = speak_core.speak(text=text or "", prompt=prompt or "")
        return (f"Spoke aloud in full: {result.get('chunks_spoken', 1)}"
                f"/{result.get('chunks', 1)} chunks, "
                f"{result.get('chars', len(result['text']))} chars "
                f"({result['elapsed_s']}s): {result['text']}")
    except Exception as e:
        return f"Error: could not speak: {type(e).__name__}: {e}"


ALL_TOOLS = (list_routines, set_routine, speak)
