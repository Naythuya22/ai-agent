"""Habit learning owner controls (R45).

Chat tools: ညီ records a pattern observation himself when he
notices repetition (habit_observe — self-directed, not a named
task), and KoHtet can list / confirm / delete habits. A habit
needs 3 observations on distinct days, then sits in memory-gate
quarantine 14 days before promotion (or owner confirmation).
"""
from __future__ import annotations


def habit_observe(pattern: str, contradicts: bool = False) -> str:
    """Record one observation of a repeated KoHtet pattern.

    Use when YOU notice repetition across days — his times,
    routines, preferences, repeated requests, finance patterns —
    e.g. pattern="မနက် ၆ နာရီခွဲမှာ ဈေးဝယ်စာရင်း မေးတတ်တယ်".
    One observation per day counts; at 3 distinct days it becomes
    a quarantined habit candidate. Set contradicts=True when the
    pattern clearly did NOT hold today. Never record health,
    family, politics or religion patterns.
    """
    from core import habits
    try:
        h = habits.observe(pattern, contradicts=bool(contradicts))
    except habits.HabitError as e:
        return f"Error: {e}"
    n = len(h.get("observations") or [])
    if contradicts:
        return (f"မှတ်ထားပြီ အကို — '{h['text']}' မကိုက်တာ "
                f"{h.get('contradictions', 0)} ကြိမ်။")
    state = {"candidate": f"သတိထားကြည့်နေတယ် ({n}/3 ကြိမ်)",
             "quarantine": "အလေ့အထ ဖြစ်နိုင်တယ် — စမ်းသပ်ကာလ ၁၄ ရက်",
             "active": "အလေ့အထ အဖြစ် မှတ်ထားပြီးသား",
             "decayed": "ဟောင်းသွားလို့ ရပ်ထားတယ်"}.get(
                 h.get("status"), h.get("status"))
    return f"မှတ်ထားပြီ အကို — '{h['text']}': {state}။"


def habit_list() -> str:
    """List KoHtet's learned habits and watched patterns.

    Use when he asks "ငါ့အလေ့အထတွေ ဘာမှတ်ထားလဲ" / "habit
    စာရင်းပြ". Shows status and observation count/dates.
    """
    from core import habits
    items = habits.list_habits()
    if not items:
        return "အလေ့အထ မှတ်ထားတာ မရှိသေးဘူး အကို — သတိထားကြည့်နေတုန်းပဲ။"
    label = {"active": "အတည်ပြု", "quarantine": "စမ်းသပ်ကာလ",
             "candidate": "ကြည့်နေဆဲ", "decayed": "ရပ်ထား"}
    lines = ["မှတ်ထားတဲ့ အလေ့အထတွေ အကို:"]
    for h in items:
        obs = h.get("observations") or []
        lines.append(
            f"- [{label.get(h.get('status'), h.get('status'))}] "
            f"{h.get('text')} ({len(obs)} ကြိမ်"
            + (f": {', '.join(obs)}" if obs else "") + ")")
    return "\n".join(lines)


def habit_confirm(match: str) -> str:
    """Owner confirms a habit now, skipping quarantine.

    Use when KoHtet says a watched pattern is right, e.g.
    "အဲဒါ မှန်တယ် အလေ့အထ မှတ်ထား". match = part of its text.
    """
    from core import habits
    try:
        h = habits.confirm(match)
    except habits.HabitError as e:
        return f"Error: {e}"
    return f"အတည်ပြုပြီ အကို — '{h['text']}' ကို အလေ့အထ အဖြစ် မှတ်ထားမယ်။"


def habit_delete(match: str) -> str:
    """Delete a learned habit / watched pattern.

    Use when KoHtet says "အဲဒီ အလေ့အထ ဖျက်" / it is wrong and
    should be forgotten. match = part of its text.
    """
    from core import habits, judgment
    refusal = judgment.request_or_verify(
        "habit_delete", {"match": match},
        f"'{match}' အလေ့အထကို ဖျက်မလား?")
    if refusal:
        return refusal
    removed = habits.delete(match)
    if not removed:
        return "အဲဒီ အလေ့အထ မတွေ့ဘူး အကို။"
    return "ဖျက်ပြီ အကို — " + "; ".join(removed)


ALL_TOOLS = (habit_observe, habit_list, habit_confirm, habit_delete)
