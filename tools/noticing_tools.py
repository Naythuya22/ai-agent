"""Proactive noticing owner controls (R43).

Chat tools so KoHtet can switch the daily noticing off/on and mark
the last one wrong/useful — the feedback is fed back into the next
wake compose so ညီ learns.
"""
from __future__ import annotations


def proactive_toggle(on: bool) -> str:
    """Turn ညီ's daily proactive noticing on or off.

    Use when the owner says "proactive ပိတ်" / "သတိပေးတာ ရပ်"
    (on=False) or "proactive ဖွင့်" / "ပြန်ဖွင့်" (on=True). When off,
    the wake line carries no noticing paragraph at all.
    """
    from core import noticing
    state = noticing.set_enabled(bool(on))
    if state:
        return "Proactive noticing ဖွင့်ထားပြီ အကို — မနက်နှိုးချိန်မှာ သိသင့်တာ ရှိရင် တစ်ခု ပြောမယ်။"
    return "Proactive noticing ပိတ်ထားပြီ အကို — မနက်နှိုးစာပဲ ပြောမယ်, အပို မပြောဘူး။"


def proactive_feedback(mark: str) -> str:
    """Mark ညီ's last proactive noticing as 'wrong' or 'useful'.

    Use when the owner reacts to a morning noticing: "အဲဒါ မှားတယ်"
    -> mark='wrong'; "အကျိုးရှိတယ်" / "ကောင်းတယ်" about the
    noticing -> mark='useful'. The mark is remembered and shown to
    ညီ at the next wake compose so he does not repeat mistakes.
    """
    from core import noticing
    if mark not in ("wrong", "useful"):
        return "Error: mark က 'wrong' ဒါမှမဟုတ် 'useful' ပဲ ရမယ်။"
    entry = noticing.set_feedback(mark)
    if entry is None:
        return "မှတ်ထားတဲ့ noticing မရှိသေးဘူး အကို။"
    label = "မှားတယ်" if mark == "wrong" else "အကျိုးရှိတယ်"
    return (f"မှတ်ထားပြီ အကို — {entry.get('date')} က noticing ကို "
            f"'{label}' လို့ မှတ်ပြီး နောက်ခါ သတိထားမယ်။")


ALL_TOOLS = (proactive_toggle, proactive_feedback)
