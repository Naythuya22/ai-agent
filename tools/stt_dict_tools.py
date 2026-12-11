"""STT dictionary tools (R42): owner teaches ညီ his words by chat.

When speech-to-text keeps mishearing a name or shop word, the owner
says so in chat and the model calls stt_dict_add(wrong, right) once;
every later transcript is corrected instantly server-side, before
it fills the composer. No LLM in the correction path.
"""
from __future__ import annotations

from core import stt_dict


def stt_dict_add(wrong: str, right: str) -> str:
    """Add/fix one speech-to-text correction: whenever STT hears
    `wrong`, the transcript will show `right` instead. Use when the
    owner says a word/name is being misheard. Example:
    stt_dict_add("ကိုထတ်", "ကိုထက်")."""
    try:
        pairs = stt_dict.add_pair(wrong, right)
    except ValueError as exc:
        return f"Error: {exc}"
    return (f"မှတ်ထားပြီ: '{wrong.strip()}' ကြားရင် "
            f"'{right.strip()}' လို့ ပြင်ပေးမယ် "
            f"(အဘိဓာန်ထဲ စုစုပေါင်း {len(pairs)} ခု)။")


def stt_dict_list() -> str:
    """List all speech-to-text correction pairs (wrong -> right)."""
    pairs = stt_dict.load_pairs()
    if not pairs:
        return "အဘိဓာန် ဗလာပါ။"
    lines = [f"အသံပြင် အဘိဓာန် ({len(pairs)} ခု):"]
    lines += [f"- {w} -> {r}" for w, r in sorted(pairs.items())]
    return "\n".join(lines)


def stt_dict_remove(wrong: str) -> str:
    """Remove one speech-to-text correction by its `wrong` word.
    Seed pairs cannot be removed this way (edit stt_dict.json)."""
    if stt_dict.remove_pair(wrong):
        return f"ဖျက်ပြီးပြီ: '{wrong.strip()}'"
    return f"Error: '{wrong.strip()}' က အဘိဓာန်ထဲ မရှိဘူး (သို့ seed ဖြစ်နေတယ်)"


ALL_TOOLS = [stt_dict_add, stt_dict_list, stt_dict_remove]
