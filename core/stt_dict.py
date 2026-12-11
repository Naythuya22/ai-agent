"""STT correction dictionary (R42) — instant, no LLM, zero latency.

freococo mishears names and shop words the same way every time.
This module keeps a user-editable wrong->right map in
``<CONFIG_DIR>/stt_dict.json`` (i.e. ~/.ai-agent/stt_dict.json) and
applies it to every transcript in core.stt.transcribe_wav, before
the text reaches the composer. Pure string work: longest key wins
at each position, replacements are never rescanned (no loops), so
correction costs microseconds and cannot slow a conversation.

The file is plain JSON the owner can edit by hand, or via the
stt_dict_add / stt_dict_list / stt_dict_remove chat tools.
STT_DICT_PATH env var overrides the location (tests).
A corrupt file never breaks STT: it is ignored (seed used) and
left untouched for the owner to fix.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from core.log import get_logger

log = get_logger("stt_dict")

MAX_PAIRS = 500
MAX_LEN = 100

# Conservative seed: known name spellings + shop words. Only pairs
# whose "wrong" form is not a real word with another meaning.
SEED = {
    "အင်ယ်မ": "အငယ်မ",
    "ကိုထတ်": "ကိုထက်",
    "ကိုခန်": "ကိုခန့်",
    "ကေပေး": "KPay",
    "ကေပေးး": "KPay",
    "ဝေ့ဖ်": "Wave",
    "လက်ငွေး": "လက်ငွေ",
}

_lock = threading.Lock()
_cache: dict | None = None
_cache_sig: tuple | None = None


def dict_path() -> Path:
    override = os.environ.get("STT_DICT_PATH")
    if override:
        return Path(override)
    try:
        import config
        return Path(config.CONFIG_DIR) / "stt_dict.json"
    except Exception:
        return Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent" / "stt_dict.json"


def _clean(pairs) -> dict:
    out = {}
    if isinstance(pairs, dict):
        for wrong, right in pairs.items():
            if (isinstance(wrong, str) and isinstance(right, str)
                    and wrong.strip() and right.strip()
                    and len(wrong) <= MAX_LEN and len(right) <= MAX_LEN
                    and wrong != right):
                out[wrong] = right
            if len(out) >= MAX_PAIRS:
                break
    return out


def load_pairs() -> dict:
    """Seed merged under the owner's file (owner wins). Cached by
    (path, mtime, size) so hand edits apply without a restart."""
    global _cache, _cache_sig
    p = dict_path()
    try:
        st = p.stat()
        sig = (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        sig = (str(p), None, None)
    with _lock:
        if _cache is not None and _cache_sig == sig:
            return dict(_cache)
        pairs = dict(SEED)
        if sig[1] is not None:
            try:
                pairs.update(_clean(json.loads(p.read_text(encoding="utf-8"))))
            except Exception as exc:
                log.warning("stt_dict.json unreadable, seed only: %s", exc)
        _cache, _cache_sig = pairs, sig
        return dict(pairs)


def _save_owner(pairs: dict) -> None:
    p = dict_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(p)
    global _cache, _cache_sig
    _cache, _cache_sig = None, None


def _owner_pairs() -> dict:
    p = dict_path()
    if not p.is_file():
        return {}
    try:
        return _clean(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return {}


def add_pair(wrong: str, right: str) -> dict:
    wrong, right = (wrong or "").strip(), (right or "").strip()
    if not wrong or not right:
        raise ValueError("wrong and right must both be non-empty")
    if len(wrong) > MAX_LEN or len(right) > MAX_LEN:
        raise ValueError(f"each side max {MAX_LEN} chars")
    if wrong == right:
        raise ValueError("wrong and right are the same")
    with _lock:
        owner = _owner_pairs()
        if wrong not in owner and len(owner) >= MAX_PAIRS:
            raise ValueError(f"dictionary full ({MAX_PAIRS} pairs)")
        owner[wrong] = right
        _save_owner(owner)
    return load_pairs()


def remove_pair(wrong: str) -> bool:
    wrong = (wrong or "").strip()
    with _lock:
        owner = _owner_pairs()
        if wrong not in owner:
            return False
        del owner[wrong]
        _save_owner(owner)
    return True


def correct_text(text: str, pairs: dict | None = None) -> str:
    """Longest-match-first, single pass, replacements not rescanned."""
    if not text:
        return text
    if pairs is None:
        pairs = load_pairs()
    if not pairs:
        return text
    keys = sorted(pairs, key=len, reverse=True)
    out, i, n = [], 0, len(text)
    while i < n:
        for k in keys:
            if text.startswith(k, i):
                out.append(pairs[k])
                i += len(k)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)
