"""Judgment layer (R46) — machine-enforced decision guardrails.

Audit 2026-12-12 found the decision rules lived in prompts and
docstrings: confirm-before-delete was model-trusted, risk tiers did
not exist (delete/speak/screen could run in a parallel batch), and
write_file + run_python let the model write code and run it with no
owner word. This module is the machine layer:

1. Tool risk tiers — every tool is read / write / danger
   (delete-costly-public). Unknown tools fail closed as danger.
   Parallel batches are read-tier only.
2. Confirm tokens — finance_delete, memory_forget(include_identity)
   and habit_delete require a pending token issued by the confirm
   flow (card shown / first call asks) AND an owner message recorded
   in the harness evidence log AFTER the token was issued containing
   an explicit confirm phrase. The model calling twice in one turn
   cannot satisfy this: the owner's original request predates the
   token. Token is single-use, bound to its arguments, 15-min expiry.
3. Write+run guard — run_python on a file write_file wrote this
   session needs an owner word: either the owner's latest message
   asked to run/test it, or a confirm after the write. Files not
   written this session run as before (least-breaking).

Store: <CONFIG_DIR>/confirm-pending.json (env CONFIRM_PENDING_PATH).
Import/construction touches no filesystem.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

READ = "read"
WRITE = "write"      # reversible mutation
DANGER = "danger"    # delete / costly / public / irreversible

TOOL_TIERS = {
    # read-only
    "list_files": READ, "read_file": READ, "web_search": READ,
    "web_fetch": READ, "smart_search": READ, "memory_read": READ,
    "memory_search": READ, "self_audit": READ, "capability_list": READ,
    "video_status": READ, "list_memory": READ, "list_routines": READ,
    "finance_balance": READ, "finance_month": READ,
    "finance_debts": READ, "finance_goals": READ,
    "finance_recent": READ, "finance_delete_last": READ,
    "stt_dict_list": READ, "habit_list": READ,
    # reversible writes / side effects that must not parallelize
    "write_file": WRITE, "run_command": WRITE, "run_python": WRITE,
    "set_alarm": WRITE, "set_timer": WRITE, "open_url": WRITE,
    "create_calendar_event": WRITE, "memory_write": WRITE,
    "prepare_video": WRITE, "import_video": WRITE,
    "propose_skill": WRITE, "use_skill": WRITE, "skill_outcome": WRITE,
    "propose_memory": WRITE, "delegate_task": WRITE,
    "delegate_tasks": WRITE, "set_routine": WRITE, "speak": WRITE,
    "finance_add": WRITE, "screen_look": WRITE,
    "stt_dict_add": WRITE, "stt_dict_remove": WRITE,
    "proactive_toggle": WRITE, "proactive_feedback": WRITE,
    "habit_observe": WRITE, "habit_confirm": WRITE,
    # delete / costly / public / live-tree mutation
    "memory_forget": DANGER, "delegate_code": DANGER,
    "delegate_apply": DANGER, "delegate_discard": DANGER,
    "finance_delete": DANGER, "habit_delete": DANGER,
}

CONFIRM_REQUIRED = ("finance_delete", "habit_delete")
TOKEN_TTL_SEC = 900

_CONFIRM_PHRASES = ("ဖျက်ပါ", "အတည်ပြု", "ဟုတ်ကဲ့ လုပ်ပါ", "လုပ်ပါ",
                    "confirm", "yes delete", "delete it")
_NEGATIONS = ("မဖျက်", "မလုပ်", "ထားလိုက်", "cancel", "don't", "do not")
_RUN_WORDS = ("run", "စမ်း", "ဖွင့်", "လုပ်ကြည့်", "test")

_lock = threading.RLock()
_written: dict = {}   # resolved path -> (write ts, evidence count)


def tier(name: str) -> str:
    return TOOL_TIERS.get(name, DANGER)


def parallel_safe(names) -> bool:
    names = list(names or [])
    return len(names) > 1 and all(tier(n) == READ for n in names)


def serial_only() -> frozenset:
    return frozenset(n for n, t in TOOL_TIERS.items() if t != READ)


# ── confirm tokens ───────────────────────────────────────────────

def _store_path() -> Path:
    env = os.environ.get("CONFIRM_PENDING_PATH")
    if env:
        return Path(env).expanduser()
    try:
        import config
        base = Path(config.CONFIG_DIR)
    except Exception:
        base = Path(os.environ.get("HOME", str(Path.home()))) / ".ai-agent"
    return base / "confirm-pending.json"


def _load() -> dict:
    try:
        data = json.loads(_store_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save(data: dict) -> None:
    p = _store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _binding_key(action: str, binding: dict) -> str:
    return action + ":" + json.dumps(binding or {}, sort_keys=True,
                                     ensure_ascii=False)


def issue(action: str, binding: dict) -> str:
    """Issue (or keep) a pending confirm token. Re-issuing the same
    action+binding keeps the original issue time, so an owner confirm
    already given is not invalidated by a repeated ask."""
    key = _binding_key(action, binding)
    with _lock:
        data = _load()
        now = time.time()
        data = {k: v for k, v in data.items()
                if isinstance(v, dict)
                and now - float(v.get("issued_at", 0)) < TOKEN_TTL_SEC}
        if key not in data:
            data[key] = {"token": uuid.uuid4().hex[:16],
                         "issued_at": now,
                         "ev_count": len(_owner_evidence())}
        _save(data)
        return data[key]["token"]


def _owner_evidence():
    """(ts, text) owner records from the harness evidence log."""
    try:
        from core import memorygate
        path = Path(memorygate.EVIDENCE_PATH)
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    out = []
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if rec.get("kind") != "owner" or not rec.get("text"):
            continue
        ts = rec.get("ts")
        try:
            from datetime import datetime
            t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            out.append((t.timestamp(), str(rec["text"])))
        except Exception:
            continue
    return out


def _confirmed_after(issued_at: float, ev_count=None) -> bool:
    # Position-based, not clock-based: evidence ts has second
    # resolution, and the owner's original request (same second,
    # before the token) must never count as the confirm.
    records = _owner_evidence()
    if ev_count is not None:
        records = records[int(ev_count):]
    for ts, text in records:
        if ev_count is None and ts <= issued_at:
            continue
        low = text.lower()
        if any(n in low for n in _NEGATIONS):
            continue
        if any(p in low for p in _CONFIRM_PHRASES):
            return True
    return False


def verify(action: str, binding: dict, *, consume: bool = True) -> bool:
    """True only with a live pending token for this exact binding AND
    an owner confirm recorded after it was issued."""
    key = _binding_key(action, binding)
    with _lock:
        data = _load()
        rec = data.get(key)
        if not isinstance(rec, dict):
            return False
        issued = float(rec.get("issued_at", 0))
        if time.time() - issued >= TOKEN_TTL_SEC:
            return False
        if not _confirmed_after(issued, rec.get("ev_count")):
            return False
        if consume:
            data.pop(key, None)
            _save(data)
        return True


def request_or_verify(action: str, binding: dict, question: str):
    """None = proceed (owner confirmed). Otherwise issue the pending
    token and return the ask-owner refusal text."""
    if verify(action, binding, consume=True):
        return None
    issue(action, binding)
    return (f"အတည်ပြုချက် လိုတယ် အကို — {question} "
            "အကို 'အတည်ပြုတယ်' လို့ ပြန်ပြောမှ လုပ်မယ်။ "
            "(confirm token issued; owner confirm required)")


def check_tool(name: str, args: dict):
    """_execute_tool gate: refusal text or None. Peeks (does not
    consume) — the tool itself consumes on execution."""
    args = args or {}
    if name == "finance_delete":
        binding = {"tx_id": args.get("tx_id"), "amount": args.get("amount")}
        if not verify(name, binding, consume=False):
            return ("Error: finance_delete needs owner confirmation — "
                    "call finance_delete_last, show the card, and wait "
                    "for the owner to tap ဖျက်မည် / confirm.")
    elif name == "habit_delete":
        if not verify(name, {"match": args.get("match", "")},
                      consume=False):
            issue(name, {"match": args.get("match", "")})
            return ("Error: habit_delete needs owner confirmation — "
                    "ask the owner to confirm, then call again.")
    elif name == "memory_forget" and args.get("include_identity"):
        binding = {"match": args.get("match", "")}
        if not verify("memory_forget_identity", binding, consume=False):
            issue("memory_forget_identity", binding)
            return ("Error: forgetting identity needs owner confirmation "
                    "— ask the owner to confirm, then call again.")
    return None


# ── write+run guard ──────────────────────────────────────────────

def record_written(path) -> None:
    try:
        _written[str(Path(path).expanduser().resolve())] = (
            time.time(), len(_owner_evidence()))
    except Exception:
        pass


def run_guard(path):
    """Refusal text if run_python targets a file written this session
    without an owner word; else None."""
    try:
        key = str(Path(path).expanduser().resolve())
    except Exception:
        return None
    rec = _written.get(key)
    if rec is None:
        return None
    written_at, ev_count = rec
    evidence = _owner_evidence()
    # Owner asked to run/test it (latest owner message, any time
    # before or after the write) or confirmed after the write.
    if evidence:
        _ts, latest = evidence[-1]
        if any(w in latest.lower() for w in _RUN_WORDS):
            return None
    if _confirmed_after(written_at, ev_count):
        return None
    return ("Error: ဒီဖိုင်ကို ဒီ session မှာ ရေးထားတာမို့ owner "
            "အတည်ပြုချက် မပါဘဲ run မရပါ — အကို့ကို မေးပြီး "
            "'အတည်ပြုတယ်' ရမှ run ပါ။ (write+run guard)")
