"""A2UI-lite: tool-built cards for the web UI (catalog v2, Stage 2).

Design rules (owner-approved 2026-12-11, unchanged from Stage 1):
- The TOOL builds the card JSON from real numbers. The model never
  writes card JSON, and card data is never sent back to the model:
  cards travel a side channel (this queue -> SSE -> renderer) and are
  stored in the transcript as {"role": "card"}, a role every context
  builder skips.
- The renderer draws card text with textContent only (no innerHTML).
- Buttons carry an action id from ACTIONS below — nothing else. The
  renderer maps the id to a fixed prompt; a card cannot invent a
  command. Confirm-card buttons likewise send fixed prompts; the tap
  itself is the owner's consent, in conversation context.
- Text stays the fallback: every card accompanies the tool's normal
  text result. When a card was emitted the tool appends SHORT_NOTE so
  the model answers in one line instead of repeating the numbers.

Catalog v2 card types: finance_balance (v1, still accepted so old
chat replay keeps working), finance_month, finance_debts,
finance_goals, finance_recent, confirm.
"""
from __future__ import annotations

import threading

CATALOG_VERSION = 2

# action id -> fixed label + fixed prompt the UI sends as a user turn.
ACTIONS = {
    "finance_detail": {
        "label": "အသေးစိတ်",
        "prompt": "အကြွေးနဲ့ စုငွေ ပန်းတိုင် အသေးစိတ် ပြပါ",
    },
    "finance_month": {
        "label": "ဒီလ",
        "prompt": "ဒီလ ဝင်ငွေ ထွက်ငွေ ပြပါ",
    },
    "finance_balance": {
        "label": "လက်ကျန်",
        "prompt": "ငွေ ဘယ်လောက် ရှိလဲ",
    },
    "finance_debts": {
        "label": "အကြွေး",
        "prompt": "အကြွေး အသေးစိတ် ပြပါ",
    },
    "finance_goals": {
        "label": "ပန်းတိုင်",
        "prompt": "စုငွေ ပန်းတိုင် ပြပါ",
    },
    "finance_recent": {
        "label": "နောက်ဆုံး စာရင်း",
        "prompt": "နောက်ဆုံး စာရင်းတွေ ပြပါ",
    },
    "confirm_delete": {
        "label": "ဖျက်မည်",
        "prompt": "ဟုတ်ကဲ့ ဖျက်ပါ",
    },
    "confirm_keep": {
        "label": "မဖျက်ဘူး",
        "prompt": "မဖျက်ဘူး ထားလိုက်ပါ",
    },
}

CARD_TYPES = {"finance_balance", "finance_month", "finance_debts",
              "finance_goals", "finance_recent", "confirm"}

# Appended to the tool text when a card was emitted, so the model
# does not repeat every number the card already shows.
SHORT_NOTE = ("[SYSTEM: ကတ် ပြထားပြီးပြီ။ အဖြေစာကို တစ်ကြောင်းတည်းပဲ "
              "ရေးရမယ် — ကိန်း၊ စာရင်း၊ အမျိုးအစား တစ်ခုမှ ထပ်မရေးရ။ "
              "ဥပမာ: 'ဒီလ အကျဉ်းချုပ် ကတ်ထဲမှာ ပြထားတယ် ကိုကြီး။' "
              "ရှည်ရှည် ရေးရင် စည်း ချိုးတာပဲ။]")

_MAX_ROWS = 12
_MAX_BUTTONS = 3
_MAX_AMOUNT = 10 ** 13

_lock = threading.Lock()
_queue: list[dict] = []


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) \
        and abs(v) <= _MAX_AMOUNT


def _is_pct(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100


def _is_text(v, limit: int) -> bool:
    return isinstance(v, str) and 0 < len(v) <= limit


def _buttons_ok(card) -> bool:
    buttons = card.get("buttons", [])
    if not isinstance(buttons, list) or len(buttons) > _MAX_BUTTONS:
        return False
    for b in buttons:
        if not isinstance(b, dict) or b.get("action") not in ACTIONS:
            return False
        # Label is fixed by the catalog, never by the card.
        if b.get("label") != ACTIONS[b["action"]]["label"]:
            return False
    return True


def _rows_ok(rows, check) -> bool:
    return isinstance(rows, list) and len(rows) <= _MAX_ROWS \
        and all(isinstance(r, dict) and check(r) for r in rows)


def validate_card(card) -> tuple[bool, str]:
    """(ok, error). Anything outside the catalog is refused.
    v1 finance_balance cards stay valid for old-chat replay."""
    if not isinstance(card, dict):
        return False, "card is not an object"
    if card.get("v") not in (1, CATALOG_VERSION):
        return False, "unsupported catalog version"
    ctype = card.get("type")
    if ctype not in CARD_TYPES:
        return False, "unknown card type"
    if card.get("v") == 1 and ctype != "finance_balance":
        return False, "v1 only had finance_balance"
    if not _is_text(card.get("title"), 80):
        return False, "bad title"
    age = card.get("age_note", "")
    if not isinstance(age, str) or len(age) > 200:
        return False, "bad age_note"
    if not _buttons_ok(card):
        return False, "bad buttons"

    if ctype == "finance_balance":
        if not _is_int(card.get("total")):
            return False, "bad total"
        if not _rows_ok(card.get("wallets"), lambda w:
                        _is_text(w.get("name"), 40)
                        and _is_int(w.get("balance"))):
            return False, "bad wallets"
        for key in ("receivable", "payable", "net_worth"):
            if not _is_int(card.get(key)):
                return False, f"bad {key}"
    elif ctype == "finance_month":
        for key in ("income", "expense", "net"):
            if not _is_int(card.get(key)):
                return False, f"bad {key}"
        if not _rows_ok(card.get("categories"), lambda c:
                        _is_text(c.get("name"), 40)
                        and c.get("kind") in ("income", "expense")
                        and _is_int(c.get("total"))
                        and _is_pct(c.get("pct"))):
            return False, "bad categories"
    elif ctype == "finance_debts":
        for key in ("receivable", "payable"):
            if not _is_int(card.get(key)):
                return False, f"bad {key}"
        if not _rows_ok(card.get("rows"), lambda r:
                        _is_text(r.get("person"), 60)
                        and r.get("direction") in ("owe_me", "i_owe")
                        and _is_int(r.get("remaining"))
                        and isinstance(r.get("due", ""), str)
                        and len(r.get("due", "")) <= 20):
            return False, "bad debt rows"
    elif ctype == "finance_goals":
        if not _rows_ok(card.get("rows"), lambda r:
                        _is_text(r.get("name"), 60)
                        and _is_int(r.get("saved"))
                        and _is_int(r.get("target"))
                        and _is_int(r.get("remaining"))
                        and _is_pct(r.get("pct"))):
            return False, "bad goal rows"
    elif ctype == "finance_recent":
        if not _rows_ok(card.get("rows"), lambda r:
                        _is_text(r.get("date"), 20)
                        and isinstance(r.get("time", ""), str)
                        and len(r.get("time", "")) <= 8
                        and _is_text(r.get("label"), 60)
                        and r.get("type") in ("income", "expense", "transfer")
                        and _is_int(r.get("amount"))
                        and isinstance(r.get("source", ""), str)
                        and len(r.get("source", "")) <= 20):
            return False, "bad recent rows"
    elif ctype == "confirm":
        if not _is_text(card.get("question"), 300):
            return False, "bad question"
        actions = [b["action"] for b in card.get("buttons", [])]
        if actions != ["confirm_keep", "confirm_delete"]:
            return False, "confirm card needs keep+delete buttons"
    return True, ""


def emit_card(card) -> bool:
    """Queue a card for the UI. Invalid cards are dropped silently —
    the tool's text result is the fallback and must never break."""
    ok, _err = validate_card(card)
    if not ok:
        return False
    with _lock:
        _queue.append(card)
    return True


def drain_cards() -> list[dict]:
    """Take all queued cards (called by the chat route per turn)."""
    with _lock:
        cards = list(_queue)
        _queue.clear()
    return cards


def _btn(action: str) -> dict:
    return {"action": action, "label": ACTIONS[action]["label"]}


def _int(v) -> int:
    try:
        return int(v or 0)
    except Exception:
        return 0


def build_finance_balance_card(data: dict, age_note: str) -> dict:
    """finance_balance card from the Finance snapshot dict — same
    values the text result prints, so card and text cannot disagree."""
    t = data.get("totals") or {}
    wallets = []
    for w in (data.get("wallets") or [])[:_MAX_ROWS]:
        if str(w.get("name") or ""):
            wallets.append({"name": str(w.get("name"))[:40],
                            "balance": _int(w.get("balance"))})
    return {
        "v": CATALOG_VERSION, "type": "finance_balance",
        "title": "လက်ကျန် ငွေ",
        "total": _int(t.get("walletsTotal")),
        "wallets": wallets,
        "receivable": _int(t.get("receivable")),
        "payable": _int(t.get("payable")),
        "net_worth": _int(t.get("netWorth")),
        "age_note": str(age_note or "")[:200],
        "buttons": [_btn("finance_month"), _btn("finance_debts"),
                    _btn("finance_goals")],
    }


def build_finance_month_card(row: dict, age_note: str) -> dict:
    """finance_month card from one snapshot months[] row. Category
    bar pct is relative to the largest category total."""
    cats = sorted(row.get("byCategory") or [],
                  key=lambda c: -_int(c.get("total")))[:5]
    top = max((_int(c.get("total")) for c in cats), default=0)
    categories = [{
        "name": str(c.get("category") or "အခြား")[:40],
        "kind": "income" if c.get("kind") == "income" else "expense",
        "total": _int(c.get("total")),
        "pct": round(100 * _int(c.get("total")) / top) if top > 0 else 0,
    } for c in cats]
    return {
        "v": CATALOG_VERSION, "type": "finance_month",
        "title": f"{row.get('month', '')} အကျဉ်းချုပ်"[:80],
        "income": _int(row.get("income")),
        "expense": _int(row.get("expense")),
        "net": _int(row.get("net")),
        "categories": categories,
        "age_note": str(age_note or "")[:200],
        "buttons": [_btn("finance_balance"), _btn("finance_recent")],
    }


def build_finance_debts_card(data: dict, age_note: str) -> dict:
    rows = []
    for d in (data.get("debts") or [])[:10]:
        if d.get("direction") not in ("owe_me", "i_owe"):
            continue
        rows.append({
            "person": str(d.get("person") or "?")[:60],
            "direction": d["direction"],
            "remaining": _int(d.get("remaining")),
            "due": str(d.get("dueDate") or "")[:20],
        })
    t = data.get("totals") or {}
    return {
        "v": CATALOG_VERSION, "type": "finance_debts",
        "title": "အကြွေး",
        "receivable": _int(t.get("receivable")),
        "payable": _int(t.get("payable")),
        "rows": rows,
        "age_note": str(age_note or "")[:200],
        "buttons": [_btn("finance_balance"), _btn("finance_month")],
    }


def build_finance_goals_card(data: dict, age_note: str) -> dict:
    rows = []
    for g in (data.get("goals") or [])[:6]:
        pct = _int(g.get("pct"))
        rows.append({
            "name": str(g.get("name") or "?")[:60],
            "saved": _int(g.get("saved")),
            "target": _int(g.get("target")),
            "remaining": _int(g.get("remaining")),
            "pct": max(0, min(100, pct)),
        })
    return {
        "v": CATALOG_VERSION, "type": "finance_goals",
        "title": "စုငွေ ပန်းတိုင်",
        "rows": rows,
        "age_note": str(age_note or "")[:200],
        "buttons": [_btn("finance_balance"), _btn("finance_month")],
    }


def build_finance_recent_card(data: dict, age_note: str) -> dict:
    """Top 5 recent transactions. Time shows only when the snapshot
    carries it (createdAt/time) — current snapshots have date only.
    source='nyi' rows get the ညီ ထည့်တာ signature in the renderer."""
    rows = []
    for t in (data.get("recentTransactions") or [])[:5]:
        raw_time = str(t.get("time") or t.get("createdAt") or "")
        time = raw_time[11:16] if len(raw_time) >= 16 and raw_time[10] in "T " \
            else (raw_time[:5] if len(raw_time) == 5 else "")
        label = str(t.get("category") or t.get("note")
                    or t.get("type") or "?")[:60]
        rows.append({
            "date": str(t.get("date") or "?")[:20],
            "time": time,
            "label": label,
            "type": t.get("type") if t.get("type") in
                    ("income", "expense", "transfer") else "expense",
            "amount": _int(t.get("amount")),
            "source": str(t.get("source") or "")[:20],
        })
    return {
        "v": CATALOG_VERSION, "type": "finance_recent",
        "title": "နောက်ဆုံး စာရင်း",
        "rows": rows,
        "age_note": str(age_note or "")[:200],
        "buttons": [_btn("finance_month"), _btn("finance_balance")],
    }


def build_confirm_card(question: str) -> dict:
    """Confirm card (E). The question is tool-built text; buttons send
    the fixed confirm_keep / confirm_delete prompts only."""
    return {
        "v": CATALOG_VERSION, "type": "confirm",
        "title": "အတည်ပြုပါ",
        "question": str(question or "")[:300],
        "age_note": "",
        "buttons": [_btn("confirm_keep"), _btn("confirm_delete")],
    }
