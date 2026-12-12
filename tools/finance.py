"""Finance tools for agent mode (Stage 4.2 queries + delete-last).

Reads the snapshot exported by the Finance app bridge (Stage 4.1):
  /storage/emulated/0/Download/FinanceBridge/finance-snapshot.json
  ~/storage/downloads/FinanceBridge/finance-snapshot.json  (Termux symlink)
Override with FINANCE_SNAPSHOT_PATH env var (used by tests).

Queries never write. Delete writes only a delete-request JSON into
the bridge inbox; Finance app processes it on unlock and only for
ညီ's own entries. Every answer carries the snapshot age, and a
staleness warning when exportedAt is older than STALE_AFTER_HOURS.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

STALE_AFTER_HOURS = 24

_CANDIDATES = (
    "/storage/emulated/0/Download/FinanceBridge/finance-snapshot.json",
    "~/storage/downloads/FinanceBridge/finance-snapshot.json",
    "/sdcard/Download/FinanceBridge/finance-snapshot.json",
)


def _snapshot_path() -> Path | None:
    env = os.environ.get("FINANCE_SNAPSHOT_PATH")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    for cand in _CANDIDATES:
        p = Path(cand).expanduser()
        if p.is_file():
            return p
    return None


def _load() -> dict | str:
    p = _snapshot_path()
    if p is None:
        return ("Error: finance-snapshot.json မတွေ့ပါ။ Finance app → ဆက်တင် → "
                "ညီ တံတား မှာ Folder ရွေးပြီး အလိုလို ထုတ် ဖွင့်ထားလား စစ်ပါ။")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return f"Error: snapshot ဖတ်မရပါ ({type(e).__name__}: {e})"
    if not isinstance(data, dict) or data.get("kind") != "nyi-bridge-snapshot":
        return "Error: ဒီဖိုင်က Finance snapshot မဟုတ်ပါ။"
    return data


def _age_note(data: dict) -> str:
    raw = data.get("exportedAt") or ""
    try:
        ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
    except Exception:
        return f"(snapshot အချိန် မသိပါ: {raw})"
    if age_h < 1:
        return "(snapshot: လတ်တလော)"
    if age_h <= STALE_AFTER_HOURS:
        return f"(snapshot: {age_h:.0f} နာရီ အရင်က)"
    return (f"⚠ snapshot က {age_h / 24:.1f} ရက် အရင်ကပါ — "
            "Finance app ဖွင့်ပြီး အသစ် ထုတ်ဖို့ လိုနိုင်တယ်။")


def _emit(builder, *args) -> str:
    """Emit an A2UI-lite card; return SHORT_NOTE when it queued so the
    model answers in one line. Any failure leaves text untouched."""
    try:
        from tools import a2ui
        if a2ui.emit_card(builder(a2ui, *args)):
            return a2ui.SHORT_NOTE
    except Exception:
        pass
    return ""


def _kyat(n) -> str:
    try:
        return f"{int(n):,} ကျပ်"
    except Exception:
        return f"{n} ကျပ်"


def finance_balance() -> str:
    """Owner's money right now: total across wallets, each wallet balance,
    receivable (ရစရာ), payable (ပေးစရာ) and net worth (အသားတင် ပိုင်ဆိုင်မှု).

    Use for "ငွေ ဘယ်လောက် ရှိလဲ", "လက်ကျန်", "KPay မှာ ဘယ်လောက်လဲ".
    Read-only, from the Finance app snapshot.
    """
    data = _load()
    if isinstance(data, str):
        return data
    t = data.get("totals") or {}
    lines = [f"စုစုပေါင်း လက်ကျန်: {_kyat(t.get('walletsTotal', 0))}"]
    for w in data.get("wallets") or []:
        lines.append(f"- {w.get('name')}: {_kyat(w.get('balance', 0))}")
    lines.append(f"ရစရာ: {_kyat(t.get('receivable', 0))} · "
                 f"ပေးစရာ: {_kyat(t.get('payable', 0))}")
    lines.append(f"အသားတင် ပိုင်ဆိုင်မှု: {_kyat(t.get('netWorth', 0))}")
    lines.append(_age_note(data))
    note = _emit(lambda a: a.build_finance_balance_card(data, _age_note(data)))
    if note:
        lines.append(note)
    return "\n".join(lines)


def finance_month(month: str = "") -> str:
    """Income / expense / net for one month, with per-unit (ဆိုင်/ကား/ကိုယ်ပိုင်)
    and top category breakdown. month = "YYYY-MM"; empty = current month
    in the snapshot. Snapshot holds the last 3 months only.

    Use for "ဒီလ ဘယ်လောက် သုံးထားလဲ", "ဆိုင် အမြတ် ဘယ်လောက်လဲ".
    """
    data = _load()
    if isinstance(data, str):
        return data
    months = data.get("months") or []
    if not months:
        return "Error: snapshot မှာ လ အချက်အလက် မပါပါ။"
    row = None
    if month:
        row = next((m for m in months if m.get("month") == month), None)
        if row is None:
            have = ", ".join(str(m.get("month")) for m in months)
            return f"Error: {month} မပါပါ။ snapshot မှာ ရှိတာ: {have}"
    else:
        row = months[0]
    lines = [f"{row.get('month')} — ဝင်ငွေ {_kyat(row.get('income', 0))} · "
             f"ထွက်ငွေ {_kyat(row.get('expense', 0))} · "
             f"ကျန် {_kyat(row.get('net', 0))}"]
    unit_names = {"shop": "ဆိုင်", "car": "ကား", "personal": "ကိုယ်ပိုင်"}
    for u in row.get("byUnit") or []:
        name = unit_names.get(u.get("unit"), u.get("unit"))
        lines.append(f"- {name}: ဝင် {_kyat(u.get('income', 0))} · "
                     f"ထွက် {_kyat(u.get('expense', 0))} · "
                     f"ကျန် {_kyat(u.get('net', 0))}")
    cats = sorted(row.get("byCategory") or [],
                  key=lambda c: -(c.get("total") or 0))[:5]
    if cats:
        lines.append("အများဆုံး အမျိုးအစားများ:")
        for c in cats:
            kind = "ဝင်" if c.get("kind") == "income" else "ထွက်"
            lines.append(f"- {c.get('category')} ({kind}): {_kyat(c.get('total', 0))}")
    lines.append(_age_note(data))
    note = _emit(lambda a: a.build_finance_month_card(row, _age_note(data)))
    if note:
        lines.append(note)
    return "\n".join(lines)


def finance_debts() -> str:
    """Open debts: who owes the owner (ရစရာ) and who the owner owes
    (ပေးစရာ), remaining amount and due date each.

    Use for "အကြွေး ဘယ်လောက် ကျန်လဲ", "ဘယ်သူ့ကို ပေးစရာ ရှိလဲ".
    """
    data = _load()
    if isinstance(data, str):
        return data
    debts = data.get("debts") or []
    if not debts:
        return "အကြွေး ကျန်တာ မရှိပါ။\n" + _age_note(data)
    lines = []
    for direction, title in (("owe_me", "ရစရာ"), ("i_owe", "ပေးစရာ")):
        rows = [d for d in debts if d.get("direction") == direction]
        if not rows:
            continue
        total = sum(d.get("remaining") or 0 for d in rows)
        lines.append(f"{title} စုစုပေါင်း {_kyat(total)}:")
        for d in rows:
            due = f" · ပေးရမည့်ရက် {d['dueDate']}" if d.get("dueDate") else ""
            lines.append(f"- {d.get('person')}: ကျန် {_kyat(d.get('remaining', 0))}"
                         f" (မူလ {_kyat(d.get('principal', 0))}){due}")
    lines.append(_age_note(data))
    note = _emit(lambda a: a.build_finance_debts_card(data, _age_note(data)))
    if note:
        lines.append(note)
    return "\n".join(lines)


def finance_goals() -> str:
    """Savings goals (စုငွေ ပန်းတိုင်): target, saved, remaining, percent.

    Use for "ပန်းတိုင် ဘယ်လောက် ရောက်ပြီလဲ".
    """
    data = _load()
    if isinstance(data, str):
        return data
    goals = data.get("goals") or []
    if not goals:
        return "စုငွေ ပန်းတိုင် မရှိသေးပါ။\n" + _age_note(data)
    lines = []
    for g in goals:
        done = " ✓ ပြည့်ပြီ" if g.get("done") else ""
        lines.append(f"- {g.get('name')}: {_kyat(g.get('saved', 0))} / "
                     f"{_kyat(g.get('target', 0))} ({g.get('pct', 0)}%) · "
                     f"ကျန် {_kyat(g.get('remaining', 0))}{done}")
    lines.append(_age_note(data))
    note = _emit(lambda a: a.build_finance_goals_card(data, _age_note(data)))
    if note:
        lines.append(note)
    return "\n".join(lines)


def finance_recent(limit: int = 10) -> str:
    """Most recent transactions (newest first) from the snapshot.
    limit is clamped to 1..50.

    Use for "နောက်ဆုံး စာရင်းတွေ ပြပါ", "မနေ့က ဘာသုံးထားလဲ".
    """
    data = _load()
    if isinstance(data, str):
        return data
    try:
        limit = max(1, min(50, int(limit)))
    except Exception:
        limit = 10
    txs = (data.get("recentTransactions") or [])[:limit]
    if not txs:
        return "စာရင်း မရှိသေးပါ။\n" + _age_note(data)
    signs = {"income": "+", "expense": "-", "transfer": "⇄"}
    lines = []
    for t in txs:
        sign = signs.get(t.get("type"), "?")
        label = t.get("category") or t.get("type")
        wallet = t.get("wallet") or ""
        if t.get("type") == "transfer" and t.get("toWallet"):
            wallet = f"{wallet}→{t['toWallet']}"
        note = f" · {t['note']}" if t.get("note") else ""
        lines.append(f"{t.get('date')} {sign}{_kyat(t.get('amount', 0))} "
                     f"{label} ({wallet}){note}")
    lines.append(_age_note(data))
    note = _emit(lambda a: a.build_finance_recent_card(data, _age_note(data)))
    if note:
        lines.append(note)
    return "\n".join(lines)


def _inbox_dir() -> Path | None:
    env = os.environ.get("FINANCE_INBOX_DIR")
    if env:
        return Path(env).expanduser()
    snap = _snapshot_path()
    return snap.parent / "inbox" if snap else None


def _last_nyi_tx(data: dict) -> dict | None:
    for t in data.get("recentTransactions") or []:
        if t.get("source") == "nyi":
            return t
    return None


def finance_delete_last() -> str:
    """Ask owner to confirm deleting the most recent entry ညီ added.

    Use for "နောက်ဆုံး စာရင်း ဖျက်", "မှားထည့်မိတာ ဖျက်ပေး".
    This does NOT delete anything yet: it shows a confirm card.
    Only after the owner taps ဖျက်မည် (or clearly confirms) call
    finance_delete with the tx_id and amount from this result.
    If the owner says မဖျက်ဘူး, do nothing.
    """
    data = _load()
    if isinstance(data, str):
        return data
    t = _last_nyi_tx(data)
    if t is None:
        return "ညီ ထည့်ထားတဲ့ စာရင်း မတွေ့ပါ — ဖျက်စရာ မရှိပါ။\n" + _age_note(data)
    sign = "+" if t.get("type") == "income" else "-"
    label = t.get("category") or t.get("type")
    when = f"{t.get('date')} {t.get('time')}".strip()
    question = (f"ညီ ထည့်ထားတဲ့ နောက်ဆုံး စာရင်း ဖျက်မလား?\n"
                f"{when} · {label} · {sign}{_kyat(t.get('amount', 0))}"
                + (f" · {t['note']}" if t.get("note") else ""))
    # R46: issue the machine confirm token bound to this entry.
    # finance_delete only proceeds after an owner confirm recorded
    # AFTER this moment (card tap sends "ဟုတ်ကဲ့ ဖျက်ပါ").
    try:
        from core import judgment
        judgment.issue("finance_delete",
                       {"tx_id": t.get("id"), "amount": t.get("amount")})
    except Exception:
        pass
    note = _emit(lambda a: a.build_confirm_card(question))
    lines = [question,
             f"[tx_id={t.get('id')} amount={t.get('amount')} — "
             "owner အတည်ပြုမှ finance_delete(tx_id, amount) ခေါ်ပါ။ "
             "အခု မဖျက်သေးဘူး။]"]
    if note:
        lines.append(note)
    return "\n".join(lines)


def finance_delete(tx_id: int, amount: int) -> str:
    """Delete one entry ညီ added, AFTER owner confirmed (ဖျက်မည်).

    Writes a delete-request to the Finance bridge inbox. Finance app
    processes it on next unlock and only deletes if the entry is
    ညီ's own (source=nyi) and the amount matches. Never claim the
    entry is already deleted — say Finance app ဖွင့်မှ ဖျက်မယ်.
    """
    data = _load()
    if isinstance(data, str):
        return data
    try:
        tx_id, amount = int(tx_id), int(amount)
    except Exception:
        return "Error: tx_id/amount မှားနေပါတယ်။"
    t = next((x for x in data.get("recentTransactions") or []
              if x.get("id") == tx_id), None)
    if t is None:
        return "Error: အဲဒီ စာရင်း snapshot မှာ မတွေ့ပါ။"
    if t.get("source") != "nyi":
        return "Error: ညီ ထည့်တာ မဟုတ်လို့ ဖျက်မရပါ။"
    if t.get("amount") != amount:
        return "Error: ပမာဏ မကိုက်ပါ — finance_delete_last ပြန်ခေါ်ပါ။"
    # R46 machine confirm: pending token from finance_delete_last +
    # owner confirm after it was issued. No token = refuse, however
    # sure the model is.
    from core import judgment
    if not judgment.verify("finance_delete",
                           {"tx_id": tx_id, "amount": amount}):
        return ("Error: အတည်ပြုချက် မရသေးပါ — finance_delete_last "
                "နဲ့ ကတ်ပြပြီး အကို ဖျက်မည် နှိပ်မှ ဖျက်ရမယ်။")
    inbox = _inbox_dir()
    if inbox is None:
        return "Error: FinanceBridge inbox မတွေ့ပါ။"
    req_id = f"del-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    payload = {"id": req_id, "kind": "nyi-delete", "version": 1,
               "txId": tx_id, "amount": amount}
    try:
        inbox.mkdir(parents=True, exist_ok=True)
        tmp = inbox / f".{req_id}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(inbox / f"{req_id}.json")
    except Exception as e:
        return f"Error: delete-request ရေးမရပါ ({type(e).__name__}: {e})"
    label = t.get("category") or t.get("type")
    return (f"ဖျက်ရန် ပို့ပြီးပြီ ကိုကြီး — {label} {_kyat(amount)}။ "
            "Finance app ဖွင့်လိုက်ရင် ဖျက်ပြီးသား ဖြစ်မယ်။")


ALL_TOOLS = (finance_balance, finance_month, finance_debts,
             finance_goals, finance_recent, finance_delete_last,
             finance_delete)
