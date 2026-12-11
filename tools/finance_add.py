"""Finance draft-entry tool for agent mode (Stage 4.3).

finance_add writes ONE draft JSON into Download/FinanceBridge/inbox/.
It never touches the Finance ledger: the owner confirms (or rejects)
the draft inside the Finance app, and only then it becomes a transaction.
Override inbox dir with FINANCE_INBOX_DIR env var (used by tests).
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

_MY = "၀၁၂၃၄၅၆၇၈၉"
_UNITS = {"ကုဋေ": 10_000_000, "သိန်း": 100_000, "သောင်း": 10_000,
          "ထောင်": 1_000, "ရာ": 100, "ဆယ်": 10}
_MAX = 1_000_000_000_000
_PARENTS = ("/storage/emulated/0/Download/FinanceBridge",
            "~/storage/downloads/FinanceBridge",
            "/sdcard/Download/FinanceBridge")
_UNIT_NAMES = {"shop": "shop", "car": "car", "personal": "personal",
               "ဆိုင်": "shop", "ကား": "car", "ကိုယ်ပိုင်": "personal"}
_WALLETS = {"cash": "လက်ငွေ", "kpay": "KPay", "wave": "Wave", "bank": "ဘဏ်"}


def parse_amount(text) -> int | None:
    """Burmese/ASCII amount -> int kyat. "၃ သောင်း", "၅ သိန်း", "၁ သိန်း ခွဲ",
    "၃သောင်းခွဲ", "1.5 သိန်း", "150000", "၁၅၀၀၀၀". None if ambiguous."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        n = int(text)
        return n if float(text) == n and 0 < n <= _MAX else None
    if not isinstance(text, str) or not text.strip():
        return None
    s = "".join(str(_MY.index(c)) if c in _MY else c for c in text.strip())
    s = re.sub(r"[,，\s]+", " ", s).strip()
    s = re.sub(r"ကျပ်$", "", s).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s.replace(" ", "")):
        n = int(s.replace(" ", ""))
        return n if 0 < n <= _MAX else None
    total, pending, last = 0.0, None, float("inf")
    for tok in s.split(" "):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(ကုဋေ|သိန်း|သောင်း|ထောင်|ရာ|ဆယ်)(ခွဲ)?", tok)
        if m:
            if pending is not None or _UNITS[m.group(2)] >= last:
                return None
            last = _UNITS[m.group(2)]
            total += float(m.group(1)) * last + (last / 2 if m.group(3) else 0)
        elif re.fullmatch(r"\d+(?:\.\d+)?", tok):
            if pending is not None:
                return None
            pending = float(tok)
        elif tok == "ခွဲ":
            if last == float("inf"):
                return None
            total += last / 2
        elif tok in _UNITS:
            if pending is None or _UNITS[tok] >= last:
                return None
            last = _UNITS[tok]
            total += pending * last
            pending = None
        else:
            return None
    if pending is not None:
        total += pending
    n = int(total)
    return n if total == n and 0 < n <= _MAX else None


def _inbox_dir() -> Path | None:
    env = os.environ.get("FINANCE_INBOX_DIR")
    if env:
        p = Path(env).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    for cand in _PARENTS:
        parent = Path(cand).expanduser()
        if parent.is_dir():
            inbox = parent / "inbox"
            inbox.mkdir(exist_ok=True)
            return inbox
    return None


def _known_names() -> tuple[set, dict] | None:
    """(wallet names, {kind: category names}) from snapshot, if present."""
    env = os.environ.get("FINANCE_SNAPSHOT_PATH")
    cands = [env] if env else [f"{p}/finance-snapshot.json" for p in _PARENTS]
    for cand in cands:
        if not cand:
            continue
        p = Path(cand).expanduser()
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        wallets = {w.get("name") for w in data.get("wallets") or []}
        cats = {"income": set(), "expense": set()}
        for c in data.get("categories") or []:
            if c.get("kind") in cats:
                cats[c["kind"]].add(c.get("name"))
        return wallets, cats
    return None


def finance_add(amount, type: str = "expense", category: str = "",
                wallet: str = "လက်ငွေ", unit: str = "personal",
                note: str = "", date: str = "") -> str:
    """Draft a Finance entry for the owner to confirm in the Finance app.

    amount: kyat, Burmese ok ("၃ သောင်း", "၅ သိန်း", "၁ သိန်း ခွဲ", 30000).
    type: "expense" (ထွက်ငွေ) or "income" (ဝင်ငွေ).
    category: existing Finance category name (e.g. ဆီဖိုး/ခရီး, မနက်ဈေးဖိုး,
    ဆိုင်ဝင်ငွေ); empty = အခြားထွက်ငွေ/အခြားဝင်ငွေ.
    wallet: လက်ငွေ / KPay / Wave / ဘဏ်. unit: shop(ဆိုင်)/car(ကား)/personal.
    date: YYYY-MM-DD, empty = today (Yangon).

    Use when owner says e.g. "ဆီဖိုး ၃ သောင်း မှတ်ထား", "ဆိုင် ဝင်ငွေ
    ၅ သိန်း ထည့်လိုက်". This only writes a DRAFT — tell the owner to open
    Finance app and tap လက်ခံပြီး သိမ်းမည် to confirm. Never claim it is
    saved in the ledger yet.
    """
    amt = parse_amount(amount)
    if amt is None:
        return f"Error: ပမာဏ နားမလည်ပါ: {amount!r} — ဥပမာ ၃ သောင်း / ၅ သိန်း / 30000"
    if type not in ("income", "expense"):
        return "Error: type က income (ဝင်ငွေ) သို့မဟုတ် expense (ထွက်ငွေ) ပဲ ရပါတယ်။"
    unit_key = _UNIT_NAMES.get(str(unit).strip())
    if unit_key not in ("shop", "car", "personal"):
        return "Error: unit က shop (ဆိုင်) / car (ကား) / personal (ကိုယ်ပိုင်) ပဲ ရပါတယ်။"
    wallet_name = _WALLETS.get(str(wallet).strip().lower(), str(wallet).strip()) or "လက်ငွေ"
    category_name = str(category).strip() or (
        "အခြားဝင်ငွေ" if type == "income" else "အခြားထွက်ငွေ")
    if date:
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            return f"Error: ရက်စွဲ မှားနေပါတယ်: {date} (YYYY-MM-DD)"
    else:
        date = (datetime.now(timezone.utc) + timedelta(hours=6.5)).strftime("%Y-%m-%d")
    known = _known_names()
    if known:
        wallets, cats = known
        if wallets and wallet_name not in wallets:
            return (f"Error: အိတ် \"{wallet_name}\" မရှိပါ။ ရှိတာ: "
                    + ", ".join(sorted(w for w in wallets if w)))
        if cats[type] and category_name not in cats[type]:
            return (f"Error: အမျိုးအစား \"{category_name}\" မရှိပါ။ ရှိတာ: "
                    + ", ".join(sorted(c for c in cats[type] if c)))
    inbox = _inbox_dir()
    if inbox is None:
        return ("Error: FinanceBridge folder မတွေ့ပါ။ Finance app ကို တစ်ခါ "
                "ဖွင့်ပြီး ဆက်တင် → ညီ တံတား Folder ရွေးထားလား စစ်ပါ။")
    entry_id = f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"
    draft = {"id": entry_id, "kind": "nyi-entry", "version": 1,
             "createdAt": datetime.now(timezone.utc).isoformat(),
             "type": type, "unit": unit_key, "wallet": wallet_name,
             "category": category_name, "amount": amt,
             "note": str(note).strip()[:500], "date": date}
    tmp = inbox / f".{entry_id}.tmp"
    tmp.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(inbox / f"{entry_id}.json")
    kind = "ဝင်ငွေ" if type == "income" else "ထွက်ငွေ"
    unit_label = {"shop": "ဆိုင်", "car": "ကား", "personal": "ကိုယ်ပိုင်"}[unit_key]
    note_part = f" · {draft['note']}" if draft["note"] else ""
    return (f"မူကြမ်း ပို့ထားပြီ: {kind} {amt:,} ကျပ် · {unit_label} · "
            f"{wallet_name} · {category_name} · {date}{note_part}\n"
            "Finance app ဖွင့်ပြီး လက်ခံပြီး သိမ်းမည် နှိပ်မှ စာရင်း ဝင်မှာပါ။")


ALL_TOOLS = (finance_add,)
