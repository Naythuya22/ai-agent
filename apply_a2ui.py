"""Apply A2UI-lite Stage 2 (catalog v2) to routes/chat.py + web/index.html.

Works on a fresh tree and on a Stage-1-applied tree (renderer block
is replaced). Anchored patches only: every anchor must match exactly
the expected number of times or nothing is written for that file.
Backups: *.a2ui-bak (created once, never overwritten — they hold the
pre-A2UI originals). Idempotent: re-running is a no-op.
Run from ~/ai-agent:  python3 apply_a2ui.py
Rollback: cp routes/chat.py.a2ui-bak routes/chat.py (same index.html),
restore tools/finance.py from its .a2ui-bak, rm tools/a2ui.py.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CHAT_PATCHES = [
    (
        'log = get_logger("routes.chat")\n',
        'log = get_logger("routes.chat")\n\n\n'
        '# A2UI-lite: cards queued by tools (tools/a2ui.py) travel to the\n'
        '# UI on this side channel only — never into the model context.\n'
        '# Stored as {"role": "card"}, which every context builder skips,\n'
        '# so old-chat replay can redraw the card (buttons stale).\n'
        'def _drain_cards(agent_mode):\n'
        '    try:\n'
        '        from tools.a2ui import drain_cards\n'
        '        cards = drain_cards()\n'
        '    except Exception:\n'
        '        return []\n'
        '    for c in cards:\n'
        '        agent_mode._messages.append({"role": "card", "card": c})\n'
        '    return cards\n\n\n'
        'def _clear_cards():\n'
        '    try:\n'
        '        from tools.a2ui import drain_cards\n'
        '        drain_cards()\n'
        '    except Exception:\n'
        '        pass\n',
        1,
    ),
    (
        "        agent_mode.begin_turn(msg)\n"
        "        # Batch 4.2i-B (H2): parity with the v2 route (L708). The\n",
        "        agent_mode.begin_turn(msg)\n"
        "        _clear_cards()  # A2UI-lite: no card leaks across turns\n"
        "        # Batch 4.2i-B (H2): parity with the v2 route (L708). The\n",
        1,
    ),
    (
        "            events, trace = _tool_events(agent_mode._messages[before_len:])\n"
        "            for ev in events:\n"
        "                yield _sse(ev)\n",
        "            events, trace = _tool_events(agent_mode._messages[before_len:])\n"
        "            for ev in events:\n"
        "                yield _sse(ev)\n"
        "            _cards = _drain_cards(agent_mode)  # A2UI-lite\n"
        "            for _card in _cards:\n"
        "                yield _sse({\"type\": \"card\", \"card\": _card})\n"
        "            if _cards:\n"
        "                try:\n"
        "                    agent_mode._save_turn()  # persist card entries\n"
        "                except Exception:\n"
        "                    pass\n",
        1,
    ),
    (
        '                        yield _sse({"type": "tool_result", "tool": name, "result": result[:500], "result_len": len(result)})\n',
        '                        yield _sse({"type": "tool_result", "tool": name, "result": result[:500], "result_len": len(result)})\n'
        '                        for _card in _drain_cards(agent_mode):  # A2UI-lite\n'
        '                            yield _sse({"type": "card", "card": _card})\n',
        1,
    ),
    (
        "                agent_mode.begin_turn(msg)\n"
        "                agent_mode._clear_turn_cache()\n",
        "                agent_mode.begin_turn(msg)\n"
        "                agent_mode._clear_turn_cache()\n"
        "                _clear_cards()  # A2UI-lite\n",
        1,
    ),
    (
        '                            yield _frame("tool", {\n'
        '                                "name": payload.get("name", ""),\n'
        '                                "args": payload.get("args", {}),\n'
        '                                "result": payload.get("result", ""),\n'
        '                            })\n',
        '                            yield _frame("tool", {\n'
        '                                "name": payload.get("name", ""),\n'
        '                                "args": payload.get("args", {}),\n'
        '                                "result": payload.get("result", ""),\n'
        '                            })\n'
        '                            for _card in _drain_cards(agent_mode):  # A2UI-lite\n'
        '                                yield _frame("card", {"card": _card})\n',
        1,
    ),
]

RENDERER = r'''
// A2UI-lite Stage 2 renderer (catalog v2; v1 balance cards still
// render for old-chat replay). Card text is drawn with textContent
// ONLY — never innerHTML. Buttons carry an allowlisted action id;
// the prompt sent is fixed here, never from the card. Colors use the
// theme CSS vars, so dark/light both work.
var A2UI_ACTIONS={
  finance_detail:'အကြွေးနဲ့ စုငွေ ပန်းတိုင် အသေးစိတ် ပြပါ',
  finance_month:'ဒီလ ဝင်ငွေ ထွက်ငွေ ပြပါ',
  finance_balance:'ငွေ ဘယ်လောက် ရှိလဲ',
  finance_debts:'အကြွေး အသေးစိတ် ပြပါ',
  finance_goals:'စုငွေ ပန်းတိုင် ပြပါ',
  finance_recent:'နောက်ဆုံး စာရင်းတွေ ပြပါ',
  confirm_delete:'ဟုတ်ကဲ့ ဖျက်ပါ',
  confirm_keep:'မဖျက်ဘူး ထားလိုက်ပါ'
};
var A2UI_TYPES={finance_balance:1,finance_month:1,finance_debts:1,
  finance_goals:1,finance_recent:1,confirm:1};
function a2uiNum(v){return (typeof v==='number'&&isFinite(v))?v:null}
function a2uiKyat(v){var n=a2uiNum(v);return n===null?'—':n.toLocaleString('en-US')+' ကျပ်'}
function a2uiStr(v){return typeof v==='string'?v:''}
function appendCard(card,stale){
  if(!card||(card.v!==1&&card.v!==2)||!A2UI_TYPES[card.type])return null;
  if(card.v===1&&card.type!=='finance_balance')return null;
  if(typeof card.title!=='string')return null;
  clearWelcome();
  var d=document.createElement('div');d.className='msg assistant a2ui-card';
  d.style.cssText='background:var(--bg-2,#fff);color:var(--text,#111);'+
    'border:1px solid var(--border,#ccc);border-radius:12px;'+
    'padding:12px 14px;max-width:92%';
  function row(label,value,bold,color){
    var r=document.createElement('div');
    r.style.cssText='display:flex;justify-content:space-between;gap:16px;padding:2px 0'+
      (bold?';font-weight:700;font-size:17px':'');
    var a=document.createElement('span');a.textContent=label;
    var b=document.createElement('span');b.textContent=value;
    if(color)b.style.color=color;
    r.appendChild(a);r.appendChild(b);d.appendChild(r);
  }
  function bar(pct,color){
    var track=document.createElement('div');
    track.style.cssText='height:8px;border-radius:4px;margin:2px 0 6px;'+
      'background:var(--track,#e1e5ea)';
    var fill=document.createElement('div');
    var p=Math.max(0,Math.min(100,a2uiNum(pct)||0));
    fill.style.cssText='height:8px;border-radius:4px;width:'+p+'%;'+
      'background:'+(color||'var(--accent,#0b8469)');
    track.appendChild(fill);d.appendChild(track);
  }
  function rows(list){return Array.isArray(list)?list.slice(0,12):[]}
  row(card.title,'',true);
  if(card.type==='finance_balance'){
    row('စုစုပေါင်း',a2uiKyat(card.total),true);
    rows(card.wallets).forEach(function(w){
      if(w&&typeof w.name==='string')row(w.name,a2uiKyat(w.balance),false);
    });
    row('ရစရာ / ပေးစရာ',a2uiKyat(card.receivable)+' / '+a2uiKyat(card.payable),false);
    row('အသားတင် ပိုင်ဆိုင်မှု',a2uiKyat(card.net_worth),false);
  }else if(card.type==='finance_month'){
    row('ဝင်ငွေ',a2uiKyat(card.income),false,'var(--accent,#0b8469)');
    row('ထွက်ငွေ',a2uiKyat(card.expense),false,'var(--crit,#d93025)');
    row('ကျန်',a2uiKyat(card.net),true);
    rows(card.categories).forEach(function(c){
      if(!c||typeof c.name!=='string')return;
      row(c.name+' ('+(c.kind==='income'?'ဝင်':'ထွက်')+')',a2uiKyat(c.total),false);
      bar(c.pct,c.kind==='income'?'var(--accent,#0b8469)':'var(--crit,#d93025)');
    });
  }else if(card.type==='finance_debts'){
    row('ရစရာ စုစုပေါင်း',a2uiKyat(card.receivable),false,'var(--accent,#0b8469)');
    row('ပေးစရာ စုစုပေါင်း',a2uiKyat(card.payable),false,'var(--crit,#d93025)');
    rows(card.rows).forEach(function(r){
      if(!r||typeof r.person!=='string')return;
      var label=(r.direction==='owe_me'?'ရစရာ · ':'ပေးစရာ · ')+r.person+
        (a2uiStr(r.due)?' · '+r.due:'');
      row(label,a2uiKyat(r.remaining),false);
    });
  }else if(card.type==='finance_goals'){
    rows(card.rows).forEach(function(r){
      if(!r||typeof r.name!=='string')return;
      row(r.name,a2uiKyat(r.saved)+' / '+a2uiKyat(r.target)+
        ' ('+(a2uiNum(r.pct)||0)+'%)',false);
      bar(r.pct);
      row('ကျန်သေး',a2uiKyat(r.remaining),false);
    });
  }else if(card.type==='finance_recent'){
    rows(card.rows).forEach(function(r){
      if(!r||typeof r.label!=='string')return;
      var when=a2uiStr(r.date)+(a2uiStr(r.time)?' '+r.time:'');
      var sign=r.type==='income'?'+':(r.type==='transfer'?'⇄':'-');
      var label=when+' · '+r.label+(r.source==='nyi'?' · ညီ ထည့်တာ':'');
      row(label,sign+a2uiKyat(r.amount),false,
        r.type==='income'?'var(--accent,#0b8469)':
        (r.type==='expense'?'var(--crit,#d93025)':''));
    });
  }else if(card.type==='confirm'){
    var q=document.createElement('div');
    q.style.cssText='padding:4px 0';
    q.textContent=a2uiStr(card.question);d.appendChild(q);
  }
  if(a2uiStr(card.age_note)){
    var age=document.createElement('div');
    age.style.cssText='color:var(--text-2,#666);font-size:12px;padding-top:4px';
    age.textContent=card.age_note;d.appendChild(age);
  }
  var btns=Array.isArray(card.buttons)?card.buttons.slice(0,3):[];
  var barEl=document.createElement('div');
  barEl.style.cssText='display:flex;gap:8px;padding-top:8px;flex-wrap:wrap';
  btns.forEach(function(b){
    if(!b||!A2UI_ACTIONS[b.action])return;
    var btn=document.createElement('button');btn.type='button';
    btn.textContent=a2uiStr(b.label);
    var danger=b.action==='confirm_delete';
    btn.style.cssText='border:0;border-radius:8px;padding:6px 14px;'+
      'cursor:pointer;font-family:inherit;color:var(--accent-on,#fff);'+
      'background:'+(danger?'var(--crit,#d93025)':'var(--accent,#0b8469)');
    if(stale){btn.disabled=true;btn.style.opacity='.45';
      btn.style.cursor='default';btn.title='အဟောင်း ကတ် — ခလုတ် မရတော့ပါ'}
    btn.addEventListener('click',function(){
      if(stale||state.busy)return;
      barEl.querySelectorAll('button').forEach(function(x){
        x.disabled=true;x.style.opacity='.45'});
      send(A2UI_ACTIONS[b.action]);
    });
    barEl.appendChild(btn);
  });
  if(barEl.childNodes.length)d.appendChild(barEl);
  chatEl.appendChild(d);scrollBottom();return d;
}
'''

WEB_PATCHES = [
    (
        "        }else if(evt.type==='tool_result'){\n",
        "        }else if(evt.type==='card'){\n"
        "          appendCard(evt.card,false);\n"
        "        }else if(evt.type==='tool_result'){\n",
        1,
    ),
    (
        "      appendMsg(m.text||'',m.role==='user'?'user':'assistant');\n",
        "      if(m.role==='card'){appendCard(m.card,true)}else{appendMsg(m.text||'',m.role==='user'?'user':'assistant')}\n",
        3,
    ),
]

RENDERER_RE = re.compile(
    r"\n// A2UI-lite Stage [12] renderer.*?(?=\nfunction appendToolTrace)",
    re.S)


def _backup(path: Path) -> None:
    bak = path.with_name(path.name + ".a2ui-bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def apply_chat(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "A2UI-lite" in text:
        print("chat.py: already applied, skipping")
        return True
    for anchor, _repl, count in CHAT_PATCHES:
        found = text.count(anchor)
        if found != count:
            print(f"STOP: chat.py: anchor found {found}x, "
                  f"expected {count}x:\n  {anchor[:90]!r}")
            return False
    _backup(path)
    for anchor, repl, _count in CHAT_PATCHES:
        text = text.replace(anchor, repl)
    path.write_text(text, encoding="utf-8")
    print(f"chat.py: patched ({len(CHAT_PATCHES)} anchors)")
    return True


def apply_web(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "A2UI-lite Stage 2 renderer" in text:
        print("index.html: already Stage 2, skipping")
        return True
    fresh = "A2UI-lite" not in text
    if fresh:
        for anchor, _repl, count in WEB_PATCHES:
            found = text.count(anchor)
            if found != count:
                print(f"STOP: index.html: anchor found {found}x, "
                      f"expected {count}x:\n  {anchor[:90]!r}")
                return False
        if text.count("function appendToolTrace(trace){") != 1:
            print("STOP: index.html: appendToolTrace anchor missing")
            return False
    elif not RENDERER_RE.search(text):
        print("STOP: index.html: Stage 1 renderer block not found")
        return False
    _backup(path)
    if fresh:
        for anchor, repl, _count in WEB_PATCHES:
            text = text.replace(anchor, repl)
        text = text.replace("function appendToolTrace(trace){",
                            RENDERER + "\nfunction appendToolTrace(trace){", 1)
        print("index.html: patched (fresh)")
    else:
        text = RENDERER_RE.sub(lambda _m: RENDERER, text, count=1)
        print("index.html: renderer upgraded Stage 1 -> Stage 2")
    path.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    ok = apply_chat(ROOT / "routes" / "chat.py")
    ok = apply_web(ROOT / "web" / "index.html") and ok
    if not ok:
        print("Nothing else written. Send this output back before retrying.")
        return 1
    print("A2UI-LITE V3 APPLY OK — restart ညီ, then ask: နောက်ဆုံး စာရင်း ဖျက်")
    return 0


if __name__ == "__main__":
    sys.exit(main())
