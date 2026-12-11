# A2UI-lite v3 — အတည်ပြု ကတ် + ဖျက်တဲ့ tool

Stage 2 ကတ် ၅ မျိုးအပြင် အခု:
- "နောက်ဆုံး စာရင်း ဖျက်" ပြောရင် ညီက အတည်ပြု ကတ် ပြမယ်
  (ရက်စွဲ အချိန် အမျိုးအစား ပမာဏ ပါ) — ဖျက်မည် နှိပ်မှ ဖျက်မယ်
- ညီ ထည့်ထားတဲ့ စာရင်းပဲ ဖျက်လို့ရမယ်။ ကိုယ်တိုင် ထည့်တာ
  ဖျက်ခိုင်းရင် ညီက ငြင်းမယ်
- ဖျက်တာက Finance app ဖွင့်မှ တကယ် ဖျက်မယ် (delete-request
  ကို app က unlock ချိန် စစ်ပြီး ဖျက်တာ) — Finance v0.4.4 လိုတယ်
- နောက်ဆုံး စာရင်း ကတ်မှာ အချိန် ပေါ်မယ် (Finance v0.4.4 snapshot)
- ကတ် ပါရင် ညီ စာကို တစ်ကြောင်းတည်း တိုတို ဖြေအောင်
  ညွှန်ကြားချက် ပိုတင်းထားတယ်

Tool အသစ် ၂ ခုက tools/finance.py ထဲမှာပဲ ပါတာမို့
tools/__init__.py ပြင်စရာ မလိုဘူး (tool အရေအတွက် ၄၂ ခု ဖြစ်မယ်)။

## တပ်နည်း (Termux)

အရင် Finance v0.4.4 update တင်ပြီး app တစ်ခါ ဖွင့်ပါ။
ပြီးရင် ZIP ကို ဖုန်း Download ထဲ ထည့်ပြီး:

```
cd ~/ai-agent && unzip -o ~/storage/downloads/nyi-a2ui-v3.zip && python3 apply_a2ui.py
```

"A2UI-LITE V3 APPLY OK" ပေါ်ရင် ညီကို ပြန် စပြီး
"နောက်ဆုံး စာရင်း ဖျက်" မေးကြည့်ပါ။ အတည်ပြု ကတ် ပေါ်လာရင်
ဖျက်ချင်မှ ဖျက်မည် နှိပ်ပါ၊ ပြီးရင် Finance app ဖွင့်ပါ။
STOP ပေါ်ရင် ဘာမှ မပြောင်းသေးဘူး — output ကို ပြန်ပို့ပါ။

## ပြန်ဖြုတ်နည်း (rollback)

A2UI မတပ်ခင် အခြေအနေကို ပြန်သွားမယ်:

```
cd ~/ai-agent && cp routes/chat.py.a2ui-bak routes/chat.py && cp web/index.html.a2ui-bak web/index.html && cp tools/finance.py.a2ui-bak tools/finance.py && rm tools/a2ui.py apply_a2ui.py
```

ပြီးရင် ညီကို ပြန် စပါ။

## ဖိုင်များ

- tools/a2ui.py — ကတ် catalog + validation
- tools/finance.py — Finance tool များ (ဖျက်တဲ့ tool ၂ ခု အပါ)
- apply_a2ui.py — chat route + web renderer patch (anchor မကိုက်ရင် STOP)
- tests/test_a2ui.py — test များ
