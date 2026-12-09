// Headless smoke test for the activity indicator (Thinking/Reading/Running)
// helpers embedded in web/index.html.
//   node act_test.js <path/to/index.html>
'use strict';
const fs = require('fs');

const html = fs.readFileSync(process.argv[2] || 'web/index.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const main = scripts.find(s => s.includes('setActivity'));
if (!main) { console.error('FAIL: script with setActivity not found'); process.exit(1); }
const start = main.indexOf("var statusTextEl=document.getElementById('status-text');");
const end = main.indexOf("document.querySelectorAll('.mode-btn')", start);
if (start < 0 || end < 0 || end < start) { console.error('FAIL: slice bounds'); process.exit(1); }
const slice = main.slice(start, end);

let failures = 0;
function eq(got, want, msg) {
  const g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { failures++; console.error(`FAIL ${msg}\n  got  ${g}\n  want ${w}`); }
  else console.log(`ok   ${msg}`);
}
function ok(c, m) { if (!c) { failures++; console.error('FAIL ' + m); } else console.log('ok   ' + m); }

function el() {
  return { textContent: '', className: '', hidden: false, disabled: false, classList: { add() {}, remove() {} }, style: {} };
}
const statusTextEl = el();
const activityEl = el();
const actLabelEl = el();
const actTimeEl = el();
const mascotEl = el();
const bubbleNameEl = el();
const bubbleTextEl = el();
const sendBtn = el();
const inputEl = el();
const documentStub = { getElementById: (id) => ({ 'status-text': statusTextEl, 'activity': activityEl, 'act-label': actLabelEl, 'act-time': actTimeEl, 'mascot': mascotEl, 'bubble-name': bubbleNameEl, 'bubble-text': bubbleTextEl }[id] || el()) };
const state = { busy: false, abort: null };

const api = new Function(
  'document', 'state', 'sendBtn', 'inputEl',
  slice + `
  return { setStatus, clearActivity, setActivity, activityFor, setBusy, killTyping,
           setMascot, activityTick, formatElapsed,
           getActTimer: () => actTimer,
           getActStartedAt: () => actStartedAt,
           setActStartedAt: (t) => { actStartedAt = t; },
           getMascotState: () => mascotState,
           getMascotSrc: () => mascotEl.src,
           getBubbleText: () => bubbleTextEl.textContent,
           setTyping: (e) => { typingEl = e; },
           setActPhase: (p) => { actPhase = p; } };`
)(documentStub, state, sendBtn, inputEl);

// setStatus writes to the span, not the whole bar (the pill lives inside #status)
api.setStatus('ready');
eq(statusTextEl.textContent, 'ready', 'setStatus targets #status-text');

// thinking → running → thinking cycle
api.setActivity('thinking', 'Thinking…');
eq(activityEl.hidden, false, 'pill shown');
eq(activityEl.className, 'activity thinking', 'thinking phase class');
eq(actLabelEl.textContent, 'Thinking…', 'thinking label');

api.setActivity('running', 'Running run_command');
eq(activityEl.className, 'activity running', 'running phase class');
eq(actLabelEl.textContent, 'Running run_command', 'running label');

api.setActivity('thinking', 'Thinking…');
eq(activityEl.className, 'activity thinking', 'back to thinking');

api.setActivity('reading', 'Reading config.py');
eq(activityEl.className, 'activity reading', 'reading phase class');

api.clearActivity();
eq(activityEl.hidden, true, 'pill hidden when idle');

// the typing bubble mirrors the label
const bubbleChild = { className: 'typing', textContent: 'thinking' };
const bubble = { firstChild: bubbleChild, removed: false, remove() { this.removed = true; } };
api.setTyping(bubble);
api.setActivity('thinking', 'Reading file…');
eq(bubbleChild.textContent, 'Reading file…', 'typing bubble follows the phase');
api.setTyping(null);

// killTyping is safe when there is no bubble
api.killTyping();
ok(true, 'killTyping with no bubble does not throw');

// tool → phase mapping
eq(api.activityFor('read_file', { path: '/sdcard/a.py' }),
   ['reading', 'Reading a.py'], 'read_file → Reading <file>');
eq(api.activityFor('list_files', { directory: '/sdcard/x' }),
   ['reading', 'Listing x'], 'list_files → Listing <dir>');
eq(api.activityFor('write_file', { path: '/sdcard/out.py' }),
   ['running', 'Writing out.py'], 'write_file → Writing <file>');
eq(api.activityFor('run_command', { command: 'ls -la /sdcard' }),
   ['running', 'Running ls -la /sdcard'], 'run_command → Running <cmd>');
eq(api.activityFor('run_command', {}),
   ['running', 'Running shell'], 'run_command without args → shell');
eq(api.activityFor('web_search', { query: 'burmese' }),
   ['running', 'Searching…'], 'web_search → Searching');
eq(api.activityFor('smart_search', {}),
   ['running', 'Searching…'], 'smart_search → Searching');
eq(api.activityFor('web_fetch', { url: 'https://example.com/x' }),
   ['running', 'Fetching https://example.com/x'], 'web_fetch → Fetching <url>');
eq(api.activityFor('set_alarm', { hour: 7 }),
   ['running', 'Running set_alarm'], 'unknown-ish tool falls back to Running <tool>');
eq(api.activityFor('nonexistent_tool', null),
   ['running', 'Running nonexistent_tool'], 'null args tolerated');

// setBusy(false) is the single choke point that clears the pill
api.setActivity('thinking', 'Thinking…');
state.busy = true;
api.setBusy(true);
ok(!activityEl.hidden, 'setBusy(true) leaves the pill alone');
api.setBusy(false);
eq(activityEl.hidden, true, 'setBusy(false) clears the pill');
eq(sendBtn.textContent, '➤', 'idle button glyph restored');

// F16: the header mascot + bubble follow the same activity signal
eq(api.getMascotState(), 'idle', 'mascot idles after clearActivity');
eq(api.getMascotSrc(), '/static/mascot-idle.webp', 'idle mascot asset');
eq(api.getBubbleText(), 'ready', 'bubble falls back to ready when idle');
api.setActivity('running', 'Running run_command');
eq(api.getMascotState(), 'working', 'mascot works during a phase');
eq(api.getMascotSrc(), '/static/mascot-working.webp', 'working mascot asset');
eq(api.getBubbleText(), 'Running run_command', 'bubble mirrors the label');
api.setActivity('waiting', 'Waiting — retrying in 30s');
eq(activityEl.className, 'activity waiting', 'waiting phase class');
eq(api.getMascotState(), 'working', 'mascot stays working while waiting');
eq(api.getBubbleText(), 'Waiting — retrying in 30s', 'bubble shows the wait');
api.clearActivity();
eq(api.getMascotSrc(), '/static/mascot-idle.webp', 'mascot idles again after clear');
eq(api.getBubbleText(), 'ready', 'bubble back to ready after clear');

// R34.3: the elapsed ticker on the current activity.
// R34.4: the elapsed text lives in its own #act-time badge (flex:none) —
// the pill's label is nowrap+ellipsis, so the R34.3 label suffix was
// cut off for long tool names; the label itself now stays clean.
eq(api.formatElapsed(0), '0s', 'elapsed 0 → 0s');
eq(api.formatElapsed(42000), '42s', 'elapsed under a minute → Ns');
eq(api.formatElapsed(60000), '1:00', 'elapsed at a minute → M:SS');
eq(api.formatElapsed(443000), '7:23', 'elapsed 443s → 7:23');

api.setActivity('running', 'Running delegate_code');
ok(api.getActTimer() !== null, 'ticker starts on a running activity');
ok(api.getActStartedAt() > 0, 'activity start time recorded');
eq(actLabelEl.textContent, 'Running delegate_code', 'label starts clean');
eq(actTimeEl.textContent, '', 'badge starts empty');
api.setActStartedAt(1000000);
api.activityTick(1000000 + 42000);
eq(actTimeEl.textContent, '42s', 'tick writes the Ns elapsed into the badge');
eq(actLabelEl.textContent, 'Running delegate_code', 'label stays clean on tick');
api.activityTick(1000000 + 443000);
eq(actTimeEl.textContent, '7:23', 'tick writes the M:SS elapsed into the badge');
eq(actLabelEl.textContent, 'Running delegate_code', 'label still clean after M:SS tick');
eq(api.getBubbleText(), 'Running delegate_code', 'mascot bubble keeps the base label');

api.setActivity('thinking', 'Thinking…');
eq(actLabelEl.textContent, 'Thinking…', 'changing the activity swaps the label');
eq(actTimeEl.textContent, '', 'changing the activity resets the badge');
ok(api.getActTimer() !== null, 'ticker restarts for the new activity');
api.setActStartedAt(2000000);
api.activityTick(2000000 + 5000);
eq(actTimeEl.textContent, '5s', 'tick follows the new activity');
eq(actLabelEl.textContent, 'Thinking…', 'new label stays clean on tick');

api.clearActivity();
eq(api.getActTimer(), null, 'clearing the activity stops the ticker');
eq(actTimeEl.textContent, '', 'clearing the activity empties the badge');
api.activityTick(2000000 + 999999);
eq(actTimeEl.textContent, '', 'a stray tick after clear changes nothing');
eq(actLabelEl.textContent, 'Thinking…', 'label untouched by a stray tick');

console.log(failures ? `\n${failures} FAILED` : '\nALL PASS');
process.exit(failures ? 1 : 0);
