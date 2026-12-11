// Headless test for reading mode (stick-to-bottom pinning) in web/index.html.
//   node tests/ui_reading_mode_test.js [path/to/index.html]
// Pins: pinned follows new content; a user scroll-up unpins and the view
// stays put while content streams in; the ⬇ pill jumps back and re-pins;
// scrolling back to the bottom re-pins; sending re-pins; content growth
// without a user gesture never unpins.
'use strict';
const fs = require('fs');

const html = fs.readFileSync(process.argv[2] || 'web/index.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const main = scripts.find(s => s.includes('chatPinned'));
if (!main) { console.error('FAIL: script with chatPinned not found'); process.exit(1); }
const start = main.indexOf('// ── Reading mode');
const endMark = '// ── end reading mode ──';
const end = main.indexOf(endMark, start);
if (start < 0 || end < 0) { console.error('FAIL: slice bounds'); process.exit(1); }
const slice = main.slice(start, end + endMark.length);
const amStart = main.indexOf('function appendMsg(');
const amEnd = main.indexOf('\n', amStart);
if (amStart < 0 || amEnd < 0) { console.error('FAIL: appendMsg not found'); process.exit(1); }
const appendMsgSrc = main.slice(amStart, amEnd);

let failures = 0;
function eq(got, want, msg) {
  const g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { failures++; console.error(`FAIL ${msg}\n  got  ${g}\n  want ${w}`); }
  else console.log(`ok   ${msg}`);
}
function ok(c, m) { if (!c) { failures++; console.error('FAIL ' + m); } else console.log('ok   ' + m); }

// Pill exists in markup, labelled, hidden at start.
ok(html.includes('id="new-msg-pill"'), 'pill button in markup');
ok(html.includes('⬇ စာအသစ်'), 'pill label is ⬇ စာအသစ်');

// Chat container stub with browser-like scrollTop clamping.
const chatEl = {
  scrollHeight: 1000, clientHeight: 400, _top: 600,
  handlers: {}, children: [],
  addEventListener(name, fn) { (this.handlers[name] = this.handlers[name] || []).push(fn); },
  appendChild(d) { this.children.push(d); },
  querySelector() { return null; },
};
Object.defineProperty(chatEl, 'scrollTop', {
  get() { return this._top; },
  set(v) { this._top = Math.max(0, Math.min(v, this.scrollHeight - this.clientHeight)); },
});
const pill = {
  hidden: true, handlers: {},
  addEventListener(name, fn) { (this.handlers[name] = this.handlers[name] || []).push(fn); },
};
const windowStub = {
  handlers: {},
  addEventListener(name, fn) { (this.handlers[name] = this.handlers[name] || []).push(fn); },
};
const documentStub = {
  getElementById: (id) => (id === 'new-msg-pill' ? pill : null),
  createElement: () => ({ className: '', textContent: '', innerHTML: '' }),
};

const api = new Function(
  'chatEl', 'document', 'window', 'clearWelcome', 'renderMarkdown',
  slice + '\n' + appendMsgSrc + `
  return { scrollBottom, appendMsg, pinChatBottom,
           isPinned: () => chatPinned };`
)(chatEl, documentStub, windowStub, () => {}, (t) => t);

function fire(el, name) { (el.handlers[name] || []).forEach(fn => fn({})); }
function fireScroll() { fire(chatEl, 'scroll'); }
function userScrollTo(top) { fire(chatEl, 'touchmove'); chatEl.scrollTop = top; fireScroll(); }

// Starts pinned at the bottom, pill hidden.
fireScroll();
eq(api.isPinned(), true, 'starts pinned');
eq(pill.hidden, true, 'pill hidden while pinned');

// Pinned + new content → follows to the bottom.
chatEl.scrollHeight = 1400;
api.scrollBottom(); fireScroll();
eq(chatEl.scrollTop, 1000, 'pinned: new content scrolls to bottom');

// Content growth with no user gesture never unpins (fast streaming).
chatEl.scrollHeight = 2200;
fireScroll();
eq(api.isPinned(), true, 'growth without gesture stays pinned');
eq(pill.hidden, true, 'growth without gesture keeps pill hidden');
api.scrollBottom(); fireScroll();
eq(chatEl.scrollTop, 1800, 'pinned again at new bottom');

// User drags back to read → unpins, pill shows, view stays put.
userScrollTo(1200);
eq(api.isPinned(), false, 'user scroll-up unpins');
eq(pill.hidden, false, 'pill visible when unpinned');
chatEl.scrollHeight = 2600;
api.scrollBottom();
eq(chatEl.scrollTop, 1200, 'unpinned: streamed content does not move view');
api.appendMsg('more streamed text', 'assistant');
eq(chatEl.scrollTop, 1200, 'unpinned: assistant bubble does not move view');
eq(pill.hidden, false, 'pill still visible while unpinned');

// Pill tap → jump to bottom, re-pin, pill hides.
fire(pill, 'click'); fireScroll();
eq(chatEl.scrollTop, 2200, 'pill tap scrolls to bottom');
eq(api.isPinned(), true, 'pill tap re-pins');
eq(pill.hidden, true, 'pill hides after tap');

// Manual scroll back to near the bottom re-pins and hides the pill.
userScrollTo(1500);
eq(api.isPinned(), false, 'unpinned again after scroll-up');
userScrollTo(2150); // within 80px of bottom (2600-400=2200)
eq(api.isPinned(), true, 'manual scroll to bottom re-pins');
eq(pill.hidden, true, 'pill hides on manual re-pin');

// Sending a message while unpinned re-pins and jumps to bottom.
userScrollTo(1400);
eq(api.isPinned(), false, 'unpinned before send');
api.appendMsg('hello', 'user');
eq(api.isPinned(), true, 'send re-pins');
eq(chatEl.scrollTop, 2200, 'send jumps to bottom');
eq(pill.hidden, true, 'pill hides after send');
fireScroll(); // browsers fire scroll for programmatic scrolls too

// Resize (keyboard/rotation): pinned view stays glued, unpinned stays put.
chatEl.scrollHeight = 3000;
fire(windowStub, 'resize');
eq(chatEl.scrollTop, 2600, 'resize while pinned stays at bottom');
fireScroll();
userScrollTo(1600);
chatEl.scrollHeight = 3400;
fire(windowStub, 'resize');
eq(chatEl.scrollTop, 1600, 'resize while unpinned does not move view');

if (failures) { console.error(failures + ' failure(s)'); process.exit(1); }
console.log('ui_reading_mode: ALL PASS');
