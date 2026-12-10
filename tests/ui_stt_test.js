// Headless test for the R39 floating STT mic in web/index.html.
//   node tests/ui_stt_test.js [path/to/index.html]
// Pins: mic floats above composer (not in composer row), bridge
// start/stop, transcript fills composer and is NEVER auto-sent,
// error/503 paths honest.
'use strict';
const fs = require('fs');

const html = fs.readFileSync(process.argv[2] || 'web/index.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const main = scripts.find(s => s.includes('sttToggle'));
if (!main) { console.error('FAIL: script with sttToggle not found'); process.exit(1); }

let failures = 0;
function eq(got, want, msg) {
  const g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { failures++; console.error(`FAIL ${msg}\n  got  ${g}\n  want ${w}`); }
  else console.log(`ok   ${msg}`);
}
function ok(c, m) { if (!c) { failures++; console.error('FAIL ' + m); } else console.log('ok   ' + m); }

// ── Placement: floating above composer, composer row untouched ─────
ok(html.includes('id="stt-btn"'), 'stt button exists');
ok(/#stt-btn\{position:absolute;right:14px;bottom:calc\(100% \+ 8px\)/.test(html),
   'stt button floats above composer right side');
const form = html.slice(html.indexOf('<form id="input-form">'),
                        html.indexOf('</form>'));
ok(!form.includes('stt-btn'), 'stt button NOT inside composer form');
ok(!form.includes('voice-btn'), 'old composer-row mic removed');
const footer = html.slice(html.indexOf('<footer>'), html.indexOf('</footer>'));
ok(footer.includes('id="stt-btn"'), 'stt button lives in footer (absolute anchor)');

// ── Behaviour slice ─────────────────────────────────────────────────
const iStart = main.indexOf('// ── STT mic (Release 39)');
const iEnd = main.indexOf('// ── end STT mic', iStart);
if (iStart < 0 || iEnd < 0) { console.error('FAIL: stt bounds'); process.exit(1); }
const impl = main.slice(iStart, iEnd);

function el() {
  const classes = new Set();
  return {
    hidden: false, value: '', textContent: '', attrs: {}, listeners: {},
    classList: {
      add(c) { classes.add(c); }, remove(c) { classes.delete(c); },
      toggle(c, on) { on ? classes.add(c) : classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    focus() { this.focused = true; },
    classes,
  };
}

function build(windowStub, fetchStub) {
  const sttBtn = el();
  const inputEl = el();
  const state = { mode: 'agent', busy: false, listening: false };
  const status = { text: '' };
  const inserted = [];
  const documentStub = {
    getElementById: (id) => (id === 'stt-btn' ? sttBtn : el()),
  };
  const api = new Function(
    'document', 'window', 'navigator', 'state', 'inputEl', 'setStatus',
    'insertTranscript', 'startListening', 'voiceSupported', 'fetch',
    'confirm', 'Blob',
    impl + `
    return { sttToggle, sttDone, sttWavBlob,
             get state() { return sttState; } };`
  )(documentStub, windowStub, {}, state, inputEl,
    (t) => { status.text = t || ''; },
    (t) => { inserted.push(t); inputEl.value += t; },
    () => { inserted.push('__webspeech__'); },
    false,
    fetchStub || (() => Promise.reject(new Error('no fetch stub'))),
    () => false,
    Blob);
  return { api, sttBtn, inputEl, state, status, inserted, windowStub };
}

// Bridge path: tap start, tap stop, result fills composer only.
{
  const calls = [];
  const win = { NyiNative: {
    startRecording() { calls.push('start'); },
    stopRecording() { calls.push('stop'); },
  } };
  const t = build(win);
  t.api.sttToggle();
  eq(calls, ['start'], 'bridge startRecording on first tap');
  eq(t.api.state, 'recording', 'recording state after start');
  ok(t.sttBtn.classes.has('listening'), 'listening indicator on');
  t.api.sttToggle();
  eq(calls, ['start', 'stop'], 'bridge stopRecording on second tap');
  eq(t.api.state, 'working', 'working while transcribing');
  win.__nyiSttResult({ text: 'မင်္ဂလာပါ ညီ', error: null });
  eq(t.inserted, ['မင်္ဂလာပါ ညီ'], 'transcript inserted into composer');
  eq(t.api.state, 'idle', 'idle after result');
  ok(!t.sttBtn.classes.has('listening'), 'listening indicator off');
  // Error result: honest status, nothing inserted.
  t.api.sttToggle(); t.api.sttToggle();
  win.__nyiSttResult(JSON.stringify({ text: null, error: 'mic denied' }));
  eq(t.inserted, ['မင်္ဂလာပါ ညီ'], 'error inserts nothing');
  eq(t.status.text, 'mic denied', 'error shown honestly');
  // Empty transcript: nothing inserted, owner told.
  t.api.sttToggle(); t.api.sttToggle();
  win.__nyiSttResult({ text: '  ', error: null });
  eq(t.inserted, ['မင်္ဂလာပါ ညီ'], 'empty transcript inserts nothing');
  ok(t.status.text.length > 0 && t.status.text !== 'ready',
     'empty transcript reported');
}

// No bridge, no getUserMedia, no Web Speech: honest unavailable.
{
  const t = build({});
  t.api.sttToggle();
  eq(t.api.state, 'idle', 'unavailable stays idle');
  ok(t.status.text.includes('voice unavailable'), 'unavailable explained');
}

// Busy: refuse.
{
  const t = build({ NyiNative: { startRecording() {}, stopRecording() {} } });
  t.state.busy = true;
  t.api.sttToggle();
  eq(t.api.state, 'idle', 'busy refuses mic');
}

// WAV encoder: 44-byte header, RIFF/WAVE, 16-bit mono sizes.
{
  const t = build({});
  const blob = t.api.sttWavBlob([new Float32Array([0, 0.5, -0.5, 1])], 16000);
  eq(blob.size, 44 + 8, 'wav size = header + pcm');
  eq(blob.type, 'audio/wav', 'wav mime');
}

console.log(failures ? `\n${failures} FAILED` : '\nALL PASS');
process.exit(failures ? 1 : 0);
