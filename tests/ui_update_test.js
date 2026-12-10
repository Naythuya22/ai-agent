// Headless test for the Release 38 update-in-menu drawer section.
//   node tests/ui_update_test.js [path/to/index.html]
// The Launcher overlay update button covered the chat, so update moved
// into the ☰ drawer: version line, check button, notes area, install
// button. The native bridge (window.NyiNative) does the real work and
// reports back through window.__nyiUpdateInfo; in a plain browser the
// buttons must say so honestly instead of pretending.
'use strict';
const fs = require('fs');

const html = fs.readFileSync(process.argv[2] || 'web/index.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const main = scripts.find(s => s.includes('__nyiUpdateInfo'));
if (!main) { console.error('FAIL: script with __nyiUpdateInfo not found'); process.exit(1); }

let failures = 0;
function eq(got, want, msg) {
  const g = JSON.stringify(got), w = JSON.stringify(want);
  if (g !== w) { failures++; console.error(`FAIL ${msg}\n  got  ${g}\n  want ${w}`); }
  else console.log(`ok   ${msg}`);
}
function ok(c, m) { if (!c) { failures++; console.error('FAIL ' + m); } else console.log('ok   ' + m); }

// ── Markup: the section sits in the drawer, Settings before Commands ──
{
  const drawer = html.slice(html.indexOf('<div id="drawer"'));
  const iSettings = drawer.indexOf('id="settings-btn"');
  const iUpdate = drawer.indexOf('<h3>Update</h3>');
  const iCommands = drawer.indexOf('id="cmd-toggle"');
  ok(iSettings >= 0 && iUpdate > iSettings && iCommands > iUpdate,
     'Update section is after Settings and before Commands');
  ok(drawer.includes('id="update-version"'), 'version line exists');
  ok(drawer.includes('id="update-check-btn"'), 'check button exists');
  ok(drawer.includes('Update စစ်မည်'), 'check button label is Burmese');
  const notesTag = drawer.match(/<div id="update-notes"[^>]*>/);
  ok(!!notesTag && notesTag[0].includes('display:none'), 'notes area starts hidden');
  const installTag = drawer.match(/<button[^>]*id="update-install-btn"[^>]*>/);
  ok(!!installTag && installTag[0].includes('display:none'),
     'install button starts hidden');
  ok(!!installTag && installTag[0].includes('class="cmd"'),
     'install button uses the drawer .cmd style');
  // The generic .cmd handler closes the drawer and runs a chat command;
  // the update buttons must be exempt or checking would close the menu.
  ok(main.includes("c==='update-check'||c==='update-install'"),
     '.cmd handler exempts the update buttons');
  // Notes come from the network: textContent only, never innerHTML.
  const block = main.slice(main.indexOf('// ── Update in menu'),
                           main.indexOf('// ── end update-in-menu'));
  ok(block.length > 0 && !block.includes('innerHTML'),
     'update block never touches innerHTML (XSS)');
}

// ── Behaviour: eval the update block against fake elements ────────────
const iStart = main.indexOf('// ── Update in menu');
const iEnd = main.indexOf('// ── end update-in-menu');
if (iStart < 0 || iEnd < 0) { console.error('FAIL: update block bounds'); process.exit(1); }
const impl = main.slice(iStart, iEnd);

function el() {
  return {
    textContent: '', innerHTML: '', style: {}, listeners: {},
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
  };
}
function build(windowStub) {
  const els = {
    'update-version': el(), 'update-notes': el(),
    'update-check-btn': el(), 'update-install-btn': el(),
  };
  els['update-notes'].style.display = 'none';
  els['update-install-btn'].style.display = 'none';
  const menuBtn = el();
  const documentStub = { getElementById: (id) => els[id] || el() };
  new Function('document', 'window', 'menuBtn', impl)(
    documentStub, windowStub, menuBtn);
  return { els, menuBtn, window: windowStub };
}

// No bridge (plain browser): honest message, nothing pretends to check.
{
  const t = build({});
  eq(typeof t.window.__nyiUpdateInfo, 'function', '__nyiUpdateInfo is installed');
  t.els['update-check-btn'].listeners.click();
  ok(t.els['update-notes'].textContent.includes('browser'),
     'no bridge → honest browser-mode message');
  eq(t.els['update-notes'].style.display, '', 'message area becomes visible');
  t.els['update-install-btn'].listeners.click();
  ok(t.els['update-notes'].textContent.includes('browser'),
     'install without bridge → same honest message');
}

// Bridge present: check shows progress and calls through; current
// version is shown on drawer open.
{
  let checked = 0, installed = 0;
  const t = build({ NyiNative: {
    checkUpdate() { checked++; },
    installUpdate() { installed++; },
    currentVersion() { return '1.35.0'; },
  } });
  eq(t.els['update-version'].textContent, 'လက်ရှိ version 1.35.0',
     'currentVersion() shown at load');
  t.menuBtn.listeners.click();
  eq(t.els['update-version'].textContent, 'လက်ရှိ version 1.35.0',
     'drawer open refreshes the version line');
  t.els['update-check-btn'].listeners.click();
  eq(checked, 1, 'check button calls NyiNative.checkUpdate');
  eq(t.els['update-notes'].textContent, 'စစ်နေပါတယ်...',
     'checking state is shown while waiting');
  t.els['update-install-btn'].listeners.click();
  eq(installed, 1, 'install button calls NyiNative.installUpdate');
}

// currentVersion as a plain string is accepted too.
{
  const t = build({ NyiNative: { currentVersion: '1.35.0' } });
  eq(t.els['update-version'].textContent, 'လက်ရှိ version 1.35.0',
     'string currentVersion shown');
}

// __nyiUpdateInfo: update available (object form) — versions, notes as
// plain text even when they contain markup, install button appears.
{
  const t = build({});
  t.window.__nyiUpdateInfo({
    current: '1.35.0', latest: '1.36.0', available: true,
    notes: 'အသစ် <script>alert(1)</script> ပါပါတယ်',
  });
  ok(t.els['update-version'].textContent.includes('1.35.0') &&
     t.els['update-version'].textContent.includes('1.36.0'),
     'current and latest versions rendered');
  eq(t.els['update-notes'].textContent, 'အသစ် <script>alert(1)</script> ပါပါတယ်',
     'notes rendered verbatim as text');
  eq(t.els['update-notes'].innerHTML, '', 'notes never become HTML');
  eq(t.els['update-install-btn'].style.display, '',
     'install button shown when update available');
}

// JSON-string form (some bridges can only pass strings), up to date:
// no install button, latest-version message.
{
  const t = build({});
  t.window.__nyiUpdateInfo(JSON.stringify(
    { current: '1.35.0', latest: '1.35.0', available: false }));
  eq(t.els['update-install-btn'].style.display, 'none',
     'install button stays hidden when up to date');
  eq(t.els['update-notes'].textContent, 'နောက်ဆုံး version သုံးနေပါတယ်။',
     'up-to-date message shown');
}

// No available flag: dotted-version compare decides (1.35.10 > 1.35.9,
// not a string compare).
{
  const t = build({});
  t.window.__nyiUpdateInfo({ current: '1.35.9', latest: '1.35.10' });
  eq(t.els['update-install-btn'].style.display, '',
     'version compare is numeric per dotted part');
  t.window.__nyiUpdateInfo({ current: 'v1.36.0', latest: '1.35.0' });
  eq(t.els['update-install-btn'].style.display, 'none',
     'older latest does not offer install');
}

// Garbage input must not throw or blank the drawer.
{
  const t = build({});
  t.window.__nyiUpdateInfo('not json');
  t.window.__nyiUpdateInfo(null);
  t.window.__nyiUpdateInfo(42);
  ok(true, 'garbage info ignored without throwing');
}

console.log(failures ? `\n${failures} FAILED` : '\nALL PASS');
process.exit(failures ? 1 : 0);
