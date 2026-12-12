"""R48 team brief sync — GitHub pull + gated memory import.

Run:  sh tests/run.sh -p "test_team_brief_r48.py"
No real network: fetch is injected or urlopen is mocked.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from _harness import bootstrap

bootstrap()

import config  # noqa: E402
from core import judgment, memorygate, team_brief  # noqa: E402

BRIEF = """# Team brief

## Decisions
- [TB-20261212-01] (decision) POS v1.0.58 ကို publish ပြီးပြီ | source: အငယ်မ 2026-12-12
- [TB-20261212-02] (state) Finance v0.4.4 ဖုန်းစမ်းပြီးပြီ | source: KoHtet chat 2026-12-11
## New rules
- [TB-20261212-03] (rule) pack တိုင်း rehearsal အရင် run ရမယ် | source: team rule 2026-12-12
## Corrections
- [TB-20261212-04] (correction) tools က 49 မဟုတ်ဘူး 51 ခု | source: R48 2026-12-12 | supersedes: TB-20261212-02
- [TB-bad] (decision) ပုံစံမှား | source: x
"""
SECRET = "sk-" + "a" * 32
URL = "https://raw.githubusercontent.com/Naythuya22/team-brief/main/team-brief.md"


class TeamBrief(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.env = mock.patch.dict(os.environ, {
            "TEAM_BRIEF_LOG_PATH": str(root / "team-brief-log.json"),
            "TEAM_BRIEF_CONFIG_PATH": str(root / "team-brief-config.json"),
        })
        self.env.start()
        os.environ.pop("TEAM_BRIEF_URL", None)
        for name in ("TEAM_BRIEF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
            os.environ.pop(name, None)
        self._saved = {n: getattr(memorygate, n) for n in (
            "MEMORY_DIR", "ENTRIES_PATH", "EVIDENCE_PATH", "AUDIT_PATH")}
        memorygate.MEMORY_DIR = root / "memory"
        memorygate.ENTRIES_PATH = memorygate.MEMORY_DIR / "entries.json"
        memorygate.EVIDENCE_PATH = root / "evidence.jsonl"
        memorygate.AUDIT_PATH = root / "audit.jsonl"
        self._enabled = config.MEMORY_PROPOSALS_ENABLED
        config.MEMORY_PROPOSALS_ENABLED = True
        self.brief_file = root / "team-brief.md"
        self.brief_file.write_text(BRIEF, encoding="utf-8")

    def tearDown(self):
        config.MEMORY_PROPOSALS_ENABLED = self._enabled
        for n, v in self._saved.items():
            setattr(memorygate, n, v)
        self.env.stop()
        self.tmp.cleanup()

    def _active(self):
        return {e["key"]: e for e in memorygate.list_entries()
                if e["status"] == "active"}

    def test_parse_sections_and_malformed(self):
        items, malformed = team_brief.parse_brief(BRIEF)
        self.assertEqual(len(items), 4)
        self.assertEqual(malformed, 1)
        self.assertEqual(items[0]["section"], "Decisions")
        self.assertEqual(items[3]["type"], "correction")
        self.assertEqual(items[3]["supersedes"], "TB-20261212-02")
        self.assertIsNone(items[0]["supersedes"])

    def test_import_active_owner_entries_and_supersede(self):
        out = team_brief.import_brief(str(self.brief_file))
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["new"], out["malformed"]), (4, 1))
        self.assertEqual(out["superseded_killed"], 1)
        active = self._active()
        self.assertEqual(sorted(active), [
            "tb-20261212-01", "tb-20261212-03", "tb-20261212-04"])
        e = active["tb-20261212-01"]
        self.assertEqual(e["tier"], "owner")
        self.assertEqual(e["source"], "team-brief")
        self.assertIn("[TB-20261212-01]", e["text"])
        killed = [x for x in memorygate.list_entries()
                  if x["key"] == "tb-20261212-02"]
        self.assertEqual(killed[0]["status"], "killed")
        log = json.loads(Path(
            os.environ["TEAM_BRIEF_LOG_PATH"]).read_text())
        self.assertEqual(len(log["items"]), 4)
        self.assertEqual(
            log["items"]["TB-20261212-02"]["status"], "superseded")

    def test_reimport_no_duplicates_then_update(self):
        team_brief.import_brief(str(self.brief_file))
        n = len(memorygate.list_entries())
        out = team_brief.import_brief(str(self.brief_file))
        self.assertEqual((out["new"], out["duplicate"]), (0, 4))
        self.assertEqual(len(memorygate.list_entries()), n)
        changed = BRIEF.replace("publish ပြီးပြီ", "publish ပြီးပြီ အတည်ပြု")
        self.brief_file.write_text(changed, encoding="utf-8")
        out = team_brief.import_brief(str(self.brief_file))
        self.assertEqual((out["updated"], out["duplicate"]), (1, 3))
        self.assertIn("အတည်ပြု",
                      self._active()["tb-20261212-01"]["text"])

    def test_secret_item_refused_and_not_logged(self):
        bad = BRIEF + (f"- [TB-20261212-09] (state) key {SECRET} "
                       "သုံးတယ် | source: x\n")
        self.brief_file.write_text(bad, encoding="utf-8")
        out = team_brief.import_brief(str(self.brief_file))
        self.assertEqual(out["secret_refused"], 1)
        self.assertNotIn("tb-20261212-09", self._active())
        log_text = Path(os.environ["TEAM_BRIEF_LOG_PATH"]).read_text()
        self.assertNotIn(SECRET, log_text)
        self.assertNotIn("TB-20261212-09", log_text)

    def test_missing_file_and_status(self):
        with mock.patch.object(team_brief, "DEFAULT_PATHS",
                               (str(self.root / "nope.md"),)):
            os.environ["TEAM_BRIEF_URL"] = ""
            out = team_brief.sync_brief()
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "missing_file")
        self.assertIn("မတွေ့ဘူး", team_brief.import_summary(out))
        st = team_brief.status()
        self.assertEqual(st["total"], 0)
        self.assertIn("မသွင်းရသေးဘူး", team_brief.status_summary(st))
        team_brief.import_brief(str(self.brief_file))
        st = team_brief.status()
        self.assertEqual(st["total"], 4)
        self.assertEqual(len(st["recent"]), 4)
        self.assertIn("TB-20261212-04", team_brief.status_summary(st))

    def test_manual_sync_fetches_url(self):
        os.environ["TEAM_BRIEF_URL"] = URL
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return BRIEF
        out = team_brief.sync_brief(fetch=fake_fetch)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["source_kind"], "url")
        self.assertEqual(calls, [URL])
        self.assertEqual(out["new"], 4)
        # tool surface (fetch mocked at module level)
        from tools.team_brief_tools import team_brief_sync
        with mock.patch.object(team_brief, "fetch_brief",
                               return_value=BRIEF):
            text = team_brief_sync()
        self.assertIn("ရှိပြီးသား", text)
        self.assertIn("GitHub", text)

    def test_sync_fallback_to_local_file(self):
        os.environ["TEAM_BRIEF_URL"] = URL

        def boom(url):
            raise OSError("no network")
        with mock.patch.object(team_brief, "DEFAULT_PATHS",
                               (str(self.brief_file),)):
            out = team_brief.sync_brief(fetch=boom)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["source_kind"], "file-fallback")
        self.assertEqual(out["new"], 4)
        self.assertIn("local", team_brief.import_summary(out))
        # invalid fetched content also falls back
        with mock.patch.object(team_brief, "DEFAULT_PATHS",
                               (str(self.brief_file),)):
            out = team_brief.sync_brief(fetch=lambda u: "<html>404")
        self.assertEqual(out["source_kind"], "file-fallback")
        self.assertEqual(out["duplicate"], 4)

    def test_fetch_validation_and_token_scope(self):
        with self.assertRaises(ValueError):
            team_brief.fetch_brief("http://example.com/team-brief.md")
        with self.assertRaises(ValueError):
            team_brief.fetch_brief(
                "https://user:pass@raw.githubusercontent.com/x.md")
        seen = {}

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return BRIEF.encode("utf-8")
        class FakeOpener:
            def open(self, req, timeout=None):
                seen["headers"] = dict(req.header_items())
                seen["timeout"] = timeout
                return Resp()
        fake_open = lambda *a, **k: FakeOpener()
        os.environ["TEAM_BRIEF_TOKEN"] = "tok-test-only"
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener", fake_open):
            text = team_brief.fetch_brief(URL)
        self.assertEqual(text, BRIEF)
        self.assertEqual(seen["headers"].get("Authorization"),
                         "Bearer tok-test-only")
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener", fake_open):
            team_brief.fetch_brief("https://example.com/team-brief.md")
        self.assertNotIn("Authorization", seen["headers"])

    def test_redirect_strips_auth_cross_host(self):
        handler = team_brief._SafeRedirect()
        req = team_brief.urllib.request.Request(
            URL, headers={"Authorization": "Bearer tok-test-only"})
        new = handler.redirect_request(
            req, None, 302, "Found", {},
            "https://example.com/team-brief.md")
        self.assertIsNone(new.get_header("Authorization"))
        with self.assertRaises(ValueError):
            handler.redirect_request(
                req, None, 302, "Found", {},
                "http://raw.githubusercontent.com/team-brief.md")

    def test_correction_before_old_item_same_brief(self):
        brief = ("## Corrections\n"
                 "- [TB-20261212-04] (correction) အမှန် | source: x "
                 "| supersedes: TB-20261212-02\n"
                 "## Project states\n"
                 "- [TB-20261212-02] (state) အဟောင်း | source: x\n")
        self.brief_file.write_text(brief, encoding="utf-8")
        out = team_brief.import_brief(str(self.brief_file))
        self.assertEqual(out["superseded_killed"], 1)
        self.assertEqual(sorted(self._active()), ["tb-20261212-04"])

    def test_auto_pull_once_per_day_and_placeholder_gate(self):
        calls = []
        # placeholder default: no explicit URL -> never fetches
        out = team_brief.auto_sync(
            today=date(2026, 12, 12),
            fetch=lambda u: calls.append(u) or BRIEF)
        self.assertIsNone(out)
        self.assertEqual(calls, [])
        # explicit URL: pulls once, then gated same day
        os.environ["TEAM_BRIEF_URL"] = URL
        out = team_brief.auto_sync(
            today=date(2026, 12, 12),
            fetch=lambda u: calls.append(u) or BRIEF)
        self.assertTrue(out["ok"], out)
        self.assertEqual(len(calls), 1)
        out = team_brief.auto_sync(
            today=date(2026, 12, 12),
            fetch=lambda u: calls.append(u) or BRIEF)
        self.assertIsNone(out)
        self.assertEqual(len(calls), 1)
        self.assertFalse(team_brief.maybe_auto_sync_async())

    def test_auto_failure_silent_and_gated(self):
        os.environ["TEAM_BRIEF_URL"] = URL
        with mock.patch.object(team_brief, "DEFAULT_PATHS",
                               (str(self.root / "nope.md"),)):
            out = team_brief.auto_sync(
                today=date(2026, 12, 12),
                fetch=lambda u: (_ for _ in ()).throw(
                    OSError("offline")))
        self.assertIsNotNone(out)
        self.assertFalse(out["ok"])   # silent: no exception, wake safe
        with mock.patch.object(team_brief, "DEFAULT_PATHS",
                               (str(self.root / "nope.md"),)):
            again = team_brief.auto_sync(
                today=date(2026, 12, 12), fetch=lambda u: BRIEF)
        self.assertIsNone(again)      # attempt counts for the day

    def test_config_file_url(self):
        Path(os.environ["TEAM_BRIEF_CONFIG_PATH"]).write_text(
            json.dumps({"url": URL}), encoding="utf-8")
        self.assertEqual(team_brief.resolved_url(), URL)
        out = team_brief.auto_sync(today=date(2026, 12, 12),
                                   fetch=lambda u: BRIEF)
        self.assertTrue(out["ok"], out)

    def test_tools_registered_51_and_tiers(self):
        from tools import ALL_TOOLS
        names = [t.__name__ for t in ALL_TOOLS]
        self.assertEqual(len(names), 51)
        self.assertIn("team_brief_sync", names)
        self.assertIn("team_brief_status", names)
        self.assertEqual(judgment.tier("team_brief_sync"), "write")
        self.assertEqual(judgment.tier("team_brief_status"), "read")
        self.assertEqual(config.VERSION, "1.46.0")


if __name__ == "__main__":
    unittest.main()
