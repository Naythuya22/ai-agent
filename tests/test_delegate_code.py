"""Contractor lane tests: delegate_code / delegate_apply / delegate_discard.

The proot/opencode subprocess seam (core.code_stream.run_opencode) is
faked throughout — no real proot or opencode is needed. The fake child
edits the staging copy it is handed, exactly the contract the real one
has, and answers with one JSON text event carrying its summary.

Run:  sh tests/run.sh -p "test_delegate_code.py"
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _harness import bootstrap

bootstrap()

from core import code_backends, code_stream, opencode as oc  # noqa: E402
from core import projects as ps  # noqa: E402
from tools import delegate_code as dc  # noqa: E402

BRIEF = "SECRETBRIEF add a greeting helper"


def _text_event(text: str) -> str:
    return json.dumps({"type": "text", "part": {"text": text}})


def _fake_ok(cmd, workdir, env, timeout=None):
    """A child that does the work: modify, add, delete; exit 0."""
    stage = Path(workdir)
    (stage / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (stage / "new.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    (stage / "old.py").unlink()
    return 0, [_text_event("changed app.py, added new.py, removed old.py")]


def _fake_noop(cmd, workdir, env, timeout=None):
    return 0, [_text_event("nothing to do")]


def _fake_exit1(cmd, workdir, env, timeout=None):
    return 1, [_text_event("blew up")]


def _fake_raise(cmd, workdir, env, timeout=None):
    raise code_stream.OpencodeError("opencode timed out after 900s")


class _Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="delegate-test-"))
        self.stage_root = self.root / "staging"
        self.audit_file = self.root / "delegate-audit.jsonl"
        self._patches = [
            patch.object(dc, "_STAGING_ROOT", str(self.stage_root)),
            patch.object(dc, "_AUDIT_PATH", str(self.audit_file)),
            patch.object(code_backends, "installed", return_value=True),
        ]
        for p in self._patches:
            p.start()
        # A private project store (the tests/test_file.py pattern): the
        # shared store's active project steers the file tools' jail for
        # every later suite, so it must be restored untouched.
        self._saved_store = ps.PROJECTS_FILE
        ps.PROJECTS_FILE = self.root / "code_projects.json"
        self.addCleanup(setattr, ps, "PROJECTS_FILE", self._saved_store)
        self.live = self.root / "proj"
        self.live.mkdir()
        (self.live / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        (self.live / "old.py").write_text("OLD = True\n", encoding="utf-8")
        self.proj = ps.add("demo", str(self.live))

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()

    def _add_passing_tests(self):
        tdir = self.live / "tests"
        tdir.mkdir(exist_ok=True)
        (tdir / "run.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    def _delegate(self, fake=_fake_ok, **kw):
        with patch.object(code_stream, "run_opencode", fake):
            return dc.delegate_code("demo", BRIEF, **kw)

    def _area_id(self, result: str) -> str:
        for line in result.splitlines():
            if "Delegation area:" in line:
                return line.rsplit(" ", 1)[-1].strip()
        self.fail(f"no area id in result:\n{result}")


class TestPreconditions(_Base):
    def test_not_installed_is_honest(self):
        with patch.object(code_backends, "installed", return_value=False):
            out = dc.delegate_code("demo", BRIEF)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("opencode is not installed", out)
        self.assertIn("npm install -g", out)  # the INSTALL_HINT, verbatim

    def test_unknown_project_lists_registered(self):
        out = dc.delegate_code("nope", BRIEF)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("demo", out)

    def test_empty_brief_refused(self):
        self.assertTrue(dc.delegate_code("demo", "  ").startswith("Error:"))

    def test_invalid_model_refused(self):
        out = dc.delegate_code("demo", BRIEF, model="--evil")
        self.assertIn("invalid model reference", out)


class TestStaging(_Base):
    def test_copy_meta_and_exclusions(self):
        (self.live / "__pycache__").mkdir()
        (self.live / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"x")
        (self.live / ".git").mkdir()
        (self.live / ".git" / "HEAD").write_text("ref: x\n", encoding="utf-8")
        nm = self.live / "node_modules" / "pkg"
        nm.mkdir(parents=True)
        (nm / "index.js").write_text("x", encoding="utf-8")

        out = self._delegate(fake=_fake_noop)
        area = self._area_id(out)
        stage = self.stage_root / area
        self.assertTrue((stage / "app.py").is_file())
        self.assertFalse((stage / "__pycache__").exists())
        self.assertFalse((stage / ".git").exists())
        self.assertFalse((stage / "node_modules").exists())
        self.assertIn("(no files changed)", out)

        meta = json.loads((self.stage_root / f"{area}.meta.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(meta["project"], "demo")
        self.assertEqual(meta["model"], oc.MODEL_REF)
        self.assertEqual(meta["brief_sha256"],
                         hashlib.sha256(BRIEF.encode()).hexdigest())
        self.assertNotIn(BRIEF, json.dumps(meta))
        # No tests/ in this project: no_test_command outranks not_run —
        # it is the permanent blocker for this area.
        self.assertEqual(meta["test"]["state"], "no_test_command")

    def test_child_prompt_is_a_self_contained_pack(self):
        self._add_passing_tests()
        seen = {}

        def capture(cmd, workdir, env, timeout=None):
            seen["cmd"] = cmd
            seen["workdir"] = str(workdir)
            return 0, [_text_event("ok")]

        with patch.object(code_stream, "run_opencode", capture):
            dc.delegate_code("demo", BRIEF)
        script = seen["cmd"][-1]
        self.assertIn(BRIEF, script)
        self.assertIn("Work ONLY inside this directory", script)
        self.assertIn("sh tests/run.sh", script)
        self.assertIn(seen["workdir"], script)


def _copy_failing(*bad_names):
    """A shutil.copy stand-in that refuses the named files the way the
    sdcard filesystem refused the owner's junk-named scratch file:
    a plain OSError per file, which copytree aggregates into one
    shutil.Error. Everything else delegates to the real copy."""
    real_copy = shutil.copy

    def fake(src, dst, *a, **kw):
        if Path(src).name in bad_names:
            raise OSError("[Errno 1] Operation not permitted")
        return real_copy(src, dst, *a, **kw)

    return fake


class TestTolerantCopy(_Base):
    BAD = "ll|pip install.sh"

    def _live_with_bad_file(self):
        (self.live / self.BAD).write_text("junk\n", encoding="utf-8")

    def test_uncopyable_file_is_skipped_recorded_and_named(self):
        self._live_with_bad_file()
        self._add_passing_tests()
        with patch.object(shutil, "copy", _copy_failing(self.BAD)):
            out = self._delegate(fake=_fake_noop)
        self.assertFalse(out.startswith("Error:"), out)
        self.assertIn("staging note:", out)
        self.assertIn(self.BAD, out)
        area = self._area_id(out)
        stage = self.stage_root / area
        self.assertTrue((stage / "app.py").is_file())
        self.assertFalse((stage / self.BAD).exists())
        meta = json.loads((self.stage_root / f"{area}.meta.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(meta["stage_skipped"], [self.BAD])
        # The skipped file is missing from staging, but it is NOT a
        # deletion: the change set must not list it, and the live
        # original stays untouched.
        self.assertNotIn(self.BAD, [c["path"] for c in meta["changes"]])
        self.assertTrue((self.live / self.BAD).is_file())

    def test_skipped_list_is_bounded(self):
        names = [f"bad{i:02d}|x.sh" for i in range(dc.STAGE_SKIPPED_CAP + 5)]
        for name in names:
            (self.live / name).write_text("junk\n", encoding="utf-8")
        with patch.object(shutil, "copy", _copy_failing(*names)):
            out = self._delegate(fake=_fake_noop)
        self.assertFalse(out.startswith("Error:"), out)
        self.assertIn(f"{len(names)} file(s) could not be copied", out)
        meta = json.loads((self.stage_root
                           / f"{self._area_id(out)}.meta.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(len(meta["stage_skipped"]), dc.STAGE_SKIPPED_CAP)
        self.assertIn(f"+{len(names) - dc.STAGE_SKIPPED_CAP} more", out)

    def test_total_copy_failure_still_errors(self):
        def fail_all(src, dst, *a, **kw):
            raise OSError("[Errno 1] Operation not permitted")

        with patch.object(shutil, "copy", fail_all):
            out = self._delegate(fake=_fake_noop)
        self.assertTrue(out.startswith("Error:"), out)
        self.assertIn("could not stage a copy of the project", out)
        # Nothing staged, nothing kept: no area dir, no meta.
        self.assertEqual(list(self.stage_root.glob("delegate-*")), [])


class TestStagingRoot(unittest.TestCase):
    def test_default_root_is_the_home_data_dir(self):
        fake_home = Path(tempfile.mkdtemp(prefix="delegate-home-"))
        with patch.object(dc, "_STAGING_ROOT", None), \
                patch.dict(os.environ, {"HOME": str(fake_home)}):
            self.assertEqual(dc._staging_root(),
                             fake_home / ".ai-agent" / "delegate-staging")
            self.assertEqual(dc._backup_dir("delegate-20260101-000000-abc123"),
                             fake_home / ".ai-agent" / "delegate-staging"
                             / "backups" / "delegate-20260101-000000-abc123")


class TestEnvTokenRule(_Base):
    def _captured_env(self, **kw):
        seen = {}

        def capture(cmd, workdir, env, timeout=None):
            seen.update(env)
            return 0, [_text_event("ok")]

        with patch.object(oc, "configured_token", return_value="sekret"), \
                patch.dict(os.environ, {"LD_PRELOAD": "/evil.so"}), \
                patch.object(code_stream, "run_opencode", capture):
            dc.delegate_code("demo", BRIEF, **kw)
        return seen

    def test_native_model_gets_no_token(self):
        env = self._captured_env()
        self.assertNotIn("AI_AGENT_TOKEN", env)
        self.assertNotIn("LD_PRELOAD", env)

    def test_bridge_model_gets_the_token(self):
        env = self._captured_env(model="bridge/mimo-v2.6-flash-free")
        self.assertEqual(env.get("AI_AGENT_TOKEN"), "sekret")
        self.assertNotIn("LD_PRELOAD", env)


class TestEvidence(_Base):
    def test_change_set_diff_and_pass(self):
        self._add_passing_tests()
        out = self._delegate()
        self.assertIn("staging tests: PASS", out)
        self.assertIn("M  app.py (+1/-1)", out)
        self.assertIn("A  new.py (+3/-0)", out)
        self.assertIn("D  old.py (+0/-1)", out)
        self.assertIn("changed app.py, added new.py", out)  # child summary
        self.assertIn("-VALUE = 1", out)
        self.assertIn("+VALUE = 2", out)
        meta = json.loads((self.stage_root
                           / f"{self._area_id(out)}.meta.json")
                          .read_text(encoding="utf-8"))
        self.assertEqual(meta["test"]["state"], "pass")
        self.assertEqual(meta["run"]["exit"], 0)
        self.assertEqual(len(meta["changes"]), 3)

    def test_diff_is_capped_and_says_so(self):
        self._add_passing_tests()

        def big(cmd, workdir, env, timeout=None):
            (Path(workdir) / "big.py").write_text(
                "".join(f"line {i} {'x' * 30}\n" for i in range(400)),
                encoding="utf-8")
            return 0, [_text_event("big")]

        out = self._delegate(fake=big)
        self.assertIn(f"diff truncated at {dc.DIFF_CAP} chars", out)
        self.assertLess(len(out), dc.DIFF_CAP + 4000)

    def test_failing_tests_record_fail(self):
        tdir = self.live / "tests"
        tdir.mkdir()
        (tdir / "run.sh").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        out = self._delegate()
        self.assertIn("staging tests: FAIL", out)
        area = self._area_id(out)
        refused = dc.delegate_apply(area)
        self.assertTrue(refused.startswith("Error:"))
        self.assertIn("FAILED", refused)

    def test_no_test_command_can_never_apply(self):
        out = self._delegate()
        self.assertIn("staging tests: NOT RUN (no test command known)", out)
        self.assertIn("can never be applied through delegate_apply", out)
        area = self._area_id(out)
        refused = dc.delegate_apply(area)
        self.assertTrue(refused.startswith("Error:"))
        self.assertIn("no test command", refused)

    def test_run_failure_is_honest(self):
        self._add_passing_tests()  # so the refusal reason is the dead run
        out = self._delegate(fake=_fake_raise)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("timed out", out)
        area = self._area_id(out)
        refused = dc.delegate_apply(area)
        self.assertIn("never run", refused)

    def test_child_nonzero_exit_is_flagged(self):
        out = self._delegate(fake=_fake_exit1)
        self.assertIn("exited with code 1", out)


class TestEvidenceBlock(_Base):
    """Release 34.2: the fixed evidence block — labelled lines in a
    fixed order, so the numbers reach the owner exactly whatever
    model is managing (the laptop agent's evidence display is the
    model). The diff still follows the block."""

    def _counted_tests(self, n=7):
        tdir = self.live / "tests"
        tdir.mkdir(exist_ok=True)
        (tdir / "run.sh").write_text(
            f"#!/bin/sh\necho 'Ran {n} tests in 0.001s'\necho OK\nexit 0\n",
            encoding="utf-8")

    def _meta(self, out):
        return json.loads((self.stage_root
                           / f"{self._area_id(out)}.meta.json")
                          .read_text(encoding="utf-8"))

    def test_delegate_block_lines_in_order(self):
        self._counted_tests()
        out = self._delegate()
        lines = out.splitlines()
        self.assertEqual(lines[0], f"Delegation area: {self._area_id(out)}")
        self.assertTrue(lines[1].startswith("project: demo   model: "))
        self.assertRegex(lines[2],
                         r"^child exit: 0   run duration: \d+\.\ds$")
        self.assertRegex(lines[3],
                         r"^staging tests: PASS \(7 tests, \d+\.\ds\)$")
        self.assertEqual(lines[4], "stage skipped: none")
        self.assertEqual(lines[5], "changed: 3 file(s)")
        self.assertIn("+VALUE = 2", out)  # the diff follows the block
        meta = self._meta(out)
        self.assertEqual(meta["test"]["count"], 7)
        self.assertIsInstance(meta["test"]["duration_s"], float)

    def test_count_omitted_when_output_has_no_ran_line(self):
        self._add_passing_tests()  # run.sh only exits 0 — no count line
        out = self._delegate()
        line = [ln for ln in out.splitlines()
                if ln.startswith("staging tests:")][0]
        self.assertRegex(line, r"^staging tests: PASS \(\d+\.\ds\)$")
        self.assertIsNone(self._meta(out)["test"]["count"])

    def test_run_failure_still_prints_the_block(self):
        self._add_passing_tests()
        out = self._delegate(fake=_fake_raise)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("child exit: None", out)
        self.assertIn("staging tests: NOT RUN", out)
        self.assertIn("changed: 0 file(s)", out)

    def test_apply_block_lines(self):
        self._add_passing_tests()
        area = self._area_id(self._delegate())
        out = dc.delegate_apply(area)
        lines = out.splitlines()
        self.assertEqual(lines[0], f"Applied area: {area}   project: demo")
        self.assertEqual(lines[1], "files: app.py, new.py, old.py")
        self.assertRegex(lines[2], r"^live tests: PASS \(\d+\.\ds\)$")
        self.assertTrue(lines[3].startswith("backup: "))
        self.assertIn(str(self.stage_root / "backups" / area), lines[3])

    def test_guidance_sentence_in_agent_system(self):
        from modes.agent import AGENT_SYSTEM
        self.assertIn("evidence block's numbers exactly", AGENT_SYSTEM)
        self.assertIn("never round, drop or paraphrase them", AGENT_SYSTEM)


class TestTestEnvTmpdir(_Base):
    """R34.3: _test_env must carry TMPDIR. tests/run.sh builds its temp
    HOME under ${TMPDIR:-/tmp}; on Android /tmp is not writable, so a
    scrubbed env without TMPDIR killed every lane test run in 0.0s
    (device-proven 2026-12-09). Hermetic: os.environ is saved/restored
    by patch.dict in every test."""

    def test_tmpdir_passed_through_verbatim(self):
        with patch.dict(os.environ, {"TMPDIR": "/sentinel/tmpdir"}):
            self.assertEqual(dc._test_env()["TMPDIR"], "/sentinel/tmpdir")

    def test_tmpdir_defaults_home_based_never_tmp(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TMPDIR", None)
            value = dc._test_env()["TMPDIR"]
        self.assertEqual(value, str(Path.home() / ".ai-agent" / "tmp"))
        self.assertNotEqual(value, "/tmp")

    def test_run_sh_tmpdir_pattern_passes_through_lane(self):
        # A stub project whose run.sh mimics the real one's
        # ${TMPDIR:-/tmp} temp-HOME pattern: it fails outright when
        # TMPDIR is unset or "/tmp". With TMPDIR absent from the
        # server env, the lane's home-based default must carry the
        # staging test run to PASS evidence.
        tdir = self.live / "tests"
        tdir.mkdir(exist_ok=True)
        (tdir / "run.sh").write_text(
            "#!/bin/sh\n"
            'if [ -z "$TMPDIR" ] || [ "$TMPDIR" = "/tmp" ]; then\n'
            '  echo "TMPDIR unusable: [$TMPDIR]"\n  exit 1\nfi\n'
            'mkdir -p "$TMPDIR/ai-agent-test-home.$$" || exit 1\n'
            "exit 0\n",
            encoding="utf-8")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TMPDIR", None)
            out = self._delegate(_fake_ok)
        self.assertIn("staging tests: PASS", out)


class TestResolveActiveFallback(_Base):
    """R34.4: an empty project argument resolves the store's active
    project (the owner's Code-mode selection), so a mission need not
    name the project or paste its full path. The private store's
    first added project (demo) is active by construction."""

    def test_empty_arg_resolves_the_active_project(self):
        proj, err = dc._resolve_project("")
        self.assertEqual(err, "")
        self.assertIsNotNone(proj)
        self.assertEqual(proj["id"], self.proj["id"])

    def test_blank_arg_resolves_the_active_project(self):
        proj, err = dc._resolve_project("   ")
        self.assertEqual(err, "")
        self.assertIsNotNone(proj)
        self.assertEqual(proj["id"], self.proj["id"])

    def test_empty_arg_without_active_is_an_honest_error(self):
        data = ps.load()
        data["active"] = None
        ps._save(data)
        proj, err = dc._resolve_project("")
        self.assertIsNone(proj)
        self.assertIn("no project given", err)
        self.assertIn("no active project is set", err)

    def test_explicit_arg_still_wins_over_the_active_project(self):
        other_live = self.root / "proj2"
        other_live.mkdir()
        (other_live / "app.py").write_text("X = 1\n", encoding="utf-8")
        other = ps.add("other", str(other_live))
        # add() does not steal the active slot once one is set.
        self.assertEqual(ps.get_active()["id"], self.proj["id"])
        proj, err = dc._resolve_project("other")
        self.assertEqual(err, "")
        self.assertIsNotNone(proj)
        self.assertEqual(proj["id"], other["id"])

    def test_delegate_with_empty_project_uses_the_active_project(self):
        self._add_passing_tests()
        with patch.object(code_stream, "run_opencode", _fake_ok):
            out = dc.delegate_code("", BRIEF)
        self.assertIn("project: demo", out)

    def test_guidance_line_exists_in_agent_system(self):
        from modes.agent import AGENT_SYSTEM
        self.assertIn("without a", AGENT_SYSTEM)
        self.assertIn("it uses the active project", AGENT_SYSTEM)


class TestApply(_Base):
    def _staged_pass(self) -> str:
        self._add_passing_tests()
        return self._area_id(self._delegate())

    def test_apply_success_with_backup(self):
        area = self._staged_pass()
        out = dc.delegate_apply(area)
        self.assertIn("Applied", out)
        self.assertIn("live tests: PASS", out)
        self.assertEqual((self.live / "app.py").read_text(), "VALUE = 2\n")
        self.assertTrue((self.live / "new.py").is_file())
        self.assertFalse((self.live / "old.py").exists())
        backup = self.stage_root / "backups" / area
        self.assertEqual((backup / "app.py").read_text(), "VALUE = 1\n")
        self.assertEqual((backup / "old.py").read_text(), "OLD = True\n")
        manifest = json.loads((backup / "manifest.json").read_text())
        self.assertEqual(manifest["added"], ["new.py"])
        self.assertIn("app.py", manifest["touched"])
        self.assertIn("old.py", manifest["touched"])
        self.assertFalse((self.stage_root / area).exists())
        self.assertFalse((self.stage_root / f"{area}.meta.json").exists())

    def test_post_apply_failure_rolls_back(self):
        area = self._staged_pass()
        # The staging run already happened (real runner, PASS). Fake only
        # the apply's live-tree run and make it fail.
        with patch.object(dc, "_run_tests",
                          return_value=(False, "live boom", 0.5, None)):
            out = dc.delegate_apply(area)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("rolled back", out)
        self.assertIn("FAILED (0.5s)", out)  # the live-test duration rides along
        self.assertEqual((self.live / "app.py").read_text(), "VALUE = 1\n")
        self.assertFalse((self.live / "new.py").exists())
        self.assertEqual((self.live / "old.py").read_text(), "OLD = True\n")
        self.assertTrue((self.stage_root / area).is_dir())  # kept

    def test_unknown_and_malformed_areas_refused(self):
        for bad in ("delegate-19990101-000000-abcdef", "bogus", "../x", ""):
            self.assertTrue(dc.delegate_apply(bad).startswith("Error:"), bad)
            self.assertTrue(dc.delegate_discard(bad).startswith("Error:"), bad)

    def test_traversal_in_change_set_refused(self):
        area = "delegate-20261209-120000-abc123"
        stage = self.stage_root / area
        stage.mkdir(parents=True)
        meta = {
            "area": area, "project": "demo", "workdir": str(self.live),
            "model": oc.MODEL_REF, "test_command": ["sh", "tests/run.sh"],
            "test": {"state": "pass", "tail": ""},
            "changes": [{"path": "../evil.py", "op": "modified",
                         "binary": False, "added_lines": 1,
                         "removed_lines": 0}],
        }
        (self.stage_root / f"{area}.meta.json").write_text(
            json.dumps(meta), encoding="utf-8")
        out = dc.delegate_apply(area)
        self.assertTrue(out.startswith("Error:"))
        self.assertIn("unsafe path", out)
        self.assertFalse((self.root / "evil.py").exists())
        self.assertEqual((self.live / "app.py").read_text(), "VALUE = 1\n")


class TestDiscard(_Base):
    def test_discard_removes_area_and_leaves_live_alone(self):
        area = self._area_id(self._delegate(fake=_fake_noop))
        out = dc.delegate_discard(area)
        self.assertIn("Discarded", out)
        self.assertFalse((self.stage_root / area).exists())
        self.assertFalse((self.stage_root / f"{area}.meta.json").exists())
        self.assertEqual((self.live / "app.py").read_text(), "VALUE = 1\n")


class TestAudit(_Base):
    def test_audit_records_counts_never_the_brief(self):
        self._add_passing_tests()
        self._delegate()
        text = self.audit_file.read_text(encoding="utf-8")
        self.assertNotIn("SECRETBRIEF", text)
        self.assertNotIn("changed app.py", text)  # no child output either
        records = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        events = [r["event"] for r in records]
        self.assertEqual(events, ["start", "finish"])
        finish = records[-1]
        self.assertEqual(finish["project"], "demo")
        self.assertEqual(finish["model"], oc.MODEL_REF)
        self.assertEqual(finish["exit"], 0)
        self.assertEqual(finish["changed"], 3)
        self.assertIn("duration_s", finish)


class TestRegistration(unittest.TestCase):
    def test_tools_registered_and_guidance_present(self):
        from tools import ALL_TOOLS
        names = [fn.__name__ for fn in ALL_TOOLS]
        for name in ("delegate_code", "delegate_apply", "delegate_discard"):
            self.assertIn(name, names)
        from modes.agent import AGENT_SYSTEM
        self.assertIn("delegate_code", AGENT_SYSTEM)
        self.assertIn("PREFER delegate_code", AGENT_SYSTEM)
        from core.agent_backend import SERIAL_ONLY_TOOLS
        self.assertIn("delegate_code", SERIAL_ONLY_TOOLS)
        self.assertIn("delegate_apply", SERIAL_ONLY_TOOLS)


if __name__ == "__main__":
    unittest.main()
