"""Manager→OpenCode contractor lane: delegate real coding work to a child.

The pattern mirrors how the owner works with the assistant: the manager
(this agent) writes a self-contained brief, a child (OpenCode, running
inside the proot Ubuntu) does the coding in an ISOLATED staged copy of a
registered project, and the manager only lands the work after machine
evidence says it is good — the project's own tests run inside the staging
copy, and the change set + a bounded diff come back with the result.

Three tools:

  delegate_code(project, brief, model="")
      Stage a copy, run the child, run the tests, return the evidence.
  delegate_apply(area_id)
      Land a staged area whose recorded test evidence is PASS. Backs up
      every live file it touches first; re-runs the tests on the live
      tree and rolls back automatically when they fail.
  delegate_discard(area_id)
      Throw a staged area away.

Code mode is a different lane and is not touched here: its `--auto`
direct-in-live behaviour is the owner's own driving mode. This lane
reuses Code mode's plumbing (core.opencode.build_command / .env and
core.code_stream.run_opencode) rather than growing a second proot path.

Safety shape:
  - the child only ever works in the staging copy, never the live tree;
  - native Zen models never receive the app token (AI_AGENT_TOKEN) — only
    a bridge/ model, whose provider is this app's own /v1, gets it;
  - apply is machine-gated on recorded PASS test evidence, verifies every
    path stays inside the project root, and is fully backed up;
  - an append-only audit (delegate-audit.jsonl, core.skillgate style)
    records project/model/exit/duration/changed-count — never the brief
    text and never the child's output.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from core import code_backends
from core import code_stream
from core import opencode as oc
from core import projects as projects_store
from core.log import get_logger
from core.store_paths import shared_store_dir
from tools._fs_guard import is_safe_path

log = get_logger("tools.delegate_code")

# The child runs across the proot boundary on a phone: slow. 900s is the
# whole-run ceiling; code_stream.run_opencode enforces it (subprocess.run
# kills the child on expiry, so a timed-out run leaves no orphan).
RUN_TIMEOUT = 900
# A project's own suite gets its own, smaller ceiling.
TEST_TIMEOUT = 600
# Evidence bounds: the manager reads these, so they are capped and the
# caps are named in the output rather than silently cutting.
DIFF_CAP = 6000
SUMMARY_CAP = 2000
TEST_TAIL_CAP = 1500
# Files the staging copy could not carry (unholdable names, unreadable
# sources) are skipped and reported, never silently dropped — but the
# recorded list is bounded like every other piece of evidence here.
STAGE_SKIPPED_CAP = 20

# Never copied into a staging area (phone speed/size) and never counted
# in a change set: build noise, not source.
COPY_EXCLUDE = ("__pycache__", ".git", "node_modules")

_AREA_RE = re.compile(r"delegate-\d{8}-\d{6}-[0-9a-f]{6}\Z")

# Patch points, read on every call (the tools._fs_guard convention): a
# test points these at a throwaway dir instead of the real store.
_STAGING_ROOT: str | None = None
_AUDIT_PATH: str | None = None


# ── paths / audit ─────────────────────────────────────────────────────────

def _staging_root() -> Path:
    if _STAGING_ROOT:
        return Path(_STAGING_ROOT)
    # Home, NOT the shared store: staging areas live on internal storage,
    # which has no filename restrictions — the shared /sdcard filesystem
    # refused a project file whose name contains | and " characters and
    # the whole staging copy died with it (device smoke, 2026-12-09).
    # The proot child can work in a home directory: Code mode's plumbing
    # cds into host paths verbatim (core.opencode.build_command) and its
    # own one-shot default workdir is ~/opencode-work (routes/code.py),
    # with registered projects — this app's own repo included — living
    # under home. The audit file stays in the shared store (it is only
    # ever written from this side).
    return Path.home() / ".ai-agent" / "delegate-staging"


def _audit_path() -> Path:
    if _AUDIT_PATH:
        return Path(_AUDIT_PATH)
    return shared_store_dir() / "delegate-audit.jsonl"


def _audit(event: str, area_id: str, **fields) -> None:
    """Append one audit line. Best-effort like core.skillgate._audit: a
    full disk must not block the work, but the failure is logged loudly.
    Fields are counts and ids only — never brief text or child output."""
    rec = {"ts": _now(), "event": event, "area": area_id}
    rec.update(fields)
    try:
        path = _audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning("delegate audit write failed (%s: %s)",
                    type(e).__name__, e)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_area_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"delegate-{stamp}-{secrets.token_hex(3)}"


def _meta_path(area_id: str) -> Path:
    return _staging_root() / f"{area_id}.meta.json"


def _area_dir(area_id: str) -> Path:
    return _staging_root() / area_id


def _write_meta(area_id: str, meta: dict) -> None:
    path = _meta_path(area_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)


def _read_meta(area_id: str) -> dict | None:
    try:
        data = json.loads(_meta_path(area_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _valid_area_id(area_id) -> bool:
    return isinstance(area_id, str) and bool(_AREA_RE.match(area_id))


# ── project / model resolution ────────────────────────────────────────────

def _resolve_project(arg) -> tuple[dict | None, str]:
    """(project, error) — match a registered project by id, name or path.

    Registration is the owner's standing choice of where agent work may
    happen (the same store Code mode uses), so an unregistered path is
    refused rather than staged.
    """
    text = str(arg or "").strip()
    if not text:
        active = projects_store.get_active()
        if active is not None:
            return active, ""
        return None, ("Error: no project given and no active project "
                      "is set.")
    projects = projects_store.list_all()
    for p in projects:
        if p.get("id") == text or str(p.get("name") or "").lower() == text.lower():
            return p, ""
    try:
        wanted = Path(text).expanduser().resolve()
    except OSError:
        wanted = None
    if wanted is not None:
        for p in projects:
            try:
                if Path(str(p.get("path") or "")).expanduser().resolve() == wanted:
                    return p, ""
            except OSError:
                continue
    names = ", ".join(str(p.get("name")) for p in projects) or "(none)"
    return None, (f"Error: unknown project {text!r}. "
                  f"Registered projects: {names}.")


def _effective_model(proj: dict, model_arg) -> tuple[str | None, str]:
    """(model ref, error) — explicit arg, else the project's stored
    opencode model, else the backend default."""
    for candidate in (model_arg, proj.get("model")):
        text = str(candidate or "").strip()
        if text:
            ref = oc.valid_model_ref(text)
            if ref is None:
                return None, f"Error: invalid model reference: {text!r}"
            return ref, ""
    return oc.MODEL_REF, ""


# ── test command ──────────────────────────────────────────────────────────
# There is no per-project test-command store anywhere in the app, so the
# lane detects the command by the tree's own conventions, in order:
#   1. tests/run.sh            -> sh tests/run.sh   (this app's own shape)
#   2. a tests/ dir of test_*.py -> unittest discover over tests/
#   3. test_*.py in the root   -> unittest discover over the root
# Anything else is honestly "no test command known".

def _detect_test_command(root: Path) -> list[str] | None:
    if (root / "tests" / "run.sh").is_file():
        return ["sh", "tests/run.sh"]
    tests_dir = root / "tests"
    if tests_dir.is_dir() and any(tests_dir.glob("test_*.py")):
        return [sys.executable, "-m", "unittest", "discover",
                "-s", "tests", "-t", "tests"]
    if any(root.glob("test_*.py")):
        return [sys.executable, "-m", "unittest", "discover",
                "-s", ".", "-t", "."]
    return None


def _test_env() -> dict:
    """Scrubbed env for running a project's tests (tools.python_runner's
    shape: no secrets, no proxies, bytecode off so the tree stays clean)."""
    return {
        "PATH": os.environ.get("PATH") or "/usr/bin:/bin",
        "HOME": os.environ.get("HOME") or str(Path.home()),
        "LANG": os.environ.get("LANG") or "C.UTF-8",
        "TERM": "dumb",
        "TMPDIR": os.environ.get("TMPDIR")
                  or str(Path.home() / ".ai-agent" / "tmp"),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


_TEST_COUNT_RE = re.compile(r"Ran (\d+) tests?\b")


def _run_tests(root: Path, cmd: list[str],
               timeout: int = TEST_TIMEOUT) -> tuple[bool, str, float,
                                                     int | None]:
    """Run cmd in root; (passed, bounded output tail, duration_s,
    test_count). The count is the "Ran N tests" figure from the run's
    own output, parsed from the FULL output before the tail is
    bounded — None when the output carries no such line (the evidence
    block then omits the count rather than inventing one). The
    duration is wall time, 1 decimal. Never raises."""
    t0 = time.monotonic()

    def _elapsed() -> float:
        return round(time.monotonic() - t0, 1)

    try:
        proc = subprocess.Popen(
            cmd, cwd=str(root), env=_test_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        )
    except OSError as e:
        return (False,
                f"could not start the test command: {type(e).__name__}: {e}",
                _elapsed(), None)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        return False, f"test command timed out after {timeout}s", \
            _elapsed(), None
    m = _TEST_COUNT_RE.search(out or "")
    count = int(m.group(1)) if m else None
    text = (out or "").strip()
    if len(text) > TEST_TAIL_CAP:
        text = "... (tail)\n" + text[-TEST_TAIL_CAP:]
    return proc.returncode == 0, text, _elapsed(), count


# ── change set / diff ─────────────────────────────────────────────────────

def _walk_files(root: Path) -> dict[str, Path]:
    """relative posix path -> file, with COPY_EXCLUDE dirs pruned."""
    out: dict[str, Path] = {}
    if not root.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in COPY_EXCLUDE]
        for name in filenames:
            p = Path(dirpath) / name
            out[p.relative_to(root).as_posix()] = p
    return out


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _change_set(live_root: Path, stage_root: Path) -> list[dict]:
    live = _walk_files(live_root)
    staged = _walk_files(stage_root)
    changes: list[dict] = []
    for rel in sorted(set(live) | set(staged)):
        if rel not in live:
            text = _read_text(staged[rel])
            changes.append({
                "path": rel, "op": "added", "binary": text is None,
                "added_lines": len(text.splitlines()) if text is not None else None,
                "removed_lines": 0,
            })
        elif rel not in staged:
            text = _read_text(live[rel])
            changes.append({
                "path": rel, "op": "deleted", "binary": text is None,
                "added_lines": 0,
                "removed_lines": len(text.splitlines()) if text is not None else None,
            })
        else:
            try:
                same = live[rel].read_bytes() == staged[rel].read_bytes()
            except OSError:
                same = False
            if same:
                continue
            old, new = _read_text(live[rel]), _read_text(staged[rel])
            if old is None or new is None:
                changes.append({"path": rel, "op": "modified", "binary": True,
                                "added_lines": None, "removed_lines": None})
                continue
            diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                             lineterm=""))
            changes.append({
                "path": rel, "op": "modified", "binary": False,
                "added_lines": sum(1 for ln in diff
                                   if ln.startswith("+") and not ln.startswith("+++")),
                "removed_lines": sum(1 for ln in diff
                                     if ln.startswith("-") and not ln.startswith("---")),
            })
    return changes


def _bounded_diff(live_root: Path, stage_root: Path,
                  changes: list[dict]) -> str:
    parts: list[str] = []
    for ch in changes:
        if ch["binary"] or ch["op"] == "deleted":
            continue
        new = _read_text(stage_root / ch["path"]) or ""
        old = _read_text(live_root / ch["path"]) if ch["op"] == "modified" else ""
        if old is None:
            continue
        parts.extend(difflib.unified_diff(
            (old or "").splitlines(), new.splitlines(),
            fromfile=f"a/{ch['path']}", tofile=f"b/{ch['path']}", lineterm=""))
    text = "\n".join(parts)
    if len(text) > DIFF_CAP:
        text = text[:DIFF_CAP] + f"\n... (diff truncated at {DIFF_CAP} chars)"
    return text


def _format_changes(changes: list[dict]) -> str:
    if not changes:
        return "(no files changed)"
    lines = []
    for ch in changes:
        if ch["binary"]:
            detail = "binary"
        elif ch["op"] == "added":
            detail = f"+{ch['added_lines']}/-0"
        elif ch["op"] == "deleted":
            detail = f"+0/-{ch['removed_lines']}"
        else:
            detail = f"+{ch['added_lines']}/-{ch['removed_lines']}"
        tag = {"added": "A", "modified": "M", "deleted": "D"}[ch["op"]]
        lines.append(f"  {tag}  {ch['path']} ({detail})")
    return "\n".join(lines)


# ── the child run ─────────────────────────────────────────────────────────

def _child_env(model: str) -> dict:
    """core.opencode.env() with the lane's token rule applied.

    oc.env() hands the child AI_AGENT_TOKEN so a bridge/ model can call
    this app's /v1. A native Zen model talks to Zen, not to us — it must
    not receive the token. LD_PRELOAD is already stripped inside
    oc.env() (the musl/bionic segfault guard); this lane never re-adds it.
    """
    env = oc.env()
    if not model.startswith("bridge/"):
        env.pop("AI_AGENT_TOKEN", None)
    return env


def _child_prompt(brief: str, proj_name: str, stage_dir: Path,
                  test_cmd: list[str] | None) -> str:
    lines = [
        brief.strip(),
        "",
        "---",
        f"You are working in a staged copy of the project \"{proj_name}\".",
        f"Working directory: {stage_dir}",
        "Work ONLY inside this directory. Do not read, reference or "
        "modify any path outside it.",
    ]
    if test_cmd:
        lines.append(
            "The project's test command is: " + " ".join(test_cmd) +
            ". Run it before finishing and report the result.")
    lines.append("When you finish, summarise what you changed, file by file.")
    return "\n".join(lines)


# ── staging copy ──────────────────────────────────────────────────────────

def _stage_copy(live_root: Path, stage_dir: Path) -> list[str]:
    """Copy the project into the staging area; return the relative
    paths the copy could not carry (all of them — the caller bounds
    what it records and reports, and needs the full set itself).

    copy_function=shutil.copy, not copy2: no copystat, so the metadata
    preservation that shared/FUSE filesystems refuse is never
    attempted. copytree aggregates per-file failures into one
    shutil.Error instead of stopping at the first — on the phone a
    single junk filename the sdcard filesystem cannot hold (quotes,
    pipes) used to abort the whole staging; now those files are
    skipped and reported, and the run continues with the copy that
    did land. Raises the shutil.Error/OSError only when nothing at
    all staged: an empty staging area is a failed staging, not a
    partial one.
    """
    try:
        shutil.copytree(live_root, stage_dir,
                        ignore=shutil.ignore_patterns(*COPY_EXCLUDE),
                        copy_function=shutil.copy)
        return []
    except shutil.Error as e:
        skipped: list[str] = []
        for entry in (e.args[0] if e.args else []):
            try:
                src = entry[0]
            except (TypeError, IndexError):
                continue
            try:
                rel = Path(src).relative_to(live_root).as_posix()
            except ValueError:
                rel = str(src)
            if rel not in skipped:
                skipped.append(rel)
        if not _walk_files(stage_dir):
            raise
        return skipped


# ── tools ─────────────────────────────────────────────────────────────────

def delegate_code(project: str, brief: str, model: str = "") -> str:
    """Delegate a real coding task to OpenCode in a staged copy of a project.

    PREFER this over writing the code yourself whenever the task is real
    coding work (a feature, a fix spanning files, a refactor) in a
    registered project: the child writes the code in an isolated copy,
    the project's tests run there, and you get the change set and diff
    back as evidence to judge. Do small edits (a line or two, a rename)
    yourself with the file tools instead. The live project is never
    touched by the child — landing the work is a separate step
    (delegate_apply) and needs the PASS evidence this tool returns.
    If this returns a failure or an empty change set, say so and fall
    back to doing the work yourself; make only one delegation attempt
    per task unless the user asks again.

    Args:
        project: A registered project — its name, id, or folder path.
            May be omitted (empty), in which case the active project
            (the one selected in Code mode) is used.
        brief: A self-contained task brief. The child sees ONLY this
            text plus the staged tree, so include every detail, file
            name and acceptance check it needs.
        model: Optional opencode model ref (provider/model). Defaults
            to the project's stored model, else the backend default.
    """
    if not str(brief or "").strip():
        return "Error: the brief is empty — the child needs a task."
    proj, err = _resolve_project(project)
    if proj is None:
        return err
    live_root = Path(str(proj.get("path") or "")).expanduser()
    if not live_root.is_dir():
        return f"Error: project folder does not exist: {live_root}"
    if not code_backends.installed("opencode"):
        return "Error: " + oc.INSTALL_HINT
    ref, err = _effective_model(proj, model)
    if ref is None:
        return err

    area_id = _new_area_id()
    stage_dir = _area_dir(area_id)
    try:
        _staging_root().mkdir(parents=True, exist_ok=True)
        skipped_all = _stage_copy(live_root, stage_dir)
    except OSError as e:
        shutil.rmtree(stage_dir, ignore_errors=True)
        return f"Error: could not stage a copy of the project: {e}"

    stage_skipped = skipped_all[:STAGE_SKIPPED_CAP]
    stage_skipped_total = len(skipped_all)

    test_cmd = _detect_test_command(live_root)
    meta = {
        "area": area_id,
        "project": proj.get("name"),
        "project_id": proj.get("id"),
        "workdir": str(live_root),
        "model": ref,
        "created": _now(),
        "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "stage_skipped": stage_skipped,
        "test_command": test_cmd,
        "run": None,
        "changes": [],
        "test": {"state": "not_run", "tail": ""},
        "summary": "",
    }
    _write_meta(area_id, meta)
    _audit("start", area_id, project=proj.get("name"), model=ref)

    prompt = _child_prompt(brief, str(proj.get("name")), stage_dir, test_cmd)
    cmd = oc.build_command(prompt, stage_dir, model=ref)
    env = _child_env(ref)
    t0 = time.monotonic()
    run_error = ""
    rc: int | None = None
    lines: list[str] = []
    try:
        rc, lines = code_stream.run_opencode(cmd, stage_dir, env,
                                             timeout=RUN_TIMEOUT)
    except code_stream.OpencodeError as e:
        run_error = str(e)
    except Exception as e:  # a broken lane must never raise into the loop
        run_error = f"{type(e).__name__}: {e}"
    duration = round(time.monotonic() - t0, 1)

    events = [ev for ev in (code_stream.parse_event(ln) for ln in lines)
              if ev is not None]
    summary = code_stream.summarize(events).get("reply") or ""
    changes = _change_set(live_root, stage_dir)
    if skipped_all:
        # A file missing from the staging copy because the copy could
        # not carry it is NOT a deletion the child made — without this
        # filter the change set would report it deleted, and an apply
        # would unlink the live original the child never even saw.
        skip_set = set(skipped_all)
        changes = [ch for ch in changes
                   if not (ch["op"] == "deleted"
                           and ch["path"] in skip_set)]

    test_state, test_tail = "not_run", ""
    test_duration: float | None = None
    test_count: int | None = None
    if rc == 0 and changes and test_cmd:
        ok, test_tail, test_duration, test_count = _run_tests(
            stage_dir, test_cmd)
        test_state = "pass" if ok else "fail"
    elif not test_cmd:
        test_state = "no_test_command"

    meta["run"] = {"exit": rc, "duration_s": duration, "error": run_error}
    meta["changes"] = changes
    meta["test"] = {"state": test_state, "tail": test_tail,
                    "duration_s": test_duration, "count": test_count}
    meta["summary"] = summary[:SUMMARY_CAP]
    _write_meta(area_id, meta)
    _audit("finish", area_id, project=proj.get("name"), model=ref,
           exit=rc, duration_s=duration, changed=len(changes),
           skipped=stage_skipped_total, test=test_state)

    head = (f"Error: the opencode run failed: {run_error}\n"
            if run_error else "")
    if not run_error and rc not in (0, None):
        head = (f"The opencode run exited with code {rc} — treat the "
                "work below as unfinished.\n")
    # The evidence block: a fixed format with labelled lines, so the
    # numbers reach the owner exactly whatever model is managing —
    # the laptop agent's evidence display is the model for this.
    if test_state in ("pass", "fail"):
        verdict = "PASS" if test_state == "pass" else "FAIL"
        bits = []
        if test_count is not None:
            bits.append(f"{test_count} tests")
        bits.append(f"{test_duration:.1f}s")
        tests_line = f"staging tests: {verdict} ({', '.join(bits)})"
    elif test_state == "no_test_command":
        tests_line = "staging tests: NOT RUN (no test command known)"
    else:
        tests_line = "staging tests: NOT RUN"
    if stage_skipped:
        more = (f" (+{stage_skipped_total - len(stage_skipped)} more)"
                if stage_skipped_total > len(stage_skipped) else "")
        skipped_text = f"{', '.join(stage_skipped)}{more}"
    else:
        skipped_text = "none"
    out = [
        head + f"Delegation area: {area_id}",
        f"project: {proj.get('name')}   model: {ref}",
        f"child exit: {rc}   run duration: {duration:.1f}s",
        tests_line,
        f"stage skipped: {skipped_text}",
        f"changed: {len(changes)} file(s)",
        _format_changes(changes),
    ]
    if stage_skipped:
        more = (f" (+{stage_skipped_total - len(stage_skipped)} more)"
                if stage_skipped_total > len(stage_skipped) else "")
        out.append(
            f"staging note: {stage_skipped_total} file(s) could not be "
            "copied into the staging area and are MISSING from the "
            f"staged copy: {', '.join(stage_skipped)}{more}. The child "
            "cannot see or change them; if the task touches one, say so "
            "instead of guessing.")
    diff = _bounded_diff(live_root, stage_dir, changes)
    if diff:
        out.append(f"diff (cap {DIFF_CAP} chars):\n{diff}")
    if test_cmd:
        if test_tail:
            out.append(f"test output tail:\n{test_tail}")
    else:
        out.append("no test command is known for this project, so this "
                   "area can never be applied through delegate_apply.")
    if summary:
        out.append(f"child summary:\n{summary[:SUMMARY_CAP]}")
    out.append(
        "Judge the diff yourself. To land it: "
        f"delegate_apply(\"{area_id}\") — allowed only with PASS test "
        f"evidence. To throw it away: delegate_discard(\"{area_id}\").")
    return "\n".join(out)


def _backup_dir(area_id: str) -> Path:
    return _staging_root() / "backups" / area_id


def _rollback(live_root: Path, backup_dir: Path, manifest: dict) -> None:
    """Undo an apply from its backup: restore touched files, drop added."""
    for rel in manifest.get("added", []):
        try:
            (live_root / rel).unlink()
        except OSError:
            pass
    for rel in manifest.get("touched", []):
        src = backup_dir / rel
        dest = live_root / rel
        try:
            if src.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            elif dest.is_file():
                dest.unlink()
        except OSError as e:
            log.warning("rollback could not restore %s: %s", rel, e)


def delegate_apply(area_id: str) -> str:
    """Land a staged delegation area into its live project.

    Only call this after delegate_code returned PASS test evidence for
    the area and you have judged the diff sound — the tool refuses any
    area without recorded PASS evidence. Every live file the apply
    touches is backed up first; the project's tests then re-run on the
    live tree, and a failure rolls the apply back automatically.

    Args:
        area_id: The area id returned by delegate_code.
    """
    if not _valid_area_id(area_id):
        return f"Error: unknown delegation area: {area_id!r}"
    meta = _read_meta(area_id)
    stage_dir = _area_dir(area_id)
    if meta is None or not stage_dir.is_dir():
        return f"Error: unknown delegation area: {area_id}"
    state = (meta.get("test") or {}).get("state")
    if state != "pass":
        why = {
            "fail": "the staging test run FAILED",
            "no_test_command": "no test command is known for this "
                               "project, so there is no PASS evidence",
            "not_run": "the staging tests were never run (the child run "
                       "did not finish cleanly)",
        }.get(state, f"test evidence state is {state!r}")
        return (f"Error: refusing to apply {area_id}: {why}. "
                "An area can only be applied with recorded PASS test "
                "evidence. Fix the work and delegate again, or discard it.")

    live_root = Path(str(meta.get("workdir") or "")).expanduser()
    if not live_root.is_dir():
        return f"Error: the live project folder is gone: {live_root}"
    changes = meta.get("changes") or []

    # Every path is re-verified against the live root before anything is
    # touched: the meta is evidence, not authority.
    for ch in changes:
        rel = str(ch.get("path") or "")
        if not rel or ".." in Path(rel).parts or \
                not is_safe_path(str(live_root / rel), str(live_root)):
            return (f"Error: refusing to apply {area_id}: unsafe path in "
                    f"the change set: {rel!r}. Nothing was changed.")

    backup_dir = _backup_dir(area_id)
    manifest = {"added": [], "touched": []}
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        for ch in changes:
            rel = ch["path"]
            if ch["op"] == "added":
                manifest["added"].append(rel)
                continue
            manifest["touched"].append(rel)
            src = live_root / rel
            if src.is_file():
                dest = backup_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
        (backup_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
    except OSError as e:
        return (f"Error: could not back up the live files for {area_id}: "
                f"{e}. Nothing was changed.")

    try:
        for ch in changes:
            rel = ch["path"]
            dest = live_root / rel
            if ch["op"] == "deleted":
                try:
                    dest.unlink()
                except FileNotFoundError:
                    pass
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stage_dir / rel, dest)
    except OSError as e:
        _rollback(live_root, backup_dir, manifest)
        return (f"Error: applying {area_id} failed partway ({e}); the "
                f"live tree was rolled back from {backup_dir}. The "
                "staging area was kept for inspection.")

    test_cmd = meta.get("test_command")
    live_duration: float | None = None
    if test_cmd:
        ok, tail, live_duration, _live_count = _run_tests(
            live_root, list(test_cmd))
        if not ok:
            _rollback(live_root, backup_dir, manifest)
            _audit("apply_rollback", area_id, project=meta.get("project"),
                   model=meta.get("model"), changed=len(changes))
            return (f"Error: applied {area_id} but the live tests FAILED "
                    f"({live_duration:.1f}s), so the apply was rolled "
                    f"back automatically from {backup_dir}. The staging "
                    f"area was kept for inspection.\n"
                    f"test output tail:\n{tail}")

    shutil.rmtree(stage_dir, ignore_errors=True)
    try:
        _meta_path(area_id).unlink()
    except OSError:
        pass
    _audit("apply", area_id, project=meta.get("project"),
           model=meta.get("model"), changed=len(changes))
    names = ", ".join(ch["path"] for ch in changes) or "(none)"
    if live_duration is not None:
        live_line = f"live tests: PASS ({live_duration:.1f}s)"
    else:
        live_line = "live tests: NOT RUN (no test command recorded)"
    return "\n".join([
        f"Applied area: {area_id}   project: {meta.get('project')}",
        f"files: {names}",
        live_line,
        f"backup: {backup_dir}",
    ])


def delegate_discard(area_id: str) -> str:
    """Throw away a staged delegation area without applying it.

    Use this when you judge the staged work unsound, or the user says
    no. The live project was never touched, so nothing needs undoing.

    Args:
        area_id: The area id returned by delegate_code.
    """
    if not _valid_area_id(area_id):
        return f"Error: unknown delegation area: {area_id!r}"
    meta = _read_meta(area_id)
    stage_dir = _area_dir(area_id)
    if meta is None and not stage_dir.is_dir():
        return f"Error: unknown delegation area: {area_id}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    try:
        _meta_path(area_id).unlink()
    except OSError:
        pass
    _audit("discard", area_id, project=(meta or {}).get("project"),
           model=(meta or {}).get("model"))
    return f"Discarded delegation area {area_id}. The live project was not touched."


ALL_TOOLS = [delegate_code, delegate_apply, delegate_discard]

__all__ = [
    "delegate_code", "delegate_apply", "delegate_discard", "ALL_TOOLS",
    "RUN_TIMEOUT", "TEST_TIMEOUT", "DIFF_CAP", "COPY_EXCLUDE",
    "STAGE_SKIPPED_CAP",
]
