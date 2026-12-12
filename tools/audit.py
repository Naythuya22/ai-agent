"""Self-audit tools for agent mode."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_MAX_CHARS = 4000
_LOG_TAIL_BYTES = 4096
# Declared gaps: capabilities this build does not have, stated by hand.
# A name belongs here ONLY when no probe can decide it — anything the
# tree itself can prove must be derived instead (see _eval_harness).
# History: multi_modal_input was half-wrong (2026-10-10: local vision
# was already wired) and split into cloud_vision_input + audio_input;
# cloud_vision_input CLOSED in Release 29 and left the list.
# eval_harness left the list the same way: the harness shipped in
# Release 20 (eval/run_eval.py, also the skillgate regression gate),
# but the hand-kept entry survived and made the agent deny having the
# very tool its skill gate runs. It is probed now, not declared.
# self_audit / capability_list report this list, so they are NOT gaps.
# R44: vector_memory left this list — memory_search has BM25
# (core/tfidf.py, Burmese n-gram) since long before; claiming the
# gap made the agent deny a search it demonstrably had. True vector
# embeddings are still absent, but that is an implementation detail,
# not a missing capability: semantic-ish recall exists and is
# reported as memory_search below.
_DECLARED_GAPS = (
    "cost_tracking_cumulative",  # rate exists, cumulative missing
    "self_modification",
    "audio_input",               # local + cloud no
)
# Fallback for when the tools package itself cannot be imported.
# Parity with tools.ALL_TOOLS is pinned by tests/test_audit.py — when
# that test fails, update this tuple; do not delete the test.
_BASELINE_TOOLS = (
    "list_files", "read_file", "write_file",
    "run_command", "run_python",
    "set_alarm", "set_timer", "open_url", "create_calendar_event",
    "web_search", "web_fetch", "smart_search",
    "memory_read", "memory_write", "memory_search", "memory_forget",
    "self_audit", "capability_list",
    "prepare_video", "video_status", "import_video",
    "propose_skill", "use_skill", "skill_outcome",
    "propose_memory", "list_memory",
    "delegate_task", "delegate_tasks",
    "delegate_code", "delegate_apply", "delegate_discard",
    "list_routines", "set_routine", "speak",
    "finance_balance", "finance_month", "finance_debts",
    "finance_goals", "finance_recent", "finance_delete_last",
    "finance_delete", "finance_add",
    "screen_look",
    "stt_dict_add", "stt_dict_list", "stt_dict_remove",
    "proactive_toggle", "proactive_feedback",
    "habit_observe", "habit_list", "habit_confirm", "habit_delete",
)

try:
    _HOME = Path.home()
except Exception:
    _HOME = Path(".")
_ROOT_DIR = Path(__file__).parent.parent
_MODES_DIR = _ROOT_DIR / "modes"
_EVAL_DIR = _ROOT_DIR / "eval"
_MEMORY_FILE = _HOME / ".ai-agent" / "memory.json"
_LOG_FILE = _HOME / ".ai-agent" / "logs" / "agent.log"

_WARN_RE = re.compile(r"\bWARN(?:ING)?\b|(?:^|\s)W(?:[/:\s]|$)", re.I)
# (?<!") … (?!") — do NOT count a token that is itself inside double quotes.
# Provider 402 bodies put a JSON key `"error":` on the same WARNING line, and
# reflection notes quote messages like `"Error: duplicate fact"`. Without the
# lookaround those counted as real errors (tail of 2026-10-10: E=6, all false;
# true count 0). Real ERROR lines from the logger are bare tokens, never quoted.
_ERR_RE = re.compile(r'(?<!")\b(?:ERROR|CRITICAL|FATAL|EXCEPTION|TRACEBACK)\b(?!")'
                     r"|(?:^|\s)E(?:[/:\s]|$)", re.I)


def _tool_names() -> tuple[str, ...]:
    """Function names from ALL_TOOLS (not the __all__ string constants)."""
    try:
        import importlib
        mod = importlib.import_module("tools")
        tools_list = getattr(mod, "ALL_TOOLS", None)
        if isinstance(tools_list, (list, tuple)) and tools_list:
            names = []
            for t in tools_list:
                n = getattr(t, "__name__", None)
                if isinstance(n, str) and n and not n.endswith("_TOOLS"):
                    names.append(n)
            if names:
                return tuple(dict.fromkeys(names))
        return _BASELINE_TOOLS
    except Exception:
        return _BASELINE_TOOLS


def _modes() -> tuple[str, ...]:
    """Mode module names present in modes/ (chat, agent, ...)."""
    try:
        return tuple(sorted(n[:-3] for n in os.listdir(_MODES_DIR)
                            if n.endswith(".py") and not n.startswith("_")))
    except Exception:
        return ()


def _providers() -> tuple[str, ...]:
    """Provider names from DEFAULT_CONFIG["providers"] subkey."""
    try:
        from core import key_manager as KM
        cfg = getattr(KM, "DEFAULT_CONFIG", None)
        if isinstance(cfg, dict):
            provs = cfg.get("providers") or {}
            if isinstance(provs, dict) and provs:
                return tuple(str(k) for k in provs)
    except Exception:
        pass
    return ()


def _eval_harness() -> str:
    """Derived eval-harness status: "<n> cases", "absent", or "?".

    The harness's existence is a fact about the tree (eval/run_eval.py
    + eval/cases.json), so it is probed, never declared: the hand-kept
    gap entry outlived the Release 20 ship by months and the agent
    went on denying a tool it demonstrably had. "?" when the probe
    itself cannot tell — an honest unknown, never a confident
    "not implemented".
    """
    try:
        if not (_EVAL_DIR / "run_eval.py").is_file():
            return "absent"
        data = json.loads((_EVAL_DIR / "cases.json").read_text(
            encoding="utf-8"))
        cases = data.get("cases") if isinstance(data, dict) else None
        if isinstance(cases, list):
            return "%d cases" % len(cases)
    except Exception:
        pass
    return "?"


def _gaps(eval_status: str) -> tuple[str, ...]:
    """Declared gaps, plus eval_harness ONLY when the probe found it absent."""
    gaps = list(_DECLARED_GAPS)
    if eval_status == "absent":
        gaps.append("eval_harness")
    return tuple(gaps)


def _local_window() -> int | None:
    """The local engine's window for the shipped local default, or None.

    "gemma:4b" is the shipped local default; asking the registry for
    it gives the local window (8000). That is a fact about the local
    engine only — never about the model a cloud turn is using.
    """
    try:
        from core import model_registry as MR
        for model in ("gemma:4b", "gemma-4-E4B-it.litertlm"):
            r = MR.resolve_limit(model, "")
            if isinstance(r, int) and r > 0:
                return r
    except Exception:
        pass
    return None


def _configured_cloud() -> tuple[str, str, str] | None:
    """(provider, model, base_url) of the configured cloud model, or None.

    Read-only: the keys file is parsed as JSON directly. KeyManager
    .load() migrates files and can save — an audit must do neither.
    A provider counts as configured when the stored file gives it a
    model and at least one key; DEFAULT_CONFIG alone proves nothing
    (its key lists are empty), it only fills in model/base_url the
    stored entry leaves out, exactly as the backend's merge does.
    First match in fallback order wins (a pinned provider goes first),
    mirroring how the backend picks.
    """
    try:
        import config
        path = Path(config.keys_file())
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        from core import key_manager as KM
        defaults = KM.DEFAULT_CONFIG
    except Exception:
        defaults = {}
    stored_providers = raw.get("providers")
    stored_providers = stored_providers if isinstance(
        stored_providers, dict) else {}
    default_providers = defaults.get("providers")
    default_providers = default_providers if isinstance(
        default_providers, dict) else {}
    keys = raw.get("keys")
    keys = keys if isinstance(keys, dict) else {}
    order = raw.get("fallback")
    if not isinstance(order, list) or not order:
        order = defaults.get("fallback") or []
    pinned = raw.get("pinned_provider")
    candidates = ([pinned] if isinstance(pinned, str) and pinned else [])
    candidates += [p for p in order if p not in candidates]
    for name in candidates:
        dpc = default_providers.get(name)
        spc = stored_providers.get(name)
        pc = dict(dpc) if isinstance(dpc, dict) else {}
        if isinstance(spc, dict):
            pc.update(spc)
        model = pc.get("model") or ""
        entries = keys.get(name)
        has_key = isinstance(entries, list) and any(
            isinstance(e, dict) and e.get("key") for e in entries)
        if model and has_key and pc.get("enabled", True):
            return (str(name), str(model),
                    str(pc.get("base_url") or ""))
    return None


def _context_window() -> str:
    """The active context picture, as two separately labelled facts.

    First: the configured cloud model resolved through the registry,
    with the SOURCE of its number riding along (runtime / exact /
    prefix / endpoint_cloud) — a bare number is how the old version
    went wrong: it reported only the local engine's 8000, which read
    as the model's window even on a 128K cloud turn. Second: the
    local engine's own window, labelled as such. When no cloud model
    can be determined from the stored config, that half is '?' — the
    local number is never substituted for it. '?' overall only when
    nothing at all could be read.
    """
    local = _local_window()
    found = _configured_cloud()
    cloud_part = None
    if found is not None:
        provider, model, base_url = found
        try:
            from core import model_registry as MR
            info = MR.describe_limit(model, base_url)
            cloud_part = "%s via %s: %d tokens (source: %s)" % (
                model, provider, int(info["limit"]), info["source"])
        except Exception:
            cloud_part = None
    parts = []
    if cloud_part is not None:
        parts.append(cloud_part)
    else:
        why = "none configured" if found is None else "unresolved"
        parts.append("active model: ? (%s)" % why)
    if local:
        parts.append("local engine: %d tokens" % local)
    if cloud_part is None and not local:
        return "?"
    return "; ".join(parts)


def _memory_stats() -> dict:
    """Counts from memory.json PLUS the gated store (R44).

    Read-only file parses only — importing memorygate and calling
    list_entries() would expire/save entries, and an audit must not
    mutate. '?' per field if unreadable; gated counts default 0
    when the store file simply does not exist yet.
    """
    out = {"facts": "?", "topics": "?", "identity": "?",
           "gated_active": "?", "gated_quarantine": "?"}
    try:
        data = json.loads(_MEMORY_FILE.read_text(encoding="utf-8"))
        for src, dst in (("facts", "facts"), ("recent_topics", "topics"),
                         ("identity", "identity")):
            v = data.get(src) if isinstance(data, dict) else None
            if isinstance(v, (list, tuple, dict)):
                out[dst] = len(v)
    except Exception:
        pass
    gated_file = _HOME / ".ai-agent" / "memory" / "entries.json"
    try:
        if not gated_file.exists():
            out["gated_active"] = 0
            out["gated_quarantine"] = 0
        else:
            entries = json.loads(gated_file.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                out["gated_active"] = sum(
                    1 for e in entries
                    if isinstance(e, dict) and e.get("status") == "active")
                out["gated_quarantine"] = sum(
                    1 for e in entries
                    if isinstance(e, dict)
                    and e.get("status") == "quarantine")
    except Exception:
        pass
    return out


def _log_stats() -> str:
    """Bounded tail of agent.log: line count plus warn/error counts."""
    try:
        with open(_LOG_FILE, "rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            fh.seek(max(0, size - _LOG_TAIL_BYTES))
            raw = fh.read().decode("utf-8", errors="replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if size > _LOG_TAIL_BYTES and lines:
            lines = lines[1:]  # drop the partial first tail line
        w = sum(1 for ln in lines if _WARN_RE.search(ln))
        e = sum(1 for ln in lines if _ERR_RE.search(ln))
        return f"tail {_LOG_TAIL_BYTES} B, {len(lines)} lines, W={w}, E={e}"
    except Exception:
        return "?"


def _collect() -> dict:
    """One read-only pass over every audit source. Never raises."""
    ev = _eval_harness()
    return {"tools": _tool_names(), "modes": _modes(),
            "providers": _providers(), "context": _context_window(),
            "memory": _memory_stats(), "log": _log_stats(),
            "eval": ev, "gaps": _gaps(ev)}


def _cap(text: str) -> str:
    """Hard cap every report at ~4000 chars."""
    return text if len(text) <= _MAX_CHARS else text[:_MAX_CHARS] + "\n... (truncated)"


def _fit(lines: list[str]) -> list[str]:
    """Keep a report under _MAX_CHARS without eating its tail.

    _cap cuts the END of the text, and capability_list's gap lines
    live at the end — as the tool list grows they would be the first
    thing lost, and the agent would silently over-claim. Shrink the
    tool block instead (the long, low-stakes part): drop trailing
    "registered tool" lines and leave one marker saying how many went.
    """
    if len("\n".join(lines)) <= _MAX_CHARS:
        return lines
    tools = [ln for ln in lines if ln.endswith("— registered tool")]
    rest = [ln for ln in lines if not ln.endswith("— registered tool")]
    if len(tools) <= 1:
        return lines
    keep = len(tools)
    while keep > 1 and len("\n".join(
            tools[:keep] + rest)) > _MAX_CHARS - 48:
        keep -= 1
    marker = "tools: … %d more (list truncated to fit)" % (len(tools) - keep)
    return tools[:keep] + [marker] + rest


def self_audit() -> str:
    """Report what this agent can and cannot do, right now.

    Use this before answering anything about your own capabilities, and
    before promising a feature you may not have. Read-only: never runs
    commands, never writes files, never talks to a network.

    Reports: tools (count + names), modes, providers, context window
    (the configured cloud model resolved through the registry, with
    the source of its number, plus the local engine's window as a
    separate labelled fact), memory stats (legacy + gated stores),
    recent log warnings/errors, the derived eval-harness status, and
    the declared gaps (cost_tracking_cumulative, self_modification,
    audio_input — plus eval_harness only if its probe finds the
    harness absent). Missing sources become '?'.
    """
    s = _collect()
    mem, tools, ctx = s["memory"], s["tools"], s["context"]
    ev = s["eval"]
    if ev == "absent":
        ev_line = "eval_harness: absent (derived from eval/ in tree)"
    elif ev == "?":
        ev_line = "eval_harness: ? (probe could not tell)"
    else:
        ev_line = f"eval_harness: present — {ev} (derived from eval/ in tree)"
    lines = [
        "self-audit (read-only)",
        f"tools: {len(tools)} — {', '.join(tools)}" if tools else "tools: ?",
        f"modes: {', '.join(s['modes'])}" if s["modes"] else "modes: ?",
        (f"providers: {len(s['providers'])} — {', '.join(s['providers'])}"
         if s["providers"] else "providers: ?"),
        "context: ?" if ctx == "?" else f"context: {ctx}",
        f"memory: facts={mem['facts']}, topics={mem['topics']}, "
        f"identity={mem['identity']}, "
        f"gated_active={mem['gated_active']}, "
        f"gated_quarantine={mem['gated_quarantine']}",
        f"log: {s['log']}",
        ev_line,
        f"gaps: {', '.join(s['gaps'])}",
    ]
    return _cap("\n".join(lines) + "\n")


def capability_list() -> str:
    """One-line-per-capability summary.

    Returns one capability per line in the form
        "<name>: yes|no — <one-line reason>"
    Same sources as self_audit(); only the shape differs. Useful for a
    quick "what am I right now?" check. Read-only; never raises.
    """
    s = _collect()
    mem = s["memory"]
    lines = [f"{n}: yes — registered tool" for n in s["tools"]]
    lines += ([f"{n}_mode: yes — modes/{n}.py present" for n in s["modes"]]
              or ["modes: no — modes/ directory unreadable"])
    lines += ([f"{p}: yes — provider in key_manager.DEFAULT_CONFIG"
               for p in s["providers"]]
              or ["providers: no — key_manager.DEFAULT_CONFIG unreadable"])
    # Batch 4.2e: code mode lives in routes/code.py + core/opencode.py,
    # not in modes/. Report it separately so "modes: chat, agent" is not
    # read as "no code mode".
    root = Path(__file__).parent.parent
    code_route = (root / "routes" / "code.py").is_file()
    code_core = (root / "core" / "opencode.py").is_file()
    if code_route and code_core:
        lines.append("code_mode: yes (routes/code.py + core/opencode.py)")
    else:
        missing = []
        if not code_route:
            missing.append("routes/code.py")
        if not code_core:
            missing.append("core/opencode.py")
        lines.append("code_mode: no (missing " + ", ".join(missing) + ")")
    lines.append("context_window: no — model_registry unavailable"
                 if s["context"] == "?" else
                 f"context_window: yes — {s['context']}")
    known = "?" not in (str(mem["facts"]), str(mem["topics"]),
                        str(mem["identity"]))
    lines.append(f"memory: yes — facts={mem['facts']}, "
                 f"topics={mem['topics']}, identity={mem['identity']}, "
                 f"gated_active={mem['gated_active']}, "
                 f"gated_quarantine={mem['gated_quarantine']}"
                 if known else "memory: no — ~/.ai-agent/memory.json unreadable")
    # R44: recall exists (BM25, core/tfidf.py) — probe the file so
    # the claim is derived from the tree, not declared.
    if (_ROOT_DIR / "core" / "tfidf.py").is_file():
        lines.append("memory_search: yes — BM25 keyword/fuzzy recall "
                     "(core/tfidf.py, Burmese n-gram); no vector "
                     "embeddings")
    lines.append(f"log: yes — {s['log']}" if s["log"] != "?" else
                 "log: no — ~/.ai-agent/logs/agent.log unreadable")
    # The eval harness is reported from its probe, distinctly from the
    # declared gaps: present-with-count when the tree proves it, and
    # no line at all when the probe could not tell (when it found the
    # harness absent, _gaps() has already added it below). Declared
    # gaps keep the plain Batch 4.2e wording: do NOT give the model a
    # free-form reason to embellish — the audit only knows that a name
    # is on the declared list.
    if s["eval"] not in ("absent", "?"):
        lines.append(f"eval_harness: yes — behavioural eval in tree, "
                     f"{s['eval']} (derived)")
    lines += [f"{g}: not implemented" for g in s["gaps"]]
    return _cap("\n".join(_fit(lines)) + "\n")
