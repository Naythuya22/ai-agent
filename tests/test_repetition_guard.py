"""Release 35.1 — repetition-degeneration guard on final cloud replies.

Device-proven 2026-12-10: asked to check his own state while running a
lightweight cloud model, ညီ produced ~80 short cycling lines in ONE
reply ("စစ်ပေးမယ် / ဟုတ် ကိုကြီး / စစ်မယ် / စစ်နေတယ် / ...") and never
called a tool or answered. Every harness loop is already capped — the
repetition lives inside a single generation — so modes.agent checks the
FINAL text (after verify + quality retry, before the assistant message
is stored): one bounded retry with a SYSTEM REMINDER, else truncate to
the first few prose lines plus an honest Burmese notice. The wall must
reach neither the user nor the stored transcript.

These tests pin:
  * the detector (device-shaped wall fires; legit list, code block,
    refrain, and just-under-threshold shapes do not);
  * degenerate → clean retry: the clean answer is delivered;
  * degenerate → degenerate retry: truncated + notice is delivered AND
    is what the transcript stores;
  * a retry that raises still truncates — the guard never raises;
  * normal text passes through byte-identical with no extra call;
  * the streaming path (web UI v2): the end frame and the stored
    transcript carry the guarded text, and a disconnect mid-wall
    stores a truncated partial.

Run:  sh tests/run.sh -p "test_repetition_guard.py"
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from _harness import bootstrap

bootstrap()

import config  # noqa: E402
from core import agent_backend as AB  # noqa: E402
from core.agent_backend import AgentBackend  # noqa: E402
from core.key_manager import KeyManager  # noqa: E402
from modes import agent as agent_mod  # noqa: E402
from modes.agent import (  # noqa: E402
    AgentMode,
    _is_degenerate_repetition,
    _truncate_degenerate,
)
from sessions import SessionStore  # noqa: E402
from tools import ALL_TOOLS  # noqa: E402

KEY_A = "<redacted>"

ASK = "ညီရဲ့ လက်ရှိ အခြေနေကို စစ်ပြီး ပြောအုံး"
# The device shape: six short lines cycling, blank line between each.
CYCLE = ["စစ်ပေးမယ်", "ဟုတ် ကိုကြီး", "စစ်မယ်",
         "စစ်နေတယ်", "ကိုကြီး", "ဟုတ်"]
WALL = "\n\n".join(CYCLE * 14)
GOOD = ("ဟုတ် ကိုကြီး — စစ်ပြီးပါပြီ။\n"
        "အခု run နေတဲ့ model က meta/muse-ember-1.1:free ပါ။\n"
        "Context window က 1048576 tokens ရှိပါတယ်။\n"
        "Eval harness ရှိပါတယ် — behavioural eval 27 cases ပါ။")


@contextlib.contextmanager
def verification_off():
    saved = config.AGENT_VERIFY_ENABLED
    config.AGENT_VERIFY_ENABLED = False
    try:
        yield
    finally:
        config.AGENT_VERIFY_ENABLED = saved


@contextlib.contextmanager
def quality_gate_off():
    # Isolate the guard: the Burmese quality retry must not consume
    # the second provider call these tests count.
    saved = os.environ.get("AI_AGENT_QUALITY_GATE")
    os.environ["AI_AGENT_QUALITY_GATE"] = "off"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("AI_AGENT_QUALITY_GATE", None)
        else:
            os.environ["AI_AGENT_QUALITY_GATE"] = saved


class FunctionTool:
    def __init__(self, fn):
        self.fn = fn


class FakeLocalLLM:
    """Local stub — a cloud turn must never touch it."""

    def __init__(self):
        self.log = []
        self._engine = None

    @property
    def loaded(self):
        return any(k == "load" for k, _ in self.log)

    def load(self):
        self.log.append(("load", None))


class SequenceTransport:
    """Replies in order, one per provider call; records every call.

    A reply that is an Exception instance is raised instead, to pin
    the guard's never-raise contract.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, body, headers, timeout=30):
        self.calls.append((url, body))
        reply = self.replies.pop(0) if self.replies else GOOD
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


class DetectorCase(unittest.TestCase):
    def test_device_wall_is_degenerate(self):
        self.assertTrue(_is_degenerate_repetition(WALL))

    def test_legit_distinct_list_is_not(self):
        text = "\n".join("item %d: value %d" % (i, i * 3)
                         for i in range(20))
        self.assertFalse(_is_degenerate_repetition(text))

    def test_code_block_repetition_is_not(self):
        text = ("ဒီ code ကို ကြည့်ပါ:\n```python\n"
                + "\n".join(["}"] * 30)
                + "\n```\nအပေါ်က block က ပုံမှန်ပါ။")
        self.assertFalse(_is_degenerate_repetition(text))

    def test_refrain_among_distinct_content_is_not(self):
        lines = ["မှတ်ချက် %d — အကြောင်းအရာ %d" % (i, i)
                 for i in range(15)]
        lines += ["ဟုတ် ကိုကြီး"] * 5
        self.assertFalse(_is_degenerate_repetition("\n".join(lines)))

    def test_just_under_thresholds_is_not(self):
        # Under the minimum line count, however repetitive.
        self.assertFalse(_is_degenerate_repetition(
            "\n".join(["စစ်မယ်"] * 11)))
        # Top line at 9 (< 10) and too few lines for the share rule.
        self.assertFalse(_is_degenerate_repetition(
            "\n".join(["စစ်မယ်"] * 9
                      + ["အချက် %d" % i for i in range(5)])))
        # Repeated share 12/20 = 60% (< 70%), top count 6 (< 10).
        self.assertFalse(_is_degenerate_repetition(
            "\n".join(["စစ်မယ်"] * 6 + ["ဟုတ်"] * 6
                      + ["အချက် %d" % i for i in range(8)])))

    def test_share_rule_fires_without_a_dominant_line(self):
        # No line reaches 10, but repeated lines are 14/20 = 70%.
        text = "\n".join(["စစ်မယ်"] * 7 + ["ဟုတ် ကိုကြီး"] * 7
                         + ["အချက် %d" % i for i in range(6)])
        self.assertTrue(_is_degenerate_repetition(text))

    def test_whitespace_variants_count_as_the_same_line(self):
        text = "\n".join(["ဟုတ်  ကိုကြီး", " ဟုတ် ကိုကြီး ",
                          "ဟုတ် ကိုကြီး"] * 4)
        self.assertTrue(_is_degenerate_repetition(text))

    def test_truncate_keeps_first_six_prose_lines(self):
        kept = [ln for ln in _truncate_degenerate(WALL).splitlines()
                if ln.strip()]
        self.assertEqual(kept, CYCLE)


class GuardBase:
    """Shared turn setup for the guard cases (not a test case itself)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="repetition-guard-"))
        self._saved_root = config.PROJECT_ROOT
        config.PROJECT_ROOT = self.tmp
        self.addCleanup(setattr, config, "PROJECT_ROOT", self._saved_root)
        self.store = SessionStore(self.tmp / "sessions.json")
        saved_factory = agent_mod.SessionStore
        agent_mod.SessionStore = lambda: self.store
        self.addCleanup(setattr, agent_mod, "SessionStore", saved_factory)
        self.km = KeyManager()
        if self.km.path.exists():
            self.km.path.unlink()
        self.km.add_key("openai", KEY_A, "alpha")
        cfg = self.km.load()
        cfg["prefer_cloud"] = True
        cfg["cost_ack"] = True
        self.km.save()
        self.km.set_mode("cloud")
        self.llm = FakeLocalLLM()

    def run_turn(self, replies, ask=ASK):
        transport = SequenceTransport(replies)
        be = AgentBackend(keys=self.km, net_state=lambda: "online",
                          http=transport)
        mode = AgentMode(self.llm, None)
        mode._tools = [FunctionTool(fn) for fn in ALL_TOOLS]
        mode._backend = be
        with verification_off(), quality_gate_off():
            out = mode.handle(ask)
        return out, transport, mode

    def stored_assistant_texts(self, mode):
        return [m.get("text") or "" for m in mode._messages
                if m.get("role") == "assistant"]

class GuardRetryCase(GuardBase, unittest.TestCase):
    def test_degenerate_then_clean_delivers_clean(self):
        out, t, mode = self.run_turn([WALL, GOOD])
        self.assertEqual(out, GOOD)
        self.assertEqual(len(t.calls), 2)   # exactly one retry
        self.assertEqual(self.stored_assistant_texts(mode)[-1], GOOD)

    def test_degenerate_twice_truncates_and_stores_truncated(self):
        out, t, mode = self.run_turn([WALL, WALL])
        self.assertEqual(len(t.calls), 2)   # bounded: never a loop
        self.assertTrue(out.startswith("စစ်ပေးမယ်"))
        self.assertIn("⚠️", out)
        kept = [ln for ln in out.splitlines()
                if ln.strip() and "⚠️" not in ln]
        self.assertEqual(kept, CYCLE)       # first 6 prose lines only
        stored = self.stored_assistant_texts(mode)[-1]
        self.assertEqual(stored, out)       # wall never stored
        self.assertNotIn(WALL, stored)

    def test_retry_raising_still_truncates(self):
        out, t, mode = self.run_turn(
            [WALL, RuntimeError("provider down")])
        self.assertIn("⚠️", out)
        self.assertEqual(self.stored_assistant_texts(mode)[-1], out)

    def test_normal_text_passes_through_untouched(self):
        out, t, mode = self.run_turn([GOOD])
        self.assertEqual(out, GOOD)         # byte-identical
        self.assertEqual(len(t.calls), 1)   # no retry spent


class _ScriptedStream:
    """``http_stream`` stand-in: one scripted SSE body per attempt."""

    def __init__(self, bodies):
        self.bodies = [list(b) for b in bodies]
        self.calls = []

    def __call__(self, url, payload, headers, timeout=None):
        self.calls.append((url, payload, headers))
        body = self.bodies[min(len(self.calls) - 1,
                                len(self.bodies) - 1)]
        for line in body:
            yield line


def _sse_body(text):
    """OpenAI-dialect SSE: the text in two deltas, then [DONE]."""
    half = len(text) // 2
    lines = []
    for chunk in (text[:half], text[half:]):
        lines.append("data: " + json.dumps(
            {"choices": [{"delta": {"content": chunk}}]}))
        lines.append("")
    lines.append("data: [DONE]")
    lines.append("")
    return lines


class StreamGuardCase(GuardBase, unittest.TestCase):
    """Release 35.1 streaming extension: the web UI's v2 path
    (_handle_cloud_stream) must guard the same final text — the
    ("end", ...) frame replaces the streamed buffer in the UI, and
    the stored transcript must never carry the wall, including a
    disconnect mid-wall (truncate-only there: no client, no retry).
    """

    def run_stream(self, stream_text, retry_replies):
        transport = SequenceTransport(retry_replies)
        be = AgentBackend(keys=self.km, net_state=lambda: "online",
                          http=transport)
        mode = AgentMode(self.llm, None)
        mode._tools = [FunctionTool(fn) for fn in ALL_TOOLS]
        mode._backend = be
        stub = _ScriptedStream([_sse_body(stream_text)])
        real = AB._http_stream
        AB._http_stream = stub
        try:
            with verification_off(), quality_gate_off():
                # The route's side of the contract, in route order.
                mode.begin_turn()
                mode._clear_turn_cache()
                mode._messages.append({"role": "user", "text": ASK})
                frames = list(mode._handle_cloud_stream())
        finally:
            AB._http_stream = real
        return frames, transport, mode

    def end_text(self, frames):
        ends = [p for k, p in frames if k == "end"]
        self.assertEqual(len(ends), 1, frames)
        return ends[0]

    def test_degenerate_stream_clean_retry_replaces_wall(self):
        frames, t, mode = self.run_stream(WALL, [GOOD])
        # The wall streamed as deltas (transient), but the end frame
        # — which the UI re-renders from — carries the clean retry.
        self.assertEqual(
            "".join(p for k, p in frames if k == "delta"), WALL)
        self.assertEqual(self.end_text(frames), GOOD)
        self.assertEqual(len(t.calls), 1)   # exactly one retry
        self.assertEqual(self.stored_assistant_texts(mode)[-1], GOOD)

    def test_degenerate_stream_twice_truncates_and_stores(self):
        frames, t, mode = self.run_stream(WALL, [WALL])
        end = self.end_text(frames)
        self.assertEqual(len(t.calls), 1)   # bounded: never a loop
        self.assertIn("⚠️", end)
        kept = [ln for ln in end.splitlines()
                if ln.strip() and "⚠️" not in ln]
        self.assertEqual(kept, CYCLE)       # first 6 prose lines only
        stored = self.stored_assistant_texts(mode)[-1]
        self.assertEqual(stored, end)       # wall never stored
        self.assertNotIn(WALL, stored)

    def test_normal_stream_passes_through_untouched(self):
        frames, t, mode = self.run_stream(GOOD, [])
        self.assertEqual(self.end_text(frames), GOOD)
        self.assertEqual(len(t.calls), 0)   # no retry spent
        self.assertEqual(self.stored_assistant_texts(mode)[-1], GOOD)

    def test_disconnect_mid_wall_stores_truncated_partial(self):
        transport = SequenceTransport([])
        be = AgentBackend(keys=self.km, net_state=lambda: "online",
                          http=transport)
        mode = AgentMode(self.llm, None)
        mode._tools = [FunctionTool(fn) for fn in ALL_TOOLS]
        mode._backend = be
        stub = _ScriptedStream([_sse_body(WALL)])
        real = AB._http_stream
        AB._http_stream = stub
        try:
            with verification_off(), quality_gate_off():
                mode.begin_turn()
                mode._clear_turn_cache()
                mode._messages.append({"role": "user", "text": ASK})
                gen = mode._handle_cloud_stream()
                seen = ""
                for kind, payload in gen:
                    if kind == "delta":
                        seen += payload
                        if seen == WALL:
                            break   # whole wall reached the client
                gen.close()         # client disconnects before "end"
        finally:
            AB._http_stream = real
        self.assertEqual(seen, WALL)
        self.assertEqual(len(transport.calls), 0)  # no retry spent
        stored = self.stored_assistant_texts(mode)[-1]
        self.assertIn("⚠️", stored)
        self.assertNotIn(WALL, stored)
        kept = [ln for ln in stored.splitlines()
                if ln.strip() and "⚠️" not in ln]
        self.assertEqual(kept, CYCLE)


if __name__ == "__main__":
    unittest.main()
