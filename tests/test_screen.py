"""R41 screen_look: bridge rendezvous, redaction, marker injection,
route auth/id/size. No phone, no network — the Launcher side is
played by threads and the Flask test client."""
from _harness import bootstrap

bootstrap()

import base64  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import struct  # noqa: E402
import threading  # noqa: E402
import unittest  # noqa: E402

from _harness import get_app  # noqa: E402
from core import auth  # noqa: E402
from core.agent_backend import AgentBackend, normalize  # noqa: E402
from tools import screen  # noqa: E402
from tools.screen import (  # noqa: E402
    BRIDGE, CaptureError, ScreenBridge, format_elements, parse_marker,
    pop_staged, screen_look, stage_image,
)

client = get_app().test_client()
TOKEN = "screen-test-token"


def png_bytes(width=1080, height=2400):
    ihdr = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
            + ihdr + b"\x00\x00\x00\x00")


SNAP = {
    "package": "com.example.app", "width": 1000, "height": 2000,
    "elements": [
        {"text": "မင်္ဂလာပါ", "cls": "TextView",
         "bounds": [0, 0, 1000, 200]},
        {"text": "OK", "cls": "Button", "clickable": True,
         "bounds": [400, 900, 600, 1100]},
        {"text": "hunter2-secret", "desc": "password hint",
         "cls": "EditText", "editable": True, "password": True,
         "bounds": [100, 400, 900, 500]},
    ],
}


def capture_in_thread(bridge=None, timeout=5.0):
    """Start request_capture on a thread; return (thread, box)."""
    bridge = bridge or BRIDGE
    box = {}

    def run():
        try:
            box["snap"] = bridge.request_capture(timeout=timeout)
        except Exception as e:  # noqa: BLE001 - asserted by caller
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    # Wait until the request is actually pending.
    for _ in range(200):
        if bridge.pending_id():
            break
        threading.Event().wait(0.01)
    return t, box


class TestBridge(unittest.TestCase):
    def test_rendezvous(self):
        bridge = ScreenBridge(timeout=5)
        t, box = capture_in_thread(bridge)
        request_id = bridge.poll_next(wait=1)
        self.assertTrue(request_id)
        self.assertTrue(bridge.submit_result(request_id, dict(SNAP)))
        t.join(5)
        self.assertEqual(box["snap"]["package"], "com.example.app")
        self.assertIsNone(bridge.pending_id())

    def test_poll_next_none_when_idle(self):
        self.assertIsNone(ScreenBridge().poll_next(wait=0))

    def test_timeout_names_accessibility(self):
        bridge = ScreenBridge(timeout=0.2)
        with self.assertRaises(CaptureError) as cm:
            bridge.request_capture()
        self.assertIn("Accessibility", str(cm.exception))
        self.assertIn("Launcher", str(cm.exception))
        self.assertIsNone(bridge.pending_id())

    def test_stale_and_second_result_dropped(self):
        bridge = ScreenBridge(timeout=5)
        t, box = capture_in_thread(bridge)
        request_id = bridge.poll_next(wait=1)
        self.assertFalse(bridge.submit_result("deadbeef", dict(SNAP)))
        self.assertTrue(bridge.submit_result(request_id, dict(SNAP)))
        self.assertFalse(bridge.submit_result(request_id, dict(SNAP)))
        t.join(5)
        self.assertIn("snap", box)

    def test_second_capture_fails_fast(self):
        bridge = ScreenBridge(timeout=5)
        t, box = capture_in_thread(bridge)
        with self.assertRaises(CaptureError):
            bridge.request_capture(timeout=0.2)
        bridge.submit_result(bridge.pending_id(), dict(SNAP))
        t.join(5)

    def test_launcher_error_surfaces(self):
        bridge = ScreenBridge(timeout=5)
        t, box = capture_in_thread(bridge)
        bridge.submit_result(bridge.pending_id(),
                             {"error": "accessibility service off"})
        t.join(5)
        self.assertIsInstance(box["error"], CaptureError)
        self.assertIn("accessibility service off", str(box["error"]))


class TestFormatting(unittest.TestCase):
    def test_password_never_shown(self):
        out = format_elements(SNAP["elements"], 1000, 2000)
        self.assertIn("[password field]", out)
        self.assertNotIn("hunter2-secret", out)
        self.assertNotIn("password hint", out)

    def test_coords_normalised_0_1000(self):
        out = format_elements(SNAP["elements"], 1000, 2000)
        self.assertIn("OK @(500,500)", out)
        self.assertIn("<tap>", out)

    def test_caps_and_truncation_stated(self):
        elements = [{"text": "item %d" % i, "clickable": True,
                     "bounds": [0, i * 10, 100, i * 10 + 5]}
                    for i in range(200)]
        out = format_elements(elements, 1000, 2000)
        self.assertIn("truncated", out)
        self.assertIn("200 elements", out)
        self.assertLessEqual(len(out), 6000 + 200)
        self.assertLessEqual(out.count("\n") + 1, 81)

    def test_invisible_and_duplicate_dropped(self):
        elements = [
            {"text": "A", "bounds": [0, 0, 10, 10]},
            {"text": "A", "bounds": [0, 0, 10, 10]},
            {"text": "B", "visible": False, "bounds": [0, 20, 10, 30]},
            {"text": "", "bounds": [0, 40, 10, 50]},
        ]
        out = format_elements(elements, 100, 100)
        self.assertEqual(out.count("A @"), 1)
        self.assertNotIn("B @", out)


class TestTool(unittest.TestCase):
    def run_tool(self, snap):
        t, box = {}, {}
        result = {}

        def tool():
            result["text"] = screen_look("ဘာရှိလဲ")

        th = threading.Thread(target=tool, daemon=True)
        th.start()
        for _ in range(200):
            if BRIDGE.pending_id():
                break
            threading.Event().wait(0.01)
        self.assertTrue(BRIDGE.submit_result(BRIDGE.pending_id(), snap))
        th.join(5)
        return result["text"]

    def test_text_first_marker_only_appended(self):
        snap = dict(SNAP, image_b64=base64.b64encode(png_bytes()).decode())
        text = self.run_tool(snap)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("Screen: com.example.app"))
        self.assertIn("[password field]", text)
        self.assertNotIn("hunter2-secret", text)
        image_id = parse_marker(text)
        self.assertTrue(image_id)
        self.assertEqual(lines[-1], "[[SCREEN_IMAGE:%s]]" % image_id)
        staged = pop_staged(image_id)
        self.assertEqual(staged[0], "image/png")
        self.assertIsNone(pop_staged(image_id))  # popped once only

    def test_no_image_no_marker(self):
        text = self.run_tool(dict(SNAP))
        self.assertIsNone(parse_marker(text))
        self.assertIn("No screenshot attached", text)

    def test_bad_image_no_marker(self):
        snap = dict(SNAP, image_b64=base64.b64encode(b"not an image").decode())
        text = self.run_tool(snap)
        self.assertIsNone(parse_marker(text))
        self.assertIn("could not be used", text)

    def test_timeout_error_string(self):
        old = BRIDGE.timeout
        BRIDGE.timeout = 0.2
        try:
            text = screen_look()
        finally:
            BRIDGE.timeout = old
        self.assertTrue(text.startswith("Error: screen capture failed"))
        self.assertIn("enable Accessibility", text)
        self.assertIn("Launcher", text)

    def test_staged_bounded_to_three(self):
        ids = [stage_image("image/png", png_bytes()) for _ in range(4)]
        self.assertIsNone(pop_staged(ids[0]))  # oldest evicted
        for image_id in ids[1:]:
            self.assertIsNotNone(pop_staged(image_id))

    def test_registered_as_tool_43(self):  # count updated R42
        from tools import ALL_TOOLS
        from tools.audit import _BASELINE_TOOLS
        self.assertEqual(len(ALL_TOOLS), 46)
        self.assertIn("screen_look", [t.__name__ for t in ALL_TOOLS])
        self.assertIn("screen_look", _BASELINE_TOOLS)
        self.assertEqual(len(_BASELINE_TOOLS), 46)


def backend_with_vision(providers):
    be = AgentBackend.__new__(AgentBackend)
    be.cloud_vision_providers = lambda: list(providers)
    return be


def transcript_with_marker(image_id):
    return [
        {"role": "user", "text": "screen မှာ ဘာရှိလဲ"},
        {"role": "tool_call", "tool": "screen_look", "args": {}},
        {"role": "tool_result", "tool": "screen_look",
         "text": "Elements:\n[1] OK @(500,500)\n"
                 "[[SCREEN_IMAGE:%s]]" % image_id},
    ]


class TestMarkerInjection(unittest.TestCase):
    def test_vision_route_attaches_image(self):
        image_id = stage_image("image/png", png_bytes())
        transcript = transcript_with_marker(image_id)
        messages = normalize(transcript)
        out, vision = backend_with_vision(["openai"]) \
            ._inject_screen_images(messages)
        self.assertEqual(vision, ["openai"])
        last = out[-1]
        self.assertEqual(last["role"], "user")
        parts = last["content"]
        self.assertEqual(parts[1]["type"], "image")
        self.assertEqual(parts[1]["mime"], "image/png")
        self.assertEqual(base64.b64decode(parts[1]["data"]), png_bytes())
        # Marker stripped from the tool text; transcript untouched
        # and holds no base64 anywhere.
        self.assertNotIn("SCREEN_IMAGE", json.dumps(out[:-1]))
        self.assertNotIn(parts[1]["data"], json.dumps(transcript))
        self.assertIn("SCREEN_IMAGE", transcript[-1]["text"])

    def test_text_only_route_strips_and_notes(self):
        image_id = stage_image("image/png", png_bytes())
        messages = normalize(transcript_with_marker(image_id))
        out, vision = backend_with_vision([])._inject_screen_images(messages)
        self.assertIsNone(vision)
        blob = json.dumps(out)
        self.assertNotIn("SCREEN_IMAGE", blob)
        self.assertNotIn(base64.b64encode(png_bytes()).decode(), blob)
        self.assertIn("text-only", out[-1]["content"])
        self.assertIsNone(pop_staged(image_id))  # discarded, not kept

    def test_old_marker_not_reprocessed(self):
        image_id = stage_image("image/png", png_bytes())
        transcript = transcript_with_marker(image_id) + [
            {"role": "assistant", "text": "OK ခလုတ် ရှိတယ်"},
            {"role": "user", "text": "နောက်ထပ် မေးမယ်"},
        ]
        messages = normalize(transcript)
        out, vision = backend_with_vision(["openai"]) \
            ._inject_screen_images(messages)
        self.assertIsNone(vision)
        self.assertEqual(out, messages)
        pop_staged(image_id)  # cleanup

    def test_expired_staged_image_noted(self):
        messages = normalize(transcript_with_marker("0123456789abcdef"))
        out, vision = backend_with_vision(["openai"]) \
            ._inject_screen_images(messages)
        self.assertIsNone(vision)
        self.assertIn("expired", out[-1]["content"])
        self.assertNotIn("SCREEN_IMAGE", json.dumps(out))

    def test_no_marker_untouched(self):
        messages = normalize([{"role": "user", "text": "hi"}])
        out, vision = backend_with_vision(["openai"]) \
            ._inject_screen_images(messages)
        self.assertIs(out, messages)
        self.assertIsNone(vision)


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.get(auth.ENV_TOKEN)
        os.environ[auth.ENV_TOKEN] = TOKEN
        self.addCleanup(self._restore)

    def _restore(self):
        if self._env is None:
            os.environ.pop(auth.ENV_TOKEN, None)
        else:
            os.environ[auth.ENV_TOKEN] = self._env

    @property
    def headers(self):
        return {"X-Agent-Token": TOKEN}

    def test_auth_required(self):
        self.assertEqual(client.get("/api/screen/next?wait=0").status_code,
                         401)
        r = client.post("/api/screen/result", json={"id": "x"})
        self.assertEqual(r.status_code, 401)

    def test_next_204_when_none(self):
        r = client.get("/api/screen/next?wait=0", headers=self.headers)
        self.assertEqual(r.status_code, 204)

    def test_next_and_result_rendezvous(self):
        t, box = capture_in_thread()
        r = client.get("/api/screen/next?wait=0", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        request_id = r.get_json()["id"]
        r = client.post("/api/screen/result", headers=self.headers,
                        json=dict(SNAP, id=request_id))
        self.assertEqual(r.status_code, 200)
        t.join(5)
        self.assertEqual(box["snap"]["package"], "com.example.app")

    def test_stale_id_409(self):
        r = client.post("/api/screen/result", headers=self.headers,
                        json=dict(SNAP, id="deadbeefdeadbeef"))
        self.assertEqual(r.status_code, 409)

    def test_bad_json_and_missing_id_400(self):
        r = client.post("/api/screen/result", headers=self.headers,
                        data=b"not json", content_type="application/json")
        self.assertEqual(r.status_code, 400)
        r = client.post("/api/screen/result", headers=self.headers,
                        json={"package": "x"})
        self.assertEqual(r.status_code, 400)

    def test_oversize_413(self):
        big = b'{"id": "x", "image_b64": "' + b"A" * (
            screen.MAX_RESULT_BYTES + 1) + b'"}'
        r = client.post("/api/screen/result", headers=self.headers,
                        data=big, content_type="application/json")
        self.assertEqual(r.status_code, 413)


if __name__ == "__main__":
    unittest.main()
