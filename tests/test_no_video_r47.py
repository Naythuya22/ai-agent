"""R47 — video feature removed permanently (owner decision).

The Google Flow handoff copied prompts to the clipboard, which kept
popping up on the phone. Tools, route, settings gate and PWA wiring
are all gone; this test pins that they stay gone.

Run:  sh tests/run.sh -p "test_no_video_r47.py"
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from _harness import bootstrap

bootstrap()

ROOT = Path(__file__).resolve().parent.parent
VIDEO_TOOLS = ("prepare_video", "video_status", "import_video")


class VideoRemoved(unittest.TestCase):
    def test_tools_gone_and_count_51(self):
        from tools import ALL_TOOLS
        names = [t.__name__ for t in ALL_TOOLS]
        self.assertEqual(len(names), 51)
        for name in VIDEO_TOOLS:
            self.assertNotIn(name, names)

    def test_modules_gone(self):
        self.assertIsNone(importlib.util.find_spec("tools.video"))
        self.assertIsNone(importlib.util.find_spec("routes.video_api"))
        self.assertFalse((ROOT / "tools" / "video.py").exists())
        self.assertFalse((ROOT / "routes" / "video_api.py").exists())

    def test_no_tiers_or_audit_baseline(self):
        from core import judgment
        from tools.audit import _BASELINE_TOOLS
        for name in VIDEO_TOOLS:
            self.assertNotIn(name, judgment.TOOL_TIERS)
            self.assertNotIn(name, _BASELINE_TOOLS)
        self.assertEqual(len(_BASELINE_TOOLS), 51)

    def test_no_settings_or_pwa_wiring(self):
        from core.key_manager import KeyManager
        self.assertFalse(hasattr(KeyManager, "video_provider"))
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("set-video-provider", html)
        self.assertNotIn("[video:", html)
        self.assertNotIn("/api/video/", html)


if __name__ == "__main__":
    unittest.main()
