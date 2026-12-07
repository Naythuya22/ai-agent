"""Code-mode project preview: a loopback static server on its own origin.

The point of the feature is isolation — the previewed game must run in a
different origin from the app so it cannot read the app's token. These tests
pin that down: serving, MIME types, the path jail, the host guard, the port
rules, and the lifecycle API.
"""
from __future__ import annotations

import http.client
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _harness import bootstrap, get_app

bootstrap()
app = get_app()
client = app.test_client()

from routes import preview  # noqa: E402


def _mkproject(files: dict) -> Path:
    root = Path(tempfile.mkdtemp(prefix="preview-proj-"))
    for name, content in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root


def _req(port: int, path: str, host: str | None = None):
    """(status, headers dict, body bytes) — raw, so a traversal path and a
    spoofed Host reach the server unmodified."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = {"Host": host} if host is not None else {}
        conn.request("GET", path, headers=headers)
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()


class PreviewServerTest(unittest.TestCase):
    def setUp(self):
        preview.stop()
        self.root = _mkproject({
            "index.html": "<h1>game</h1>",
            "js/app.js": "console.log(1)",
        })

    def tearDown(self):
        preview.stop()

    def _start(self, **kw):
        payload, code = preview.start(self.root, kw.pop("port", 0), **kw)
        self.assertEqual(code, 200, payload)
        return payload

    def test_serves_index_with_no_store(self):
        payload = self._start()
        status, headers, body = _req(payload["port"], "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        self.assertIn("game", body.decode())
        self.assertEqual(headers.get("cache-control"), "no-store")

    def test_mime_types_for_js_mjs_wasm(self):
        (self.root / "m.mjs").write_text("export default 1")
        (self.root / "game.wasm").write_bytes(b"\x00asm")
        payload = self._start()
        port = payload["port"]
        status, headers, _ = _req(port, "/js/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers.get("content-type", ""))
        _, headers, _ = _req(port, "/m.mjs")
        self.assertIn("javascript", headers.get("content-type", ""))
        _, headers, _ = _req(port, "/game.wasm")
        self.assertIn("application/wasm", headers.get("content-type", ""))

    def test_symlink_escape_is_not_served(self):
        outside = self.root.parent / "outside-preview-secret.txt"
        outside.write_text("secret")
        (self.root / "link.txt").symlink_to(outside)
        try:
            payload = self._start()
            status, _, body = _req(payload["port"], "/link.txt")
            self.assertEqual(status, 404)
            self.assertNotIn(b"secret", body)
        finally:
            outside.unlink(missing_ok=True)

    def test_dns_rebinding_host_is_refused(self):
        payload = self._start()
        status, _, _ = _req(payload["port"], "/", host="evil.example.com")
        self.assertEqual(status, 403)
        status, _, _ = _req(payload["port"], "/", host="localhost")
        self.assertEqual(status, 200)

    def test_isolate_adds_coop_coep(self):
        payload = self._start(isolate=True)
        _, headers, _ = _req(payload["port"], "/")
        self.assertEqual(headers.get("cross-origin-opener-policy"), "same-origin")
        self.assertEqual(headers.get("cross-origin-embedder-policy"),
                         "require-corp")

    def test_reserved_and_privileged_ports_refused(self):
        payload, code = preview.start(self.root, 8080)
        self.assertEqual(code, 400)
        self.assertFalse(payload["ok"])
        payload, code = preview.start(self.root, 80)
        self.assertEqual(code, 400)

    def test_same_start_is_idempotent_and_stop_works(self):
        first = self._start()
        second = self._start()
        self.assertTrue(second.get("already_running"))
        self.assertEqual(first["port"], second["port"])
        self.assertTrue(preview.status()["running"])
        self.assertTrue(preview.stop())
        self.assertFalse(preview.status()["running"])
        self.assertFalse(preview.stop())

    def test_api_start_status_stop(self):
        with mock.patch.object(preview, "_resolve_root",
                               return_value=(self.root, None)):
            r = client.post("/api/preview/start", json={})
            self.assertEqual(r.status_code, 200)
            body = r.get_json()
            self.assertTrue(body["running"])
            self.assertTrue(body["url"].startswith("http://127.0.0.1:"))
            r2 = client.get("/api/preview/status")
            self.assertEqual(r2.get_json()["port"], body["port"])
            r3 = client.post("/api/preview/stop")
            self.assertTrue(r3.get_json()["ok"])
            self.assertFalse(client.get("/api/preview/status")
                             .get_json()["running"])

    def test_api_start_without_project_is_400(self):
        with mock.patch.object(preview, "_resolve_root",
                               return_value=(None, "no active project")):
            r = client.post("/api/preview/start", json={})
            self.assertEqual(r.status_code, 400)
            self.assertFalse(r.get_json()["ok"])


if __name__ == "__main__":
    unittest.main()
