"""On-demand static preview server for a Code-mode project.

Why its own port and not a Flask route: the file being previewed is HTML/JS
the agent wrote, and serving it on the app's own origin would let it call the
token-protected API with the token the page holds in localStorage. A server
bound to 127.0.0.1 on a *different* port is a different origin, so the preview
can run untrusted-ish game code without ever seeing the app's token. It is
also loopback-only, so nothing on the LAN can reach it.

The server is root-jailed to one project with tools._fs_guard.is_safe_path —
a `..` segment or a symlink planted inside the project cannot walk out — and
it refuses any request whose Host header names something other than loopback
(the DNS-rebinding guard). One server runs at a time; starting a different
root/port restarts it.

The UI starts it before showing the game in the Code-mode iframe, and stops
it when that frame is closed. The API is behind the normal shared-secret auth.
"""
from __future__ import annotations

import http.server
import mimetypes
import threading
from pathlib import Path

from flask import Blueprint, jsonify, request

from core import projects as projects_store
from core.log import get_logger
from tools._fs_guard import is_safe_path

log = get_logger("routes.preview")

bp = Blueprint("preview", __name__)

# 8090 is the documented default; keep clear of the app's own bridge (8080)
# and the ttyd terminal (8081), which must never be shadowed or stopped by a
# preview bind.
DEFAULT_PORT = 8090
RESERVED_PORTS = {8080, 8081}

# WASM games (pygbag, three.js loaders) need these spellings registered; some
# Python builds still answer .wasm as application/octet-stream, which breaks
# WebAssembly.instantiateStreaming.
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")

_lock = threading.Lock()
_state = {"httpd": None, "thread": None, "root": None, "port": None,
          "isolate": False}


# ── project resolution ─────────────────────────────────────────────────────

def _resolve_root(pid):
    """(project root Path, error text). Mirrors routes/files._resolve_root.

    A blank id means "the active project", which is what the UI sends.
    """
    pid = (pid or "").strip()
    proj = projects_store.get(pid) if pid else projects_store.get_active()
    if not isinstance(proj, dict):
        return None, "project not found" if pid else "no active project"
    try:
        root = Path(proj.get("path") or "").expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None, "invalid project path"
    if not root.exists() or not root.is_dir():
        return None, f"project path missing: {root}"
    return root, None


# ── request handler ───────────────────────────────────────────────────────

def _make_handler(root: Path, isolate: bool):
    """A SimpleHTTPRequestHandler subclass jailed to `root`.

    `isolate` turns on COOP/COEP, which pygbag's threaded WASM runtime needs
    for SharedArrayBuffer; it is opt-in because CORP/CORS-exempt CDN assets
    can stop loading when COEP is on.
    """
    root_str = str(root)

    class PreviewHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=root_str, **kwargs)

        def _host_ok(self) -> bool:
            """Only names that mean loopback may reach the server.

            A page on evil.example.com can be rebound to 127.0.0.1; its Host
            header still says evil.example.com, so this check stops it from
            reading the project.
            """
            host = (self.headers.get("Host") or "").strip()
            if not host:
                return False
            if host.startswith("["):              # [::1]:8090
                name = host[1:host.find("]")] if "]" in host else host[1:]
            elif host.count(":") == 1:            # 127.0.0.1:8090
                name = host.rsplit(":", 1)[0]
            else:                                 # bare IPv6 or no port
                name = host
            return name.strip("[]").lower() in {"127.0.0.1", "localhost", "::1"}

        def translate_path(self, path):
            target = super().translate_path(path)
            if not is_safe_path(target, root_str):
                # A path that escapes the project (traversal, symlink) is
                # answered as missing rather than executed anywhere.
                return str(root / "__preview_forbidden__")
            return target

        def _guarded(self, handler):
            if not self._host_ok():
                self.send_error(403, "forbidden host")
                return
            handler()

        def do_GET(self):
            self._guarded(super().do_GET)

        def do_HEAD(self):
            self._guarded(super().do_HEAD)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if isolate:
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
            super().end_headers()

        def log_message(self, fmt, *args):
            log.debug("preview %s " + fmt, self.address_string(), *args)

    return PreviewHandler


# ── lifecycle (also used directly by the tests) ───────────────────────────

def _snapshot_locked() -> dict:
    running = _state["httpd"] is not None
    port = _state["port"]
    return {
        "running": running,
        "port": port,
        "root": _state["root"],
        "isolate": bool(_state["isolate"]),
        "url": f"http://127.0.0.1:{port}/" if running else None,
    }


def _port_ok(port: int) -> bool:
    if port == 0:
        return True
    return 1024 <= port <= 65535 and port not in RESERVED_PORTS


def _stop_locked() -> bool:
    httpd = _state["httpd"]
    thread = _state["thread"]
    _state.update(httpd=None, thread=None, root=None, port=None,
                  isolate=False)
    if httpd is not None:
        try:
            httpd.shutdown()
        except Exception:
            pass
        try:
            httpd.server_close()
        except Exception:
            pass
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    return httpd is not None


def start(root, port: int = DEFAULT_PORT, isolate: bool = False):
    """Start (or restart) the preview server. Returns (payload, http status).

    `port=0` lets the OS pick a free port; the chosen one comes back in the
    payload, so the caller never has to guess.
    """
    try:
        root = Path(root).expanduser().resolve()
    except (OSError, RuntimeError, ValueError, TypeError):
        return {"ok": False, "error": "invalid project path"}, 400
    if not root.is_dir():
        return {"ok": False, "error": f"not a directory: {root}"}, 400
    try:
        port = int(port)
    except (TypeError, ValueError):
        return {"ok": False, "error": "port must be an integer"}, 400
    if not _port_ok(port):
        return {"ok": False, "error": f"port not allowed: {port}"}, 400

    with _lock:
        if _state["httpd"] is not None:
            same = (_state["root"] == str(root)
                    and _state["isolate"] == bool(isolate)
                    and (port == 0 or port == _state["port"]))
            if same:
                out = _snapshot_locked()
                out["already_running"] = True
                return {"ok": True, **out}, 200
            _stop_locked()
        try:
            httpd = http.server.ThreadingHTTPServer(
                ("127.0.0.1", port), _make_handler(root, bool(isolate)))
        except OSError as e:
            return ({"ok": False,
                     "error": f"cannot bind 127.0.0.1:{port}: {e}"}, 409)
        httpd.daemon_threads = True
        actual = httpd.server_address[1]
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True, name="preview-server",
        )
        thread.start()
        _state.update(httpd=httpd, thread=thread, root=str(root),
                      port=actual, isolate=bool(isolate))
        return {"ok": True, **_snapshot_locked()}, 200


def stop() -> bool:
    """Stop the server if running. True when one was actually stopped."""
    with _lock:
        return _stop_locked()


def status() -> dict:
    with _lock:
        return _snapshot_locked()


# ── HTTP API (protected by the app-wide auth guard) ───────────────────────

@bp.route("/api/preview/start", methods=["POST"])
def api_preview_start():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        body = {}
    root, err = _resolve_root(body.get("project"))
    if err:
        return jsonify({"ok": False, "error": err}), 400
    payload, code = start(root, body.get("port", DEFAULT_PORT),
                          bool(body.get("isolate", False)))
    return jsonify(payload), code


@bp.route("/api/preview/stop", methods=["POST"])
def api_preview_stop():
    was_running = stop()
    return jsonify({"ok": True, "was_running": was_running})


@bp.route("/api/preview/status", methods=["GET"])
def api_preview_status():
    return jsonify({"ok": True, **status()})
