"""Screen-capture bridge endpoints (R41).

The Launcher APK owns the AccessibilityService; this blueprint is
what it talks to, over the same loopback + token channel as every
other /api route (app-level auth guard in core.auth — neither path
here is exempt):

  GET  /api/screen/next    long-poll (~25 s) for a capture request
                           -> 200 {"id": ...} | 204 (none pending)
  POST /api/screen/result  {"id", "package", "width", "height",
                            "elements": [...], "ocr_lines": [...],
                            "image_b64": "..."}  (or {"id", "error"})
                           -> 200 {"ok": true} | 409 stale id |
                              413 too large | 400 bad JSON

The snapshot lives in memory only (tools.screen.BRIDGE): elements
are handed to the waiting screen_look tool call, the screenshot is
staged for one backend injection, and nothing is written to disk.
"""
from __future__ import annotations

import json

from flask import Blueprint, jsonify, request

from core.log import get_logger
from tools.screen import BRIDGE, MAX_RESULT_BYTES

log = get_logger("routes.screen")

bp = Blueprint("screen_api", __name__)

_LONG_POLL_MAX = 25.0


@bp.route("/api/screen/next", methods=["GET"])
def api_screen_next():
    # wait is capped server-side; the Launcher sends no parameter and
    # gets the full ~25 s. Tests pass wait=0 for an instant answer.
    try:
        wait = float(request.args.get("wait", _LONG_POLL_MAX))
    except (TypeError, ValueError):
        wait = _LONG_POLL_MAX
    wait = max(0.0, min(_LONG_POLL_MAX, wait))
    request_id = BRIDGE.poll_next(wait=wait)
    if request_id is None:
        return "", 204
    return jsonify({"id": request_id})


@bp.route("/api/screen/result", methods=["POST"])
def api_screen_result():
    raw = request.get_data(cache=False) or b""
    if len(raw) > MAX_RESULT_BYTES:
        return jsonify({"error": "result too large",
                        "max_bytes": MAX_RESULT_BYTES}), 413
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else None
    except (ValueError, UnicodeDecodeError):
        payload = None
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON object body required"}), 400
    request_id = payload.get("id")
    if not isinstance(request_id, str) or not request_id:
        return jsonify({"error": "id required"}), 400
    elements = payload.get("elements")
    if elements is not None and not isinstance(elements, list):
        return jsonify({"error": "elements must be a list"}), 400
    image_b64 = payload.get("image_b64")
    if image_b64 is not None and not isinstance(image_b64, str):
        return jsonify({"error": "image_b64 must be a string"}), 400
    if not BRIDGE.submit_result(request_id, payload):
        # Stale or foreign id: the capture it answers is no longer
        # (or never was) pending. Drop it — never stage it.
        return jsonify({"error": "stale or unknown id"}), 409
    return jsonify({"ok": True})
