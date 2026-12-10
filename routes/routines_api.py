"""Voice routine reminder endpoints (Release 36).

The Launcher APK owns the clock and the speaker (screen-off playback
from Termux is impossible on the owner's HyperOS); this blueprint is
what it talks to:

  GET  /api/routines          effective schedule + next firing
  POST /api/routines/trigger  {kind} -> compose + synthesize -> WAV

Both sit behind the same app-level auth guard as every other /api
route (core.auth — neither path is exempt). Trigger failures are
JSON with an honest error: there is no template fallback line, by
the owner's decision, so a failed compose/TTS must reach the caller
as a failure, never as substitute speech.
"""
from __future__ import annotations

from flask import Blueprint, Response, jsonify

from core import routines
from core.log import get_logger
from core.voice_tts import VoiceUnavailable
from routes._helpers import json_body

log = get_logger("routes.routines")

bp = Blueprint("routines_api", __name__)


@bp.route("/api/routines", methods=["GET"])
def api_routines():
    # R37: the Launcher polls this every ~15 min; piggyback
    # pre-composition of a near firing so the bell-time trigger
    # returns instantly instead of composing for 10-60 s.
    try:
        routines.maybe_precompose()
    except Exception:
        log.warning("maybe_precompose failed", exc_info=True)
    return jsonify(routines.schedule_view())


@bp.route("/api/routines/trigger", methods=["POST"])
def api_routines_trigger():
    kind = (json_body().get("kind") or "").strip()
    if kind not in routines.KINDS:
        return jsonify({
            "error": f"kind required, one of: {', '.join(routines.KINDS)}",
        }), 400
    try:
        result = routines.fire(kind)
    except VoiceUnavailable as exc:
        return jsonify({"error": str(exc), "kind": kind}), 503
    except Exception as exc:
        # Compose/TTS failure: logged by routines.fire already; the
        # caller gets the reason, not a fabricated line.
        log.warning("routine trigger %s failed: %s", kind, exc)
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}", "kind": kind,
        }), 502
    resp = Response(result["wav"], mimetype="audio/wav")
    resp.headers["X-Routine-Kind"] = kind
    resp.headers["X-Routine-At"] = result["at"]
    return resp
