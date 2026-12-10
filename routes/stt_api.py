"""Speech-to-text endpoints (Release 39).

  GET  /api/stt/status    model present?
  POST /api/stt/download  one-time 78 MB model fetch (sha256-verified)
  POST /api/stt           WAV body -> {"text": ...}

All behind the app-level auth guard like every /api route. The
Launcher bridge records 16 kHz mono and posts the WAV with the same
X-Agent-Token; the web UI posts its own recording the same way.
Failures are honest JSON: 400 bad audio, 503 model/runtime missing
(with the fix in the message), 502 inference failure. There is no
cloud fallback — on-device only, by the owner's decision.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from core import stt
from core.log import get_logger

log = get_logger("routes.stt")

bp = Blueprint("stt_api", __name__)


@bp.route("/api/stt/status", methods=["GET"])
def api_stt_status():
    return jsonify(stt.status())


@bp.route("/api/stt/download", methods=["POST"])
def api_stt_download():
    try:
        return jsonify(stt.download_model())
    except stt.SttUnavailable as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        log.warning("STT model download failed: %s", exc)
        return jsonify(
            {"error": f"download failed: {type(exc).__name__}: {exc}"}), 502


@bp.route("/api/stt", methods=["POST"])
def api_stt():
    data = request.get_data(cache=False)
    if len(data) > stt.MAX_WAV_BYTES:
        return jsonify({
            "error": f"audio too large (max {stt.MAX_WAV_BYTES} bytes)",
        }), 413
    try:
        text = stt.transcribe_wav(data)
    except stt.SttBadAudio as exc:
        return jsonify({"error": str(exc)}), 400
    except stt.SttUnavailable as exc:
        return jsonify({"error": str(exc), "available": False}), 503
    except Exception as exc:
        log.warning("STT inference failed: %s", exc, exc_info=True)
        return jsonify(
            {"error": f"{type(exc).__name__}: {exc}"}), 502
    return jsonify({"text": text})
