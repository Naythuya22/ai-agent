"""Screen-look tool (R41): read-only view of the phone screen.

Text-first, by design. The Launcher APK (AccessibilityService,
read-only: no gestures) captures two layers and POSTs them to
``/api/screen/result`` (routes/screen_api.py):

  1. the accessibility UI-tree as a flat element list — exact text
     (Burmese included), coordinates normalised to 0-1000, password
     nodes redacted before they ever reach this module's output;
  2. optionally a downscaled screenshot (JPEG/PNG, base64).

``screen_look`` returns layer 1 as formatted text. The screenshot is
NOT returned inline (tool results are text): it is staged in memory
only (max 3, popped once, never written to disk or transcript) and a
``[[SCREEN_IMAGE:<id>]]`` marker is appended as the last line. The
cloud backend (core/agent_backend.py) decides at send time whether
the routed model can read images: vision-capable -> the marker
becomes a synthetic user message carrying the canonical image part;
text-only -> the marker is stripped and a note says so, so the model
reasons from the element list and does not guess at pixels.

Nothing here taps, swipes, types, or reads any other app's data
beyond what the Launcher's accessibility tree exposes.
"""
from __future__ import annotations

import base64
import secrets
import struct
import threading
import time

# Match the upload gate in routes/chat.py (IMAGE_MAX_BYTES).
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_DIMENSION = 4096
# Whole POST /api/screen/result body ceiling (base64 inflates the
# image by ~4/3, plus the element list).
MAX_RESULT_BYTES = 8 * 1024 * 1024
MAX_ELEMENTS = 80
MAX_CHARS = 6000
MARKER_PREFIX = "[[SCREEN_IMAGE:"
MARKER_SUFFIX = "]]"

# How long screen_look waits for the Launcher to answer. The
# Launcher long-polls /api/screen/next for ~25 s at a time, so this
# must comfortably cover one poll cycle plus the capture itself.
CAPTURE_TIMEOUT = 35.0


class CaptureError(Exception):
    """Capture failed in a way the owner can act on."""


def sniff_image(data: bytes) -> tuple[str, int, int]:
    """Validate PNG/JPEG magic + read dimensions from the header.

    Returns (mime, width, height). Raises CaptureError otherwise.
    Header-only parsing: no decoder, no third-party dependency, so
    it runs identically in Termux and CI.
    """
    if not data:
        raise CaptureError("empty capture")
    if len(data) > MAX_IMAGE_BYTES:
        raise CaptureError(
            f"capture too large ({len(data)} bytes > {MAX_IMAGE_BYTES})")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        if len(data) < 24 or data[12:16] != b"IHDR":
            raise CaptureError("truncated PNG header")
        width, height = struct.unpack(">II", data[16:24])
        mime = "image/png"
    elif data[:2] == b"\xff\xd8":
        width = height = 0
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                raise CaptureError("corrupt JPEG segment")
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):  # SOF0/1/2
                height, width = struct.unpack(">HH", data[i + 5:i + 9])
                break
            seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
            if seg_len < 2:
                raise CaptureError("corrupt JPEG segment length")
            i += 2 + seg_len
        if not width:
            raise CaptureError("JPEG size segment not found")
        mime = "image/jpeg"
    else:
        raise CaptureError("capture is not PNG or JPEG")
    if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION):
        raise CaptureError(f"capture dimensions out of range: {width}x{height}")
    return mime, width, height


class ScreenBridge:
    """Request/result rendezvous between the tool and the Launcher.

    Tool side: ``request_capture()`` blocks until the Launcher posts
    a result or the timeout fires. Launcher side: ``poll_next()``
    long-polls for a pending request id, ``submit_result()`` hands
    the snapshot back. One capture at a time; a second request while
    one is pending fails fast instead of queueing stale screenshots.
    Results whose id does not match the pending request (stale or
    foreign) are dropped.
    """

    def __init__(self, timeout: float = CAPTURE_TIMEOUT):
        self.timeout = timeout
        self._cond = threading.Condition()
        self._pending_id: str | None = None
        self._result: dict | None = None
        self._launcher_seen_at: float | None = None

    # -- Launcher side -------------------------------------------------
    def poll_next(self, wait: float = 25.0) -> str | None:
        """Long-poll: return the pending request id, else None.

        Waits up to ``wait`` seconds for a request to appear so the
        Launcher does not busy-poll; returns immediately when one is
        already pending.
        """
        deadline = time.monotonic() + max(0.0, wait)
        with self._cond:
            self._launcher_seen_at = time.monotonic()
            while self._pending_id is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
                self._launcher_seen_at = time.monotonic()
            return self._pending_id

    def submit_result(self, request_id: str, payload: dict) -> bool:
        """Accept a snapshot for the pending request. False = stale."""
        with self._cond:
            if not request_id or request_id != self._pending_id:
                return False
            if self._result is not None:
                return False  # already answered; a second post is stale
            self._result = payload if isinstance(payload, dict) else {}
            self._cond.notify_all()
            return True

    def pending_id(self) -> str | None:
        with self._cond:
            return self._pending_id

    def launcher_alive(self, max_age: float = 60.0) -> bool:
        with self._cond:
            seen = self._launcher_seen_at
        return seen is not None and (time.monotonic() - seen) <= max_age

    # -- Tool side -----------------------------------------------------
    def request_capture(self, timeout: float | None = None) -> dict:
        wait = self.timeout if timeout is None else timeout
        with self._cond:
            if self._pending_id is not None:
                raise CaptureError("a screen capture is already in progress")
            request_id = secrets.token_hex(8)
            self._pending_id = request_id
            self._result = None
            self._cond.notify_all()  # wake a long-polling Launcher
            deadline = time.monotonic() + wait
            try:
                while self._result is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise CaptureError(
                            "Launcher did not answer in time — enable "
                            "Accessibility for the ညီ Launcher app "
                            "(Settings → Accessibility → Downloaded apps "
                            "→ ညီ Launcher → on), make sure the Launcher "
                            "is running, then try again")
                    self._cond.wait(remaining)
                result = self._result
            finally:
                self._pending_id = None
                self._result = None
        error = result.get("error")
        if error:
            raise CaptureError(str(error)[:300])
        return result


# The one bridge the tool and the routes share.
BRIDGE = ScreenBridge()

# Staged screenshots awaiting backend injection, keyed by marker id.
# Memory only, bounded: only the newest few survive; screenshots are
# sensitive and must not accumulate on disk or in memory.
_STAGED: dict[str, tuple[str, bytes]] = {}
_STAGED_ORDER: list[str] = []
_STAGED_MAX = 3
_STAGED_LOCK = threading.Lock()


def stage_image(mime: str, data: bytes) -> str:
    image_id = secrets.token_hex(8)
    with _STAGED_LOCK:
        _STAGED[image_id] = (mime, data)
        _STAGED_ORDER.append(image_id)
        while len(_STAGED_ORDER) > _STAGED_MAX:
            _STAGED.pop(_STAGED_ORDER.pop(0), None)
    return image_id


def pop_staged(image_id: str) -> tuple[str, bytes] | None:
    """Backend injection pops exactly once; replay gets nothing."""
    with _STAGED_LOCK:
        if image_id in _STAGED_ORDER:
            _STAGED_ORDER.remove(image_id)
        return _STAGED.pop(image_id, None)


def _clean(s, cap: int = 120) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= cap else s[:cap - 1] + "…"


def _bounds(el: dict) -> tuple:
    b = el.get("bounds") or (0, 0, 0, 0)
    try:
        left, top, right, bottom = (int(b[0]), int(b[1]),
                                    int(b[2]), int(b[3]))
    except (TypeError, ValueError, IndexError):
        return (0, 0, 0, 0)
    return (left, top, right, bottom)


def format_elements(elements, width: int, height: int,
                    max_elements: int = MAX_ELEMENTS,
                    max_chars: int = MAX_CHARS) -> str:
    """Structured element list a text-only model can reason over.

    Rules: invisible nodes dropped; password nodes shown as
    ``[password field]`` with NO text ever (the value, the hint and
    the description are all withheld); empty non-clickable nodes
    dropped; duplicates (same label+bounds) collapsed; reading order
    top-to-bottom, left-to-right; hard caps with an honest
    truncation note so the model knows the list is partial.
    Coordinates are centre points normalised to 0-1000.
    """
    seen = set()
    rows = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        if el.get("visible") is False:
            continue
        password = bool(el.get("password"))
        if password:
            label = "[password field]"
        else:
            label = _clean(el.get("text")) or _clean(el.get("desc"))
            if not label and not (el.get("clickable")
                                  or el.get("editable")):
                continue
        bounds = _bounds(el)
        key = (label, bounds, bool(el.get("clickable")))
        if key in seen:
            continue
        seen.add(key)
        left, top, right, bottom = bounds
        cx = int((left + right) / 2 * 1000 / width) if width else 0
        cy = int((top + bottom) / 2 * 1000 / height) if height else 0
        cx = max(0, min(1000, cx))
        cy = max(0, min(1000, cy))
        flags = []
        if el.get("clickable"):
            flags.append("tap")
        if el.get("editable"):
            flags.append("input")
        if el.get("checked") is not None:
            flags.append("checked" if el.get("checked") else "unchecked")
        if el.get("enabled") is False:
            flags.append("disabled")
        cls = _clean(el.get("cls"), 40)
        rows.append((top, left,
                     f"{label or '(no label)'} @({cx},{cy})"
                     + (f" <{','.join(flags)}>" if flags else "")
                     + (f" {cls}" if cls else "")))
    rows.sort(key=lambda r: (r[0], r[1]))
    total = len(rows)
    lines = [f"[{i + 1}] {r[2]}" for i, r in enumerate(rows[:max_elements])]
    out = "\n".join(lines)
    truncated = total > max_elements
    if len(out) > max_chars:
        out = out[:max_chars].rsplit("\n", 1)[0]
        truncated = True
    if truncated:
        shown = out.count("\n") + 1 if out else 0
        out += (f"\n… (truncated: showing {shown} of {total} elements — "
                "the list is partial, do not assume unlisted items "
                "are absent)")
    return out


def format_snapshot(snap: dict) -> str:
    """Text layers of one snapshot (image handled by the caller)."""
    width = int(snap.get("width") or 0)
    height = int(snap.get("height") or 0)
    parts = [f"Screen: {_clean(snap.get('package'), 80) or 'unknown app'}"
             f" ({width}x{height})"]
    elements = format_elements(snap.get("elements"), width, height)
    parts.append("Elements:\n" + elements if elements
                 else "Elements: (UI tree empty — canvas/image app?)")
    ocr = snap.get("ocr_lines") or []
    if ocr:
        lines = [_clean(line, 200) for line in list(ocr)[:60]]
        lines = [line for line in lines if line]
        if lines:
            parts.append("OCR text (may contain errors):\n"
                         + "\n".join(lines))
    return "\n".join(parts)


def parse_marker(text: str) -> str | None:
    """Extract the staged image id from a tool result, if present."""
    start = (text or "").find(MARKER_PREFIX)
    if start < 0:
        return None
    start += len(MARKER_PREFIX)
    end = text.find(MARKER_SUFFIX, start)
    if end < 0:
        return None
    image_id = text[start:end].strip()
    return image_id or None


def screen_look(question: str = "") -> str:
    """Look at the phone screen right now (read-only).

    Use when the owner asks what is on the screen, or a task needs
    the current visual state and no other tool can report it. You
    get the UI-element list as text (labels, positions 0-1000,
    tap/input flags); when the current model can read images, a
    screenshot is attached as well. Describe only what is actually
    in the element list / screenshot — never guess at content that
    is not shown, and say plainly when the list was truncated.

    Safety rule, no exceptions: if a password, OTP code, PIN, or
    banking/payment detail is visible, STOP, tell the owner such
    content is on screen, and do not read it out, copy it, or act
    on it. This tool only looks — it cannot tap, swipe, or type.
    """
    try:
        snap = BRIDGE.request_capture()
    except CaptureError as e:
        return f"Error: screen capture failed — {e}"
    except Exception as e:  # tool contract: errors are strings
        return f"Error: screen capture failed — {type(e).__name__}: {e}"
    text = format_snapshot(snap)
    image_b64 = snap.get("image_b64") or ""
    if image_b64:
        try:
            data = base64.b64decode(image_b64, validate=True)
            mime, _w, _h = sniff_image(data)
        except Exception as e:
            return (text + "\n(Screenshot was captured but could not "
                    f"be used: {e}. Reason from the element list.)")
        image_id = stage_image(mime, data)
        # Marker ONLY appended, as the last line: the backend
        # decides whether the routed model may see the image.
        return text + f"\n{MARKER_PREFIX}{image_id}{MARKER_SUFFIX}"
    return text + ("\n(No screenshot attached — reason from the "
                   "element list above.)")


ALL_TOOLS = [screen_look]
