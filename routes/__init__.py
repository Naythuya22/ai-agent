"""Flask blueprints — route modules for the ai-agent server.

Each module here owns a self-contained slice of the HTTP API. Shared
runtime state lives in `_state`, shared pure helpers in `_helpers`.
`server.py` stays a thin entry point that registers these and runs the app.

Routes are declared with full paths (no `url_prefix`) so the route table can
be grepped end-to-end and cannot drift through double-prefixing.
"""
from __future__ import annotations

from routes import (
    safety,
    pwa,
    openai_compat,
    chat,
    memory_api,
    sessions_api,
    code,
    files,
    preview,
    skills_api,
    settings_api,
    terminal,
    video_api,
    routines_api,
    stt_api,
    screen_api,
)
from core import auth

# Registration order is irrelevant to routing (rules are matched by URL), but
# kept in the same order the routes were originally declared in server.py.
BLUEPRINTS = (
    safety.bp,
    pwa.bp,
    openai_compat.bp,
    chat.bp,
    memory_api.bp,
    sessions_api.bp,
    code.bp,
    files.bp,
    preview.bp,
    skills_api.bp,
    settings_api.bp,
    terminal.bp,
    video_api.bp,
    routines_api.bp,
    stt_api.bp,
    screen_api.bp,
)

__all__ = ["BLUEPRINTS", "register"]


def register(app) -> None:
    """Attach every blueprint plus the app-level hooks to `app`."""
    # Both hooks live on the app (not a blueprint) on purpose: a blueprint
    # hook only fires for that blueprint's own requests. Auth runs first so
    # an unauthenticated caller never reaches the thermal guard.
    app.before_request(auth.auth_guard)
    app.before_request(safety.safety_guard)
    for bp in BLUEPRINTS:
        app.register_blueprint(bp)
