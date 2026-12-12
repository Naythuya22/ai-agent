"""Team brief tools (R48) — team memory auto-sync.

team_brief_sync   — pull team-brief.md from the configured GitHub
                    raw URL (https) and import its
                    decision/state/rule/correction items into gated
                    long-term memory as ACTIVE owner-evidence
                    entries. Falls back to the local Downloads file
                    when fetching fails or no URL is set. Also runs
                    automatically once a day at wake time when a
                    URL is explicitly configured. Re-syncing adds
                    no duplicates; corrections kill the superseded
                    entry; credential-bearing items are refused.
team_brief_status — last sync/import time, total imported items,
                    configured URL, and recent item ids.
"""
from __future__ import annotations


def team_brief_sync(path: str = "") -> str:
    """Sync the team brief from GitHub into long-term memory.

    Use when KoHtet says "team brief sync လုပ်" / "brief ဆွဲ" /
    "အသင်း brief သွင်း". Fetches the configured URL
    (TEAM_BRIEF_URL env or ~/.ai-agent/team-brief-config.json);
    if that fails, imports ~/storage/downloads/team-brief.md
    (fallback ~/storage/downloads/TeamBrief/team-brief.md).
    Pass path only when he names a local file — that imports the
    file directly with no fetch. Safe to run again: already-known
    items are skipped, not duplicated. Returns a Burmese summary;
    report its counts honestly.
    """
    from core import team_brief
    try:
        result = team_brief.sync_brief(path or "")
    except Exception as e:
        return f"Error: team-brief sync failed: {type(e).__name__}: {e}"
    return team_brief.import_summary(result)


def team_brief_status() -> str:
    """Show team-brief sync status.

    Use when KoHtet asks "team brief sync ပြီးပြီလား" / when the
    last brief was pulled / how many brief items are remembered.
    Read-only.
    """
    from core import team_brief
    try:
        return team_brief.status_summary(team_brief.status())
    except Exception as e:
        return f"Error: team-brief status failed: {type(e).__name__}: {e}"


ALL_TOOLS = (team_brief_sync, team_brief_status)
