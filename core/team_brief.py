"""Team brief import (R49) — team memory auto-update.

The team (KoHtet + the other agents) writes a brief file; ညီ imports
it into gated long-term memory so decisions made elsewhere reach the
phone agent without KoHtet re-typing them.

Brief format (exact item lines):

    ## Decisions
    - [TB-20261212-01] (decision) <text> | source: <where/when>
    ## Project states
    - [TB-20261212-02] (state) <text> | source: <where/when>
    ## New rules
    - [TB-20261212-03] (rule) <text> | source: <where/when>
    ## Corrections
    - [TB-20261212-04] (correction) <text> | source: <where/when> | supersedes: TB-20261210-01

The ``supersedes:`` tail is optional on non-corrections (and may be
``none``). Sections are recorded but the item type in parentheses is
authoritative.

Sync (R48 design change): the brief lives in a GitHub repo and ညီ
pulls it himself — KoHtet does nothing after one setup step.
URL resolution: env TEAM_BRIEF_URL > ~/.ai-agent/team-brief-config.json
({"url": "..."}; "" disables fetching) > config.TEAM_BRIEF_URL_DEFAULT
(placeholder). Auto-pull piggybacks the wake routine compose in a
background thread, at most once a day, and ONLY when a URL was
explicitly configured (env/config file) — the placeholder default
never causes network traffic. Manual team_brief_sync fetches now;
on fetch failure (or no URL) it falls back to the local file.
Public repo raw needs no token. For a private repo use the GitHub
API contents endpoint (https://api.github.com/repos/<owner>/<repo>/
contents/<path>) — raw.githubusercontent.com 404s for fine-grained
PATs. A token from env TEAM_BRIEF_TOKEN / GITHUB_TOKEN / GH_TOKEN,
or the TEAM_BRIEF_TOKEN line of ~/.ai-agent/.env (where setup put
it; env wins), is sent as a Bearer header to GitHub hosts only; it
is never hardcoded or logged. A configured raw URL is rewritten to
the API endpoint automatically when a token is present. The git
credential store is deliberately NOT read — its tokens are broad
and outside this feature's scope.

Import rules:
- Each item becomes an ACTIVE owner-evidence memorygate entry
  (tier "owner", source "team-brief"), keyed by its item id
  lower-cased (``tb-20261212-01``) and tagged with the id in text.
- Dedupe by id + content hash: re-importing the same brief creates
  no duplicates. Same id with changed content updates the entry
  (the old same-key entry is superseded by the gate).
- A correction naming ``supersedes: TB-...`` kills the old gated
  entry for that id (status killed, audited by the gate).
- Secret scan (R44 ``memory.contains_secret``): an item carrying a
  credential-shaped run is refused whole — never stored, and its
  text/hash never written to the import log.
- Log: ~/.ai-agent/team-brief-log.json (env TEAM_BRIEF_LOG_PATH
  overrides, for tests). Import/construction touches no filesystem.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

from core.log import get_logger

log = get_logger("team_brief")

DEFAULT_PATHS = (
    "~/storage/downloads/team-brief.md",
    "~/storage/downloads/TeamBrief/team-brief.md",
)
SECTIONS = ("Decisions", "Project states", "New rules", "Corrections")
TYPES = ("decision", "state", "rule", "correction")

_ITEM_RE = re.compile(
    r"^-\s+\[(TB-\d{8}-\d{2})\]\s+"
    r"\((decision|state|rule|correction)\)\s+"
    r"(.+?)\s*\|\s*source:\s*(.+?)"
    r"(?:\s*\|\s*supersedes:\s*(TB-\d{8}-\d{2}|none|-))?\s*$")
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_TEXT_MAX = 500          # memorygate entry cap
_HISTORY_CAP = 50
FETCH_TIMEOUT_S = 8
FETCH_MAX_BYTES = 256 * 1024
_GITHUB_HOSTS = ("raw.githubusercontent.com", "github.com",
                 "api.github.com")
_PLACEHOLDER_URL = ("https://api.github.com/repos/Naythuya22/"
                    "team-brief/contents/team-brief.md")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_path() -> Path:
    env = os.environ.get("TEAM_BRIEF_LOG_PATH")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".ai-agent" / "team-brief-log.json"


def _load_log() -> dict:
    try:
        data = json.loads(log_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("items", {})
    data.setdefault("history", [])
    data.setdefault("last_import", None)
    if not isinstance(data["items"], dict):
        data["items"] = {}
    if not isinstance(data["history"], list):
        data["history"] = []
    return data


def _save_log(data: dict) -> None:
    p = log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(p)


def brief_config_path() -> Path:
    env = os.environ.get("TEAM_BRIEF_CONFIG_PATH")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".ai-agent" / "team-brief-config.json"


def _configured_url():
    """(url, explicit): env > config file > placeholder default.
    explicit=False only for the placeholder. An explicit empty
    string means fetching is disabled (local file only)."""
    if "TEAM_BRIEF_URL" in os.environ:
        return os.environ["TEAM_BRIEF_URL"].strip(), True
    try:
        data = json.loads(brief_config_path().read_text(
            encoding="utf-8"))
        if isinstance(data, dict) and "url" in data:
            return str(data.get("url") or "").strip(), True
    except (OSError, ValueError):
        pass
    try:
        import config
        default = str(getattr(config, "TEAM_BRIEF_URL_DEFAULT", "")
                      or "").strip()
    except Exception:
        default = ""
    return default or _PLACEHOLDER_URL, False


def resolved_url() -> str:
    return _configured_url()[0]


def _safe_url_label(url: str) -> str:
    """URL for logs/summaries: scheme+host+path, never query/fragment
    (a query could carry a token)."""
    try:
        u = urllib.parse.urlsplit(url)
        return urllib.parse.urlunsplit((u.scheme, u.hostname or "",
                                        u.path, "", ""))
    except Exception:
        return "(url)"


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Https-only redirects; Authorization never crosses hosts
    (api.github.com raw redirects to raw.githubusercontent.com)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlsplit(newurl)
        if u.scheme != "https":
            raise ValueError("team-brief redirect to non-https refused")
        new = super().redirect_request(req, fp, code, msg, headers,
                                       newurl)
        if new is not None and u.hostname != urllib.parse.urlsplit(
                req.full_url).hostname:
            new.remove_header("Authorization")
        return new


def _env_file_token() -> str:
    """TEAM_BRIEF_TOKEN (or GITHUB_TOKEN/GH_TOKEN) from
    ~/.ai-agent/.env — setup writes it there, but nothing loads
    that file into os.environ, so read the one line directly.
    Never logged. TEAM_BRIEF_ENV_PATH overrides (tests)."""
    env = os.environ.get("TEAM_BRIEF_ENV_PATH")
    path = (Path(env).expanduser() if env
            else Path.home() / ".ai-agent" / ".env")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    found = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if key in ("TEAM_BRIEF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
            found[key] = value.strip().strip("'\"")
    for name in ("TEAM_BRIEF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        if found.get(name):
            return found[name]
    return ""


def _token() -> str:
    for name in ("TEAM_BRIEF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(name, "").strip():
            return os.environ[name].strip()
    return _env_file_token()


def _api_url_for_raw(url: str) -> str:
    """raw.githubusercontent.com/<owner>/<repo>/<ref>/<path> ->
    api.github.com/repos/<owner>/<repo>/contents/<path>?ref=<ref>.
    Anything else returns unchanged."""
    u = urllib.parse.urlsplit(url or "")
    if u.hostname != "raw.githubusercontent.com":
        return url
    parts = [p for p in u.path.split("/") if p]
    if len(parts) < 4:
        return url
    owner, repo, ref = parts[0], parts[1], parts[2]
    path = "/".join(parts[3:])
    return (f"https://api.github.com/repos/{owner}/{repo}"
            f"/contents/{path}?ref={urllib.parse.quote(ref)}")


def _decode_body(raw: bytes, url: str) -> str:
    """Brief text from a response body. The API raw media type
    returns plain text; if GitHub answers JSON instead (contents
    object with base64 ``content``), decode that. Plain briefs
    never start with '{', so JSON detection is unambiguous."""
    text = raw.decode("utf-8")  # strict: garbage is not a brief
    if urllib.parse.urlsplit(url).hostname != "api.github.com":
        return text
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return text
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if not isinstance(data, dict) or "content" not in data:
        return text
    content = str(data.get("content") or "")
    if data.get("encoding") == "base64":
        try:
            decoded = base64.b64decode(
                "".join(content.split()), validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValueError("team-brief API content not base64") from e
        if len(decoded) > FETCH_MAX_BYTES:
            raise ValueError(
                f"team-brief over {FETCH_MAX_BYTES} bytes")
        return decoded.decode("utf-8")
    return content


def fetch_brief(url: str, timeout: float = FETCH_TIMEOUT_S) -> str:
    """GET the brief over https (stdlib urllib, size-capped).
    Raises ValueError/OSError on any problem; callers fall back."""
    u = urllib.parse.urlsplit(url or "")
    if u.scheme != "https" or not u.hostname:
        raise ValueError("team-brief URL must be https")
    if u.username or u.password:
        raise ValueError("team-brief URL must not embed credentials")
    token = _token()
    if token:
        # Private repo: raw.githubusercontent.com 404s with a
        # fine-grained PAT; the API contents endpoint works.
        url = _api_url_for_raw(url)
        u = urllib.parse.urlsplit(url)
    headers = {"User-Agent": "nyi-team-brief/1",
               "Accept": "text/plain, text/markdown, */*"}
    if u.hostname == "api.github.com":
        headers["Accept"] = "application/vnd.github.raw+json"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    if token and u.hostname in _GITHUB_HOSTS:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SafeRedirect)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(FETCH_MAX_BYTES + 1)
    if len(raw) > FETCH_MAX_BYTES:
        raise ValueError(f"team-brief over {FETCH_MAX_BYTES} bytes")
    return _decode_body(raw, url)


def _looks_like_brief(text: str) -> bool:
    items, _malformed = parse_brief(text)
    if items:
        return True
    return any(line.strip() in tuple(f"## {s}" for s in SECTIONS)
               for line in str(text or "").splitlines())


def parse_brief(text: str) -> tuple:
    """(items, malformed_count). Item dicts: id, type, text, source,
    supersedes (id or None), section (heading or None)."""
    items, malformed = [], 0
    section = None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        m = _HEADING_RE.match(line)
        if m:
            section = m.group(1)
            continue
        if not line.startswith("- [TB-"):
            continue
        m = _ITEM_RE.match(line)
        if not m:
            malformed += 1
            continue
        item_id, kind, body, source, supersedes = m.groups()
        if supersedes in (None, "none", "-"):
            supersedes = None
        items.append({
            "id": item_id, "type": kind, "text": body.strip(),
            "source": source.strip(), "supersedes": supersedes,
            "section": section,
        })
    return items, malformed


def _item_hash(item: dict) -> str:
    raw = "\n".join((item["id"], item["type"], item["text"],
                     item["source"], item["supersedes"] or ""))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _entry_text(item: dict) -> tuple:
    """(text, truncated) fitting the gate's 500-char cap."""
    prefix = f"[{item['id']}] ({item['type']}) "
    suffix = f" (source: {item['source']})"
    body = item["text"]
    room = _TEXT_MAX - len(prefix) - len(suffix)
    if room < 20:            # pathological source; keep the claim
        suffix = ""
        room = _TEXT_MAX - len(prefix)
    if len(body) > room:
        return prefix + body[:max(0, room - 1)].rstrip() + "…" + suffix, True
    return prefix + body + suffix, False


def _resolve_path(path: str = "") -> tuple:
    """(found Path or None, tried list[str])."""
    if path and str(path).strip():
        p = Path(str(path).strip()).expanduser()
        return (p if p.is_file() else None), [str(p)]
    tried = []
    for cand in DEFAULT_PATHS:
        p = Path(cand).expanduser()
        tried.append(str(p))
        if p.is_file():
            return p, tried
    return None, tried


def import_brief(path: str = "") -> dict:
    """Import one local brief file. Returns a counts dict (never
    raises for a missing/malformed file or a refused item)."""
    found, tried = _resolve_path(path)
    if found is None:
        result = _empty_result("", tried)
        result["error"] = "missing_file"
        return result
    try:
        text = found.read_text(encoding="utf-8")
    except OSError as e:
        result = _empty_result(str(found), tried)
        result["error"] = f"unreadable: {type(e).__name__}: {e}"
        return result
    return import_text(text, str(found))


def _empty_result(source: str, tried=None) -> dict:
    return {"ok": False, "path": source, "tried": tried or [],
            "new": 0, "updated": 0, "duplicate": 0,
            "superseded_killed": 0, "secret_refused": 0,
            "malformed": 0, "truncated": 0, "total_items": 0,
            "ids": []}


def import_text(text: str, source_label: str) -> dict:
    """Import brief text from any source (file or fetched URL)."""
    result = _empty_result(source_label)

    from core import memorygate
    from memory import contains_secret

    items, malformed = parse_brief(text)
    result["malformed"] = malformed
    result["total_items"] = len(items)
    log = _load_log()
    known = log["items"]
    # Live gated entries by key, for dedupe even if the log was lost
    # and for finding a superseded item's entry to kill.
    live = {}
    for e in memorygate.list_entries():
        if e.get("status") in ("active", "quarantine"):
            live[e.get("key", "")] = e

    # Corrections last (stable): a correction kills its superseded
    # item even when both arrive in the same brief, any order.
    items = sorted(items, key=lambda i: bool(i["supersedes"]))
    for item in items:
        item_id = item["id"]
        key = item_id.lower()
        # R44 secret scan over the whole item (text + source).
        if contains_secret(item["text"]) or contains_secret(
                item["source"]):
            result["secret_refused"] += 1
            continue
        digest = _item_hash(item)
        entry_text, truncated = _entry_text(item)
        prev = known.get(item_id)
        existing = live.get(key)
        if (isinstance(prev, dict) and prev.get("hash") == digest
                and (existing is not None
                     or prev.get("status") in ("superseded", "killed"))):
            # Same id+hash already imported. A superseded/killed item
            # stays dead on re-import — never resurrect it.
            result["duplicate"] += 1
            continue
        if (existing is not None
                and existing.get("text") == entry_text
                and existing.get("status") == "active"):
            # Log lost but the gate already holds exactly this item.
            known[item_id] = _log_record(item, digest,
                                         existing.get("id", ""))
            result["duplicate"] += 1
            continue

        # Correction (or any item) superseding an older id: kill the
        # old gated entry first, so the two never sit active together.
        old_id = item["supersedes"]
        if old_id and old_id != item_id:
            old_entry = live.get(old_id.lower())
            if old_entry is not None:
                try:
                    memorygate.kill(old_entry["id"])
                    result["superseded_killed"] += 1
                    live.pop(old_id.lower(), None)
                except Exception:
                    pass
            if isinstance(known.get(old_id), dict):
                known[old_id]["status"] = "superseded"
                known[old_id]["superseded_by"] = item_id

        out = memorygate.add_team_brief(
            key, entry_text,
            evidence=f"team-brief {item_id} | source: {item['source']}")
        entry = out["entry"]
        live[key] = entry
        if isinstance(prev, dict) or existing is not None:
            result["updated"] += 1
        else:
            result["new"] += 1
        if truncated:
            result["truncated"] += 1
        result["ids"].append(item_id)
        known[item_id] = _log_record(item, digest, entry.get("id", ""))

    result["ok"] = True
    stamp = _now()
    summary = {k: result[k] for k in (
        "new", "updated", "duplicate", "superseded_killed",
        "secret_refused", "malformed", "total_items")}
    log["last_import"] = {"ts": stamp, "path": source_label, **summary}
    log["history"] = (log["history"] + [log["last_import"]])[
        -_HISTORY_CAP:]
    _save_log(log)
    result["ts"] = stamp
    result["total_known"] = len(known)
    return result


def _log_record(item: dict, digest: str, entry_id: str) -> dict:
    return {"hash": digest, "entry_id": entry_id, "type": item["type"],
            "section": item["section"], "source": item["source"],
            "supersedes": item["supersedes"], "status": "active",
            "ts": _now()}


def sync_brief(path: str = "", fetch=None) -> dict:
    """Fetch (https) + import, falling back to the local file.

    An explicit path means local-only. Otherwise: configured URL
    first; fetch failure/invalid content falls back to the local
    brief file when one exists. ``fetch`` is injectable for tests
    (callable url -> text); production uses fetch_brief."""
    if path and str(path).strip():
        result = import_brief(path)
        result["source_kind"] = "file"
        return result
    url, _explicit = _configured_url()
    fetch_error = ""
    if url:
        try:
            text = (fetch or fetch_brief)(url)
            if not _looks_like_brief(text):
                raise ValueError("fetched text is not a team brief")
            result = import_text(text, _safe_url_label(url))
            result["source_kind"] = "url"
            return result
        except Exception as e:
            fetch_error = f"{type(e).__name__}: {e}"
            log.warning("team-brief fetch failed (%s); "
                        "trying local file", fetch_error)
    result = import_brief("")
    result["source_kind"] = "file-fallback" if fetch_error else "file"
    if fetch_error:
        result["fetch_error"] = fetch_error
        if not result.get("ok"):
            result["error"] = "fetch_failed_and_no_local_file"
    return result


def auto_sync(today: date | None = None, fetch=None):
    """Once-a-day auto-pull for the wake routine. Returns the sync
    result, or None when skipped (no explicit URL, already synced
    or attempted today). Never raises: failure is silent + logged,
    so the wake voice is never blocked or broken by sync."""
    try:
        today = today or date.today()
        url, explicit = _configured_url()
        if not url or not explicit:
            return None
        log_data = _load_log()
        last = log_data.get("last_import") or {}
        if (str(last.get("ts", ""))[:10] == today.isoformat()
                or log_data.get("last_auto_attempt")
                == today.isoformat()):
            return None
        log_data["last_auto_attempt"] = today.isoformat()
        _save_log(log_data)
        result = sync_brief(fetch=fetch)
        if not result.get("ok"):
            log.warning("team-brief auto-sync failed: %s",
                        result.get("error", "unknown"))
        return result
    except Exception as e:
        log.warning("team-brief auto-sync error (%s: %s)",
                    type(e).__name__, e)
        return None


def maybe_auto_sync_async() -> bool:
    """Wake-routine hook: start auto_sync in a daemon thread so
    compose/voice never waits on the network. True if started.
    The once-a-day/explicit-URL gate is re-checked inside."""
    try:
        url, explicit = _configured_url()
        if not url or not explicit:
            return False
        today = date.today().isoformat()
        log_data = _load_log()
        last = log_data.get("last_import") or {}
        if (str(last.get("ts", ""))[:10] == today
                or log_data.get("last_auto_attempt") == today):
            return False
    except Exception:
        return False
    threading.Thread(target=auto_sync, daemon=True,
                     name="team-brief-sync").start()
    return True


def status() -> dict:
    log = _load_log()
    items = log["items"]
    recent = sorted(
        ({"id": k, **(v if isinstance(v, dict) else {})}
         for k, v in items.items()),
        key=lambda r: (r.get("ts", ""), r["id"]), reverse=True)
    url, explicit = _configured_url()
    return {"last_import": log["last_import"], "total": len(items),
            "recent": recent[:10],
            "url": _safe_url_label(url) if url else "",
            "url_explicit": explicit,
            "last_auto_attempt": log.get("last_auto_attempt")}


# ── Burmese summaries (tool surface) ─────────────────────────────

def import_summary(result: dict) -> str:
    if result.get("error") == "fetch_failed_and_no_local_file":
        return ("GitHub ကနေ team-brief ဆွဲလို့ မရဘူး အကို "
                f"({result.get('fetch_error', '?')}) — "
                "local ဖိုင်လည်း မရှိဘူး။ URL နဲ့ လိုင်းကို "
                "စစ်ကြည့်ပါနော်။")
    if result.get("error") == "missing_file":
        tried = "\n".join(f"- {p}" for p in result["tried"])
        return ("team-brief ဖိုင် မတွေ့ဘူး အကို — ဒီနေရာတွေမှာ "
                f"ရှာကြည့်ပြီးပြီ:\n{tried}\n"
                "ဖိုင်ကို အဲဒီနေရာ တစ်နေရာမှာ ထားပြီး ပြန်ခေါ်ပါနော်။")
    if not result.get("ok"):
        return (f"team-brief သွင်းလို့ မရဘူး အကို — "
                f"{result.get('error', 'unknown error')}")
    lines = [
        "team-brief သွင်းပြီးပြီ အကို။",
    ]
    if result.get("source_kind") == "url":
        lines.append(f"အရင်းအမြစ်: GitHub ({result.get('path', '')})")
    elif result.get("source_kind") == "file-fallback":
        lines.append("GitHub ဆွဲမရလို့ local ဖိုင်က သွင်းလိုက်တယ် အကို။")
    lines += [
        f"- အသစ်: {result['new']} ခု",
        f"- ပြင်ဆင်: {result['updated']} ခု",
        f"- ရှိပြီးသား (ထပ်မသွင်း): {result['duplicate']} ခု",
        f"- အဟောင်း ဖျက်ပြီး အစားထိုး: {result['superseded_killed']} ခု",
    ]
    if result["secret_refused"]:
        lines.append(
            f"- လျှို့ဝှက်ချက် ပါလို့ ငြင်းပယ်: "
            f"{result['secret_refused']} ခု (မှတ်ဉာဏ်ထဲ မထည့်ပါ)")
    if result["malformed"]:
        lines.append(
            f"- ပုံစံ မမှန်လို့ ကျော်: {result['malformed']} ကြောင်း")
    if result["truncated"]:
        lines.append(
            f"- ရှည်လွန်းလို့ အတိုချုံး: {result['truncated']} ခု")
    lines.append(f"စုစုပေါင်း မှတ်ထားတဲ့ brief အချက်: "
                 f"{result.get('total_known', 0)} ခု။")
    return "\n".join(lines)


def status_summary(st: dict) -> str:
    last = st.get("last_import")
    if not last:
        if st.get("url") and st.get("url_explicit"):
            return ("team-brief တစ်ခါမှ မသွင်းရသေးဘူး အကို — "
                    f"URL သတ်မှတ်ပြီးသား ({st['url']})၊ "
                    "မနက်နှိုးချိန်မှာ အလိုအလျောက် ဆွဲမယ်၊ "
                    "အခုဆွဲချင်ရင် sync လုပ်ခိုင်းပါ။")
        return ("team-brief တစ်ခါမှ မသွင်းရသေးဘူး အကို — "
                "URL မသတ်မှတ်ရသေးဘူး၊ team-brief.md ဖိုင်ထားပြီး "
                "သွင်းခိုင်းလို့ ရတယ်။")
    lines = [
        f"နောက်ဆုံး သွင်းချိန်: {last.get('ts', '?')}",
        f"ဖိုင်: {last.get('path', '?')}",
        f"အဲဒီအကြိမ်: အသစ် {last.get('new', 0)}၊ "
        f"ပြင်ဆင် {last.get('updated', 0)}၊ "
        f"ရှိပြီးသား {last.get('duplicate', 0)}၊ "
        f"အစားထိုး {last.get('superseded_killed', 0)}၊ "
        f"ငြင်းပယ် {last.get('secret_refused', 0)}",
        f"စုစုပေါင်း မှတ်ထားတဲ့ brief အချက်: {st['total']} ခု။",
        (f"sync URL: {st['url']}" if st.get("url")
         else "sync URL: မသတ်မှတ်ထား (local ဖိုင်ပဲ)"),
    ]
    if st["recent"]:
        lines.append("နောက်ဆုံး အချက်တွေ:")
        for r in st["recent"]:
            lines.append(
                f"- [{r['id']}] ({r.get('type', '?')}) "
                f"{r.get('status', '?')} — {r.get('ts', '?')}")
    return "\n".join(lines)
