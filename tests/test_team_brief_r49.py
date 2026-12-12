"""R49: private-repo team brief fetch via GitHub API contents."""
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import team_brief

BRIEF = ("## Decisions\n"
         "- [TB-20261212-01] (decision) စမ်းသပ် | source: test\n")
API_URL = ("https://api.github.com/repos/Naythuya22/team-brief/"
           "contents/team-brief.md")
RAW_URL = ("https://raw.githubusercontent.com/Naythuya22/team-brief/"
           "main/team-brief.md")


class FakeResp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self.body


def fake_opener(body, seen):
    class FakeOpener:
        def open(self, req, timeout=None):
            seen["url"] = req.full_url
            seen["headers"] = dict(req.header_items())
            return FakeResp(body)
    return lambda *a, **k: FakeOpener()


class TestPrivateFetchR49(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in (
            "TEAM_BRIEF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN",
            "TEAM_BRIEF_ENV_PATH")}
        for k in self._env:
            os.environ.pop(k, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.env_file = Path(self.tmp.name) / ".env"
        os.environ["TEAM_BRIEF_ENV_PATH"] = str(self.env_file)

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_api_raw_headers_and_bearer(self):
        os.environ["TEAM_BRIEF_TOKEN"] = "tok-test-only"
        seen = {}
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener",
                               fake_opener(BRIEF.encode(), seen)):
            text = team_brief.fetch_brief(API_URL)
        self.assertEqual(text, BRIEF)
        self.assertEqual(seen["url"], API_URL)
        self.assertEqual(seen["headers"].get("Accept"),
                         "application/vnd.github.raw+json")
        self.assertEqual(seen["headers"].get("Authorization"),
                         "Bearer tok-test-only")
        self.assertEqual(seen["headers"].get("X-github-api-version"),
                         "2022-11-28")

    def test_api_json_base64_fallback(self):
        os.environ["TEAM_BRIEF_TOKEN"] = "tok-test-only"
        body = json.dumps({
            "name": "team-brief.md", "encoding": "base64",
            "content": base64.b64encode(
                BRIEF.encode()).decode()}).encode()
        seen = {}
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener",
                               fake_opener(body, seen)):
            self.assertEqual(team_brief.fetch_brief(API_URL), BRIEF)

    def test_token_from_env_file(self):
        # Setup writes TEAM_BRIEF_TOKEN to ~/.ai-agent/.env; nothing
        # loads it into os.environ (the R48 404 root cause).
        self.env_file.write_text(
            "OTHER=1\nTEAM_BRIEF_TOKEN=tok-from-file\n",
            encoding="utf-8")
        seen = {}
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener",
                               fake_opener(BRIEF.encode(), seen)):
            team_brief.fetch_brief(API_URL)
        self.assertEqual(seen["headers"].get("Authorization"),
                         "Bearer tok-from-file")

    def test_raw_url_rewritten_to_api_when_token(self):
        os.environ["TEAM_BRIEF_TOKEN"] = "tok-test-only"
        seen = {}
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener",
                               fake_opener(BRIEF.encode(), seen)):
            team_brief.fetch_brief(RAW_URL)
        self.assertEqual(
            seen["url"],
            API_URL + "?ref=main")
        self.assertEqual(seen["headers"].get("Accept"),
                         "application/vnd.github.raw+json")

    def test_raw_url_kept_without_token(self):
        seen = {}
        with mock.patch.object(team_brief.urllib.request,
                               "build_opener",
                               fake_opener(BRIEF.encode(), seen)):
            team_brief.fetch_brief(RAW_URL)
        self.assertEqual(seen["url"], RAW_URL)
        self.assertNotIn("Authorization", seen["headers"])


if __name__ == "__main__":
    unittest.main()
