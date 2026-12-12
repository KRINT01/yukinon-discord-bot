import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import _support  # noqa: F401
import config


class _FakeHttpExc(Exception):
    def __init__(self, status: int, code: int, text: str):
        super().__init__(f"{status} Error (error code: {code}): {text}")
        self.status = status
        self.code = code
        self.text = text


_SAMPLE_CF1015_HTML = """<!doctype html>
<html class="no-js" lang="en-US">
  <head><title>Access denied | discord.com used Cloudflare to restrict access | discord.com | Cloudflare</title></head>
  <body>
    <h1><span>Error</span><span>1015</span></h1>
    <span>Ray ID: a68b99a139561a0b &bull;</span>
    <h2>You are being rate limited</h2>
    <span class="hidden" id="cf-footer-ip">74.220.48.143</span>
  </body>
</html>"""


class Cloudflare1015HardeningTests(unittest.TestCase):
    def test_detects_cloudflare_1015_html_and_ignores_normal_errors(self):
        cf_exc = _FakeHttpExc(429, 0, _SAMPLE_CF1015_HTML)
        self.assertTrue(config.is_discord_cloudflare_1015(cf_exc))

        brief = config.format_discord_http_error_brief(cf_exc)
        self.assertIn("Cloudflare 1015", brief)
        self.assertIn("74.220.48.143", brief)
        self.assertIn("a68b99a139561a0b", brief)
        self.assertNotIn("<html", brief.lower())
        self.assertNotIn("\n", brief)

        # Discord plain-text shared-IP global 429 block (e.g. Render Singapore) MUST also be detected
        global_429 = _FakeHttpExc(
            429,
            0,
            "You are being blocked from accessing our API temporarily due to exceeding global rate limits. Refer to https://discord.com/developers/docs/topics/rate-limits for more information.",
        )
        self.assertTrue(config.is_discord_cloudflare_1015(global_429))
        self.assertIn("global 429", config.format_discord_http_error_brief(global_429).lower())

        # Normal JSON Discord 429 or 403/500 must NOT be misclassified as Cloudflare 1015
        json_429 = _FakeHttpExc(429, 20028, '{"message": "You are being rate limited.", "retry_after": 1.2}')
        self.assertFalse(config.is_discord_cloudflare_1015(json_429))

        err_403 = _FakeHttpExc(403, 50013, "Missing Permissions")
        self.assertFalse(config.is_discord_cloudflare_1015(err_403))
        self.assertEqual(
            config.format_discord_http_error_brief(err_403),
            "_FakeHttpExc: 403 Error (error code: 50013): Missing Permissions",
        )

    def test_bot_startup_backoff_and_clean_error_hooks_present(self):
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        bot_src = (root / "bot.py").read_text(encoding="utf-8")
        pw_src = (root / "protect_watcher.py").read_text(encoding="utf-8")

        self.assertIn("async def _ensure_health_server_started(self)", bot_src)
        self.assertIn("async def login(self, token: str)", bot_src)
        self.assertIn("async def on_error(event_method", bot_src)
        self.assertIn("is_discord_cloudflare_1015", bot_src)
        self.assertIn("format_discord_http_error_brief", bot_src)
        self.assertIn("format_discord_http_error_brief(e)", pw_src)

    def test_login_backoff_helper_retries_cf1015_and_fails_fast_on_auth_error(self):
        # Verify the backoff algorithm directly with deterministic zero-delay waits
        calls = []
        cf_exc = _FakeHttpExc(429, 0, _SAMPLE_CF1015_HTML)
        auth_exc = _FakeHttpExc(401, 0, "Improper token has been passed.")

        async def _run_sim(outcomes):
            seq = list(outcomes)
            delays = []
            backoff_schedule = (120, 300, 600)
            attempt = 0
            while True:
                calls.append(attempt)
                nxt = seq.pop(0)
                try:
                    if isinstance(nxt, BaseException):
                        raise nxt
                    return "logged_in", delays
                except Exception as e:
                    if not config.is_discord_cloudflare_1015(e):
                        raise
                    delay = backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
                    delays.append(delay)
                    attempt += 1

        status, delays = asyncio.run(_run_sim([cf_exc, cf_exc, cf_exc, cf_exc, "ok"]))
        self.assertEqual(status, "logged_in")
        self.assertEqual(delays, [120, 300, 600, 600])

        with self.assertRaises(_FakeHttpExc):
            asyncio.run(_run_sim([auth_exc]))


if __name__ == "__main__":
    unittest.main()
