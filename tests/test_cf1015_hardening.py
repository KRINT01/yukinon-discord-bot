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

        self.assertIn("async def on_error(event_method", bot_src)
        self.assertIn("format_discord_http_error_brief(e)", pw_src)

    @unittest.skipIf(_support.is_stubbed("discord"), "discord.py is not installed")
    def test_login_retries_cf1015_and_fails_fast_on_auth_error(self):
        import bot as bot_module

        client = bot_module.bot
        cf_exc = _FakeHttpExc(429, 0, _SAMPLE_CF1015_HTML)
        auth_exc = _FakeHttpExc(401, 0, "Improper token has been passed.")
        delays = []

        async def _start_health_server():
            client._shutdown_event = asyncio.Event()

        async def _no_wait(awaitable, timeout):
            delays.append(timeout)
            awaitable.close()
            raise asyncio.TimeoutError

        async def _login(outcomes):
            with patch.object(client, "_ensure_health_server_started", _start_health_server), \
                    patch.object(bot_module.commands.Bot, "login", AsyncMock(side_effect=outcomes)) as real_login, \
                    patch.object(bot_module.asyncio, "wait_for", _no_wait):
                await client.login("test-token")
            return real_login.await_count

        self.assertEqual(asyncio.run(_login([cf_exc, cf_exc, cf_exc, cf_exc, None])), 5)
        self.assertEqual(delays, [120, 300, 600, 600])
        self.assertEqual(client._cf1015_backoff_note, "")

        delays.clear()
        with self.assertRaises(_FakeHttpExc):
            asyncio.run(_login([auth_exc]))
        self.assertEqual(delays, [])


if __name__ == "__main__":
    unittest.main()
