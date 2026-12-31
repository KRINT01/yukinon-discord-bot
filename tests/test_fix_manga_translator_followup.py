"""The manga translator must send the Gemini key in a header, never in the URL."""

import asyncio
import os
import time
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import manga_translator as mt


class _Resp:
    status = 503

    async def __aenter__(self):
        await asyncio.sleep(0)  # yield once, as a real request does
        return self

    async def __aexit__(self, *exc):
        return False

    async def text(self):
        return ""


class MangaGeminiKeyHeaderTests(unittest.TestCase):
    def test_key_is_sent_in_header_only(self):
        seen = []

        class _Session:
            def post(self, url, headers=None, json=None, timeout=None):
                seen.append((url, headers))
                return _Resp()

        async def _run():
            await mt._call_gemma_ai_studio_polish_json("gemma-test", "x", req_id="r")
            await mt._invoke_manga_batch_single_model(
                "gemini-test", False, [{"text": "x"}], "r", 2, 1280, 20.0, time.monotonic(), 30.0)

        with (
            patch.object(mt, "GEMINI_API_KEY", "secret-key"),
            patch.object(mt, "get_http_session", return_value=_Session()),
            patch.object(mt, "_is_gemini_model_on_cooldown", return_value=False),
            patch.object(mt, "_mark_gemini_model_cooldown"),
        ):
            asyncio.run(_run())

        self.assertEqual(len(seen), 3)  # polish once, batch call plus its one 503 retry
        for url, headers in seen:
            self.assertNotIn("secret-key", url)
            self.assertNotIn("key=", url)
            self.assertEqual(headers, {"x-goog-api-key": "secret-key"})


class MangaOversizeCopyTests(unittest.TestCase):
    def test_oversize_splash_page_is_copied_without_decoding(self):
        out = os.path.join(mt.tempfile.gettempdir(), "l6a_oversize.jpg")
        with (
            patch("manga_cv_detect._probe_image_header", return_value=(10**12, "PNG", False)),
            patch("PIL.Image.open", side_effect=AssertionError("decoded")) as opened,
        ):
            try:
                self.assertTrue(mt._copy_original_page_to_jpg_sync(b"raw-bytes", out))
                with open(out, "rb") as f:
                    self.assertEqual(f.read(), b"raw-bytes")
                opened.assert_not_called()
            finally:
                os.remove(out)


if __name__ == "__main__":
    unittest.main()
