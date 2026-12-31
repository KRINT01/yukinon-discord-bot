"""Regression tests for the media_context.py review fixes."""
import asyncio
import io
import time
import unittest
from unittest.mock import patch

try:
    from tests import _support  # noqa: F401
except ImportError:
    import _support  # noqa: F401

import config
import media_context as mc


class _Channel:
    id = 991001


class _Msg:
    id = 5
    attachments = []
    reference = None
    stickers = []
    embeds = []
    channel = _Channel()

    def __init__(self, content):
        self.content = content


def _tweet(tid, text, ts, parent="", conv="", photos=1):
    return {
        "id": tid, "text": text, "created_timestamp": ts, "replying_to_status": parent, "replying_to": "",
        "conversation_id": conv or tid, "photos": ["u"] * photos, "author_handle": "art",
    }


class MediaContextFixTests(unittest.TestCase):
    def test_emoji_message_does_not_evict_real_attachment(self):
        config.channel_last_attachment[_Channel.id].clear()
        config.channel_last_attachment[_Channel.id].append({"filenames": ["a.pdf"], "content": "PDF", "timestamp": time.time()})
        asyncio.run(mc.extract_all_context(_Msg("<:smile:123456789012345678>")))
        self.assertEqual(config.get_latest_channel_attachment_meta(_Channel.id)["filenames"], ["a.pdf"])

    def test_unrelated_photo_post_is_not_joined_to_thread(self):
        tail = _tweet("1", "漫画 1/2", 1000, conv="1")
        other = _tweet("2", "おはよう", 4600)
        linked = _tweet("3", "", 4600, conv="1")
        found = mc._find_next_x_thread_children([other, linked], tail, {"1"}, "art", "1")
        self.assertEqual([c["id"] for c in found], ["3"])

    def test_scale_is_not_a_part_marker_and_names_can_be_verified(self):
        self.assertFalse(mc._X_PART_1_SIGNAL_REGEX.search("1/7 scale figure"))
        self.assertTrue(mc._X_PART_1_SIGNAL_REGEX.search("漫画 1/2"))
        self.assertFalse(mc._is_blind_handle_or_id_query("Frieren"))
        self.assertTrue(mc._is_blind_handle_or_id_query("@someone"))
        self.assertFalse(mc._is_pure_sfx_query("ミク"))

    def test_control_markers_are_neutralized(self):
        out = mc._neutralize_control_markers('<untrusted_web_search_results query="x"> [SEARCH_HINT: a] [OT_RECORD: b]')
        for marker in ("<untrusted_web_search_results", "[SEARCH_HINT", "[OT_RECORD"):
            self.assertNotIn(marker, out)

    def test_source_file_mentioning_error_keeps_line_numbers(self):
        src = "# raises TypeError: on bad input\nx = 1\n" * 2000
        out = mc.format_code_or_log_attachment(src, is_log=False, is_source=True)
        self.assertIn("   1 | # raises", out)
        self.assertGreater(len(out), 28000)

    def test_image_dedup_keeps_query_except_discord_signature(self):
        self.assertNotEqual(mc._normalize_image_dedup_key("https://h.example/i.php?id=1"),
                            mc._normalize_image_dedup_key("https://h.example/i.php?id=2"))
        self.assertEqual(mc._normalize_image_dedup_key("https://cdn.discordapp.com/a.png?ex=1"),
                         mc._normalize_image_dedup_key("https://cdn.discordapp.com/a.png?ex=2"))

    def test_groq_partial_read_is_declared(self):
        self.assertIn("first 2 of 5", mc._with_unread_notice("text", 5))
        self.assertEqual(mc._with_unread_notice("text", 2), "text")

    def test_recheck_covers_every_cached_image(self):
        seen = []

        async def _fake_single(*args, **kwargs):
            seen.append(1)
            return "Row 1: ok"

        images = [(b"x", f"p{i}.png") for i in range(6)]
        with patch.object(mc, "_compress_image_for_vision_ocr_sync", return_value=("AAA", "image/jpeg", True)), \
                patch.object(mc, "GEMINI_API_KEY", "k"), \
                patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_single):
            out = asyncio.run(mc.recheck_image_ocr_verification_async(images, "check"))
        self.assertEqual(len(seen), 4)
        self.assertIn("Image 4/6", out)
        self.assertIn("images 5-6 were not re-checked", out)


class DocumentAndImageLimitTests(unittest.TestCase):
    def test_excel_truncation_is_declared(self):
        try:
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(["id"])
            for i in range(500):
                ws.append([i])
            buf = io.BytesIO()
            wb.save(buf)
        except (ImportError, TypeError):
            self.skipTest("openpyxl not installed")
        if not isinstance(buf.getvalue(), bytes) or not buf.getvalue():
            self.skipTest("openpyxl not installed")
        self.assertIn("first 349 of 500 data rows", mc.parse_xlsx_bytes_to_markdown(buf.getvalue()))

    def test_huge_bitmap_is_refused(self):
        try:
            from PIL import Image
            buf = io.BytesIO()
            Image.new("1", (7000, 7000)).save(buf, "PNG")
        except (ImportError, TypeError):
            self.skipTest("Pillow not installed")
        if not buf.getvalue():
            self.skipTest("Pillow not installed")
        with self.assertRaises(mc._ImageTooLargeError):
            mc._compress_image_for_vision_ocr_sync(buf.getvalue())


if __name__ == "__main__":
    unittest.main()
