import io
import json
import os
import unittest
from unittest.mock import patch

import _support  # noqa: F401

from PIL import Image

import manga_cv_detect as mcd
import manga_translator as mt


def _png(img, **params):
    buf = io.BytesIO()
    img.save(buf, format="PNG", **params)
    return buf.getvalue()


class MangaRecheckTests(unittest.TestCase):
    def test_casual_thai_question_endings_are_not_truncated(self):
        src = "本当にそれでいいと思っているの？"
        for draft in ("จริงดิ", "แน่นะ", "ใช่ปะ", "เอางั้นจริงดิ...", "แน่นะคะ"):
            self.assertFalse(mt._is_stage1_severely_truncated_draft(src, draft, "Thai"), draft)
        self.assertTrue(mt._is_stage1_severely_truncated_draft(src, "-ว่าไง เซย์...", "Thai"))

    def test_strip_composite_matches_full_page_composite(self):
        width, height = 40, 600
        img = Image.frombytes("RGBA", (width, height), bytes(i * 7 % 256 for i in range(width * height * 4)))
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        white.alpha_composite(img)
        expected = white.convert("RGB").tobytes()
        raw = _png(img)
        self.assertEqual(mcd._open_page_rgb_pil(raw).tobytes(), expected)
        self.assertEqual(mcd._open_alpha_page_bgr(raw)[:, :, ::-1].tobytes(), expected)

    def test_alpha_page_keeps_exif_rotation_and_palette_transparency(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        raw = _png(Image.new("RGBA", (30, 20), (0, 0, 0, 0)), exif=exif)
        page = mcd._open_alpha_page_bgr(raw)
        self.assertEqual(page.shape, (30, 20, 3))
        self.assertEqual(int(page.min()), 255)
        palette = Image.new("P", (8, 8), 0)
        palette.putpalette([0, 0, 0] * 256)
        self.assertEqual(int(mcd._open_alpha_page_bgr(_png(palette, transparency=0)).min()), 255)

    def test_only_skipped_pages_are_reported_too_large(self):
        with patch.object(mcd, "MAX_DECODE_PIXELS", 100):
            self.assertTrue(mt._page_source_too_large_sync(_png(Image.new("L", (20, 20)))))
            self.assertFalse(mt._page_source_too_large_sync(_png(Image.new("L", (10, 10)))))
            self.assertFalse(mcd._page_too_large(400, "JPEG"))
            self.assertTrue(mcd._page_too_large(400, "JPEG", can_reduce=False))

    def test_empty_translation_is_not_counted_as_answered(self):
        def bubble(bid, flag, tr):
            return {"bubble_id": bid, "should_translate": flag, "source_text": "こんにちは", "translated_text": tr}

        raw = json.dumps({"pages": [
            {"page_index": 1, "summary": "", "bubbles": [bubble(1, True, ""), bubble(2, False, "")]},
            {"page_index": 2, "summary": "", "bubbles": [bubble(1, True, "สวัสดี")]},
        ]})
        mt._parse_manga_pages_batch_json(raw, 2, "Thai", req_id="recheck-acc")
        self.assertEqual(mt._LAST_BATCH_ACCOUNTED_BIDS.pop("recheck-acc"), [{2}, {1}])

    def test_failed_page_write_releases_the_job_folder(self):
        root = os.path.join(mt.tempfile.gettempdir(), "recheck_manga_jobs")
        before = set(mt._ACTIVE_MANGA_JOB_DIRS)
        with patch.object(mt, "MANGA_STREAM_TMP_ROOT", root), patch.object(
            mt, "_write_manga_page_to_job_dir_sync", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                mt._spill_pages_to_job_dir_sync([(b"x", "a.png")], "recheck")
        self.assertEqual(mt._ACTIVE_MANGA_JOB_DIRS, before)
        self.assertEqual(os.listdir(root), [])
        os.rmdir(root)


if __name__ == "__main__":
    unittest.main()
