import io
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

import manga_cv_detect as mcd
import manga_cv_render as mcr
import manga_pil_fallback as mpf


def _png(arr) -> bytes:
    return cv2.imencode(".png", arr)[1].tobytes()


def _white_page(w=1000, h=1000) -> bytes:
    page = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(page, "HELLO WORLD", (150, 500), 0, 2, (0, 0, 0), 4)
    return _png(page)


def _cv(bubble_id, box):
    return {"bubble_id": bubble_id, "bbox_norm": box, "mask_np": np.full((60, 60), 255, np.uint8)}


def _render_and_capture(bubbles, cv_bubbles):
    """Returns (lettered texts with their usable sizes, render stats)."""
    seen, stats = [], {}
    real = mcr._fit_text_binary_search

    def spy(draw, text, w, h, size, is_thai):
        seen.append((text, w, h))
        return real(draw, text, w, h, size, is_thai)

    with mock.patch.object(mcr, "_fit_text_binary_search", spy):
        mcr.render_translated_manga_image_sync(_white_page(), bubbles, cv_bubbles, stats)
    return seen, stats


class DecodeTests(unittest.TestCase):
    def test_oversized_png_is_not_decoded(self):
        raw = _png(np.full((200, 200, 3), 255, np.uint8))
        with mock.patch.object(mcd, "MAX_DECODE_PIXELS", 10_000):
            self.assertEqual(mcd._decode_page_bgr(raw), (None, True))
            b64, cv_bubbles = mcd._detect_page_bubbles_and_build_som_b64_sync(raw)
            self.assertTrue(b64)
            self.assertEqual(cv_bubbles, [])
            self.assertIsNone(mcr.render_translated_manga_image_sync(raw, [{"translated_text": "a", "box_2d": [0, 0, 500, 500]}]))

    def test_oversized_jpeg_is_reduced(self):
        buf = io.BytesIO()
        Image.new("RGB", (400, 200), "white").save(buf, format="JPEG")
        with mock.patch.object(mcd, "MAX_DECODE_PIXELS", 30_000):
            img, too_large = mcd._decode_page_bgr(buf.getvalue())
        self.assertFalse(too_large)
        self.assertEqual(img.shape[:2], (100, 200))

    def test_transparent_pixels_become_white(self):
        img, _ = mcd._decode_page_bgr(_png(np.zeros((40, 40, 4), np.uint8)))
        self.assertEqual(img[0, 0].tolist(), [255, 255, 255])

    def test_pil_fallback_applies_exif_rotation(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        Image.new("RGB", (60, 80), "white").save(buf, format="JPEG", exif=exif)
        stats = {}
        bubbles = [{"translated_text": "hi", "box_2d": [100, 100, 900, 900]}, {"translated_text": ""}]
        out = mpf._render_translated_manga_image_pil_sync(buf.getvalue(), bubbles, render_stats=stats)
        self.assertEqual(Image.open(io.BytesIO(out)).size, (80, 60))
        self.assertEqual((stats["rendered_bubbles"], stats["total_bubbles"]), (1, 2))


class LayoutTests(unittest.TestCase):
    def test_tall_bubble_does_not_chain_rows(self):
        items = [
            {"n": "top_left", "bbox_norm": [0, 50, 120, 250]},
            {"n": "tall_right", "bbox_norm": [10, 800, 700, 950]},
            {"n": "bottom_mid", "bbox_norm": [500, 500, 620, 700]},
        ]
        order = [d["n"] for d in mcd._sort_bubbles_manga_reading_order(items)]
        self.assertEqual(order, ["tall_right", "top_left", "bottom_mid"])

    def test_sanitizer_keeps_fullwidth_and_currency(self):
        self.assertEqual(mcr._sanitize_text_for_manga_font("ราคา １００ เยน ＡＢＣ"), "ราคา 100 เยน ABC")
        self.assertEqual(mcr._sanitize_text_for_manga_font("￥500 £3 25° กำ"), "¥500 £3 25° กำ")

    def test_walls_bound_the_widening(self):
        gray = np.full((100, 300), 255, np.uint8)
        gray[:, 80:84] = 0
        gray[:, 200:204] = 0
        self.assertEqual(mcr._widen_between_dark_walls(gray, 120, 10, 160, 90, 100, 40), (86, 197))


class RenderSlotTests(unittest.TestCase):
    def test_large_box_does_not_snap_into_tiny_badge(self):
        bubble = {"bubble_id": None, "translated_text": "a long sentence", "box_2d": [50, 50, 600, 900]}
        seen, _ = _render_and_capture([bubble], [_cv(1, [100, 100, 160, 160])])
        self.assertEqual(len(seen), 1)
        self.assertGreater(seen[0][1], 400)

    def test_same_badge_without_boxes_is_joined(self):
        bubbles = [{"bubble_id": 1, "translated_text": "first"}, {"bubble_id": 1, "translated_text": "second"}]
        seen, _ = _render_and_capture(bubbles, [_cv(1, [100, 100, 400, 400])])
        self.assertEqual([s[0] for s in seen], ["first second"])

    def test_same_badge_with_own_box_is_rendered(self):
        bubbles = [
            {"bubble_id": 1, "translated_text": "first"},
            {"bubble_id": 1, "translated_text": "second", "box_2d": [430, 130, 570, 600]},
        ]
        seen, stats = _render_and_capture(bubbles, [_cv(1, [100, 100, 300, 400])])
        self.assertEqual([s[0] for s in seen], ["first", "second"])
        self.assertEqual(stats["rendered_bubbles"], 2)

    def test_failing_bubble_is_restored_and_others_render(self):
        def broken(img_bgr, *_args, **_kwargs):
            img_bgr[:] = 0
            raise RuntimeError("boom")

        img = np.full((100, 100, 3), 200, np.uint8)
        self.assertIsNone(mcr._run_bubble_step(img, (10, 10, 50, 50), broken, img))
        self.assertEqual(int(img[30, 30, 0]), 200)


if __name__ == "__main__":
    unittest.main()
