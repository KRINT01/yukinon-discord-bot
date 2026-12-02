import unittest

import _support  # noqa: F401

import numpy as np
import cv2

import manga_cv_detect as mcd
import manga_cv_render as mcr

_HAS_REAL_CV2 = bool(
    mcd.HAS_CV2
    and not _support.is_stubbed("cv2")
    and not _support.is_stubbed("numpy")
)


@unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
class MangaCvBoldBubbleTests(unittest.TestCase):
    def test_detects_bold_two_char_exclamation_oval(self):
        # 724x1024 gray comic canvas with a right-edge half-oval containing 2 giant bold glyphs (~55x58 px)
        vis_bgr = np.full((1024, 724, 3), 120, dtype=np.uint8)
        cv2.ellipse(vis_bgr, (660, 560), (95, 130), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (660, 560), (95, 130), 0, 0, 360, (20, 20, 20), 4)
        cv2.rectangle(vis_bgr, (620, 490), (676, 548), (15, 15, 15), -1)
        cv2.rectangle(vis_bgr, (625, 570), (675, 612), (15, 15, 15), -1)

        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(detected), 1)
        self.assertGreaterEqual(detected[0]["glyph_count"], 2)

    def test_detects_dense_bold_figure8_bubble_and_rejects_sparse_face(self):
        # 724x1024 dark-panel canvas with:
        # 1) Dense bold-font figure-8 double bubble (left-center, ink density ~ 0.16, >= 8 compact glyphs)
        # 2) Sparse anime face shape (right, low ink density < 0.038, low rect_fill/solidity)
        vis_bgr = np.full((1024, 724, 3), 25, dtype=np.uint8)

        # Figure-8 overlapping two white ovals with dense bold text strokes
        cv2.ellipse(vis_bgr, (345, 790), (50, 84), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (295, 865), (50, 84), 0, 0, 360, (255, 255, 255), -1)
        for row_y in range(735, 840, 22):
            cv2.rectangle(vis_bgr, (332, row_y), (358, row_y + 10), (15, 15, 15), -1)
        for row_y in range(815, 920, 22):
            cv2.rectangle(vis_bgr, (282, row_y), (308, row_y + 10), (15, 15, 15), -1)

        # Sparse irregular anime face on the right (should be rejected by anti-face guards)
        face_pts = np.array([[505, 720], [635, 725], [610, 800], [625, 855], [568, 925], [515, 850], [530, 795]], dtype=np.int32)
        cv2.fillPoly(vis_bgr, [face_pts], (252, 252, 252))
        cv2.rectangle(vis_bgr, (530, 790), (545, 798), (20, 20, 20), -1)
        cv2.rectangle(vis_bgr, (585, 790), (600, 798), (20, 20, 20), -1)
        cv2.rectangle(vis_bgr, (558, 855), (572, 862), (20, 20, 20), -1)

        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(detected), 1)
        # Detected bubble must be the left-center figure-8 bubble (xmin < 450), NOT the face (xmin >= 480)
        self.assertLess(detected[0]["bbox_norm"][1], 450)

    def test_case3_fallback_accepts_two_glyph_bold_display_white_box(self):
        # 724x1024 page scale where max_gly_dim = 69 px and 2 bold glyphs are ~55x58 px
        img_bgr = np.full((1024, 724, 3), 255, dtype=np.uint8)
        base_gray = np.full((1024, 724), 255, dtype=np.uint8)
        img_bgr[500:558, 600:656] = (15, 15, 15)
        base_gray[500:558, 600:656] = 15
        img_bgr[580:625, 605:652] = (15, 15, 15)
        base_gray[580:625, 605:652] = 15

        res = mcr._clean_unmarked_open_bubble_and_measure_box_cv2(
            img_bgr, base_gray, 570, 470, 690, 655, has_cv_bubbles=True
        )
        self.assertIsNotNone(res)


if __name__ == "__main__":
    unittest.main()
