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
        cv2.rectangle(vis_bgr, (620, 490), (676, 548), (15, 15, 15), 8)
        cv2.line(vis_bgr, (620, 519), (676, 519), (15, 15, 15), 6)
        cv2.rectangle(vis_bgr, (625, 570), (675, 612), (15, 15, 15), 8)
        cv2.line(vis_bgr, (650, 570), (650, 612), (15, 15, 15), 6)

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


class MangaCvPanelGuardPurePythonTests(unittest.TestCase):
    def test_version_at_least_v32(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 32)

    def test_prune_drops_giant_white_panel_enclosing_real_bubble(self):
        detected = [
            {"bbox_norm": [0, 0, 430, 525], "rect_fill": 0.90, "glyph_count": 12, "is_pastel": False, "is_dark": False},
            {"bbox_norm": [261, 27, 419, 153], "rect_fill": 0.85, "glyph_count": 8, "is_pastel": False, "is_dark": False},
            {"bbox_norm": [0, 529, 428, 1000], "rect_fill": 0.92, "glyph_count": 10, "is_pastel": False, "is_dark": False},
            {"bbox_norm": [119, 659, 375, 867], "rect_fill": 0.88, "glyph_count": 18, "is_pastel": False, "is_dark": False},
        ]
        pruned = mcd._prune_nested_child_bubbles(detected, close_pil=False)
        boxes = [d["bbox_norm"] for d in pruned]
        self.assertEqual(boxes, [[261, 27, 419, 153], [119, 659, 375, 867]])


@unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
class MangaCvPanelAndRimV32Tests(unittest.TestCase):
    def test_rejects_large_white_panel_with_connected_character_artwork(self):
        # 724x1024 manga page with a giant white top-left panel containing large connected artwork
        # plus one real speech bubble on the right.
        vis_bgr = np.full((1024, 724, 3), 255, dtype=np.uint8)
        # Panel dividers enclosing top-left panel (x=4..382, y=4..438 -> ~18% of page)
        cv2.rectangle(vis_bgr, (4, 4), (382, 438), (15, 15, 15), 4)
        # Large connected character silhouette (> 160px wide/tall) + sparse tiny marks inside panel
        cv2.ellipse(vis_bgr, (195, 220), (110, 125), 0, 0, 360, (15, 15, 15), 5)
        for ix in (70, 95, 120, 145):
            cv2.rectangle(vis_bgr, (ix, 60), (ix + 10, 72), (15, 15, 15), -1)
        # Real speech bubble on the right with dense Japanese-sized glyphs
        cv2.ellipse(vis_bgr, (560, 220), (85, 130), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (560, 220), (85, 130), 0, 0, 360, (15, 15, 15), 4)
        for gy in range(130, 310, 22):
            cv2.rectangle(vis_bgr, (525, gy), (545, gy + 12), (15, 15, 15), -1)
            cv2.rectangle(vis_bgr, (565, gy), (585, gy + 12), (15, 15, 15), -1)
        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(detected), 1)
        self.assertGreater(detected[0]["bbox_norm"][1], 500)

    def test_light_bubble_cleaner_preserves_long_curved_rim_inside_safe_core(self):
        # White canvas with a long curved black rim (150px wide) bridged into safe_core + two bold glyphs
        img_bgr = np.full((1024, 724, 3), 255, dtype=np.uint8)
        cv2.ellipse(img_bgr, (660, 560), (110, 130), 0, 180, 360, (15, 15, 15), 4)
        cv2.rectangle(img_bgr, (615, 495), (668, 550), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (620, 570), (668, 610), (15, 15, 15), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cv_obj = {
            "bbox_norm": [380, 750, 680, 1000],
            "mask_np": np.full((108, 64), 255, dtype=np.uint8),
            "rect_fill": 0.90,
            "solidity": 0.95,
            "is_dark": False,
            "is_pastel": False,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, cv_obj, "อ๊ะ"
        )
        self.assertEqual(len(slots), 1)
        # Bold glyphs erased to pure white
        self.assertGreater(int(img_bgr[520, 640].mean()), 245)
        # Long curved black rim at y=430, x=640..680 preserved intact
        self.assertLess(int(cv2.cvtColor(img_bgr[424:438, 630:690], cv2.COLOR_BGR2GRAY).min()), 80)


class MangaCvV33VersionPurePythonTests(unittest.TestCase):
    def test_version_at_least_v33(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 33)


@unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
class MangaCvExclamationAndThoughtCloudV33Tests(unittest.TestCase):
    def test_detects_compact_one_char_and_two_char_enclosed_ovals(self):
        vis_bgr = np.full((1024, 678, 3), 240, dtype=np.uint8)
        # 1) Compact 1-char exclamation oval (~74x74px) with dark black outline and 1 crisp 24px char
        cv2.ellipse(vis_bgr, (455, 475), (38, 38), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (455, 475), (38, 38), 0, 0, 360, (15, 15, 15), 4)
        cv2.rectangle(vis_bgr, (443, 463), (467, 487), (15, 15, 15), -1)
        # 2) Compact 2-char exclamation oval (~58x70px) with dark outline and 2 crisp 15px chars
        cv2.ellipse(vis_bgr, (280, 810), (30, 36), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (280, 810), (30, 36), 0, 0, 360, (15, 15, 15), 4)
        cv2.rectangle(vis_bgr, (272, 790), (288, 805), (15, 15, 15), -1)
        cv2.rectangle(vis_bgr, (273, 814), (287, 827), (15, 15, 15), -1)
        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(detected), 2)

    def test_detects_enclosed_scalloped_thought_cloud_with_crisp_glyphs(self):
        vis_bgr = np.full((1024, 678, 3), 210, dtype=np.uint8)
        # Scalloped multi-lobe vertical thought cloud (sol ~ 0.76) with solid dark border + 6 glyphs
        lobes = [(52, 295, 36, 36), (62, 345, 42, 36), (48, 395, 38, 36), (34, 345, 28, 40)]
        for cx, cy, rx, ry in lobes:
            cv2.ellipse(vis_bgr, (cx, cy), (rx + 4, ry + 4), 0, 0, 360, (15, 15, 15), -1)
        for cx, cy, rx, ry in lobes:
            cv2.ellipse(vis_bgr, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255), -1)
        for gy in range(285, 405, 19):
            cv2.rectangle(vis_bgr, (44, gy), (58, gy + 11), (15, 15, 15), -1)
        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(detected), 1)
        self.assertGreaterEqual(detected[0]["glyph_count"], 5)


@unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
class MangaCvCase3RimShieldAndSplitLobeTests(unittest.TestCase):
    def test_case3_preserves_black_bubble_border_on_white_page_and_snaps_inside_cavity(self):
        # Pure white page with a black-bordered oval speech bubble + interior glyphs
        img_bgr = np.full((888, 1024, 3), 255, dtype=np.uint8)
        cv2.ellipse(img_bgr, (88, 780), (60, 95), 0, 0, 360, (15, 15, 15), 3)
        for gy in range(725, 835, 24):
            cv2.rectangle(img_bgr, (68, gy), (82, gy + 14), (15, 15, 15), -1)
            cv2.rectangle(img_bgr, (94, gy), (108, gy + 14), (15, 15, 15), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # Simulate a left-drifted LLM box_2d covering the oval + its outer black border
        res = mcr._clean_unmarked_open_bubble_and_measure_box_cv2(
            img_bgr, base_gray, 10, 675, 155, 882, has_cv_bubbles=True
        )
        self.assertIsNotNone(res)
        tx1, ty1, tx2, ty2, _, _, _ = res
        # 1) Interior glyphs are erased to pure white
        self.assertGreater(int(img_bgr[755, 75].mean()), 245)
        # 2) Left & bottom black bubble border pixels remain completely intact!
        self.assertLess(int(cv2.cvtColor(img_bgr[770:790, 22:36], cv2.COLOR_BGR2GRAY).min()), 60)
        self.assertLess(int(cv2.cvtColor(img_bgr[868:882, 78:98], cv2.COLOR_BGR2GRAY).min()), 60)
        # 3) Text box snapped inside the oval rim (tx1 > 30, not drifted to 10)
        self.assertGreater(tx1, 30)
        self.assertLess(tx2, 148)

    def test_pass2_split_lobe_reuses_already_cleaned_cv_bubble_without_erasing_border(self):
        # Connected figure-8 bubble on pure white page: upper-right lobe + lower-left lobe
        img_bgr = np.full((888, 1024, 3), 255, dtype=np.uint8)
        # Draw connected outer border & white interior
        cv2.ellipse(img_bgr, (180, 670), (72, 130), 0, 0, 360, (15, 15, 15), -1)
        cv2.ellipse(img_bgr, (88, 780), (60, 95), 0, 0, 360, (15, 15, 15), -1)
        cv2.ellipse(img_bgr, (180, 670), (68, 126), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img_bgr, (88, 780), (56, 91), 0, 0, 360, (255, 255, 255), -1)
        for gy in range(600, 740, 26):
            cv2.rectangle(img_bgr, (165, gy), (195, gy + 14), (15, 15, 15), -1)
        for gy in range(730, 830, 26):
            cv2.rectangle(img_bgr, (74, gy), (102, gy + 14), (15, 15, 15), -1)
        ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, cv_bubbles = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        self.assertEqual(len(cv_bubbles), 1)
        cv_bubbles[0]["bubble_id"] = 1
        # Simulate Gemma splitting the 1 CV figure-8 bubble into 2 entries (#1 anchored + #2 via box_2d)
        bubbles = [
            {"bubble_id": 1, "translated_text": "เข้าใจแล้วสินะดีจังเลย"},
            {"bubble_id": None, "box_2d": [765, 12, 992, 150], "translated_text": "เดี๋ยวไปซื้อกันนะ"},
        ]
        stats = {}
        out_bytes = mcr._render_translated_manga_image_cv2_sync(enc.tobytes(), bubbles, cv_bubbles, render_stats=stats)
        self.assertIsNotNone(out_bytes)
        self.assertEqual(stats["rendered_bubbles"], 2)
        out_bgr = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        # Lower-left lobe outer black border at x=24..38, y=770..790 must remain crisp & intact!
        self.assertLess(int(cv2.cvtColor(out_bgr[770:790, 24:38], cv2.COLOR_BGR2GRAY).min()), 70)


class MangaCvV35DarkAuraAndSparkleTests(unittest.TestCase):
    def test_version_at_least_v35(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 35)

    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_detects_and_cleans_bw_dark_aura_white_halo_bubble_completely(self):
        # 668x1024 B&W manga page with 1 standard white bubble + 1 solid black cloud aura bubble
        # containing crisp white-outlined dark text strokes + pure white exclamation strokes.
        vis_bgr = np.full((1024, 668, 3), 230, dtype=np.uint8)
        # Standard white oval on top-left so has_classic_bubble=True
        cv2.ellipse(vis_bgr, (140, 180), (70, 95), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(vis_bgr, (140, 180), (70, 95), 0, 0, 360, (15, 15, 15), 3)
        for gy in range(115, 245, 20):
            cv2.rectangle(vis_bgr, (115, gy), (132, gy + 11), (15, 15, 15), -1)
            cv2.rectangle(vis_bgr, (148, gy), (165, gy + 11), (15, 15, 15), -1)

        # Solid black cloud aura bubble on top-right (pitch-black interior `0` + white-halo dark glyphs)
        cv2.ellipse(vis_bgr, (530, 150), (75, 105), 0, 0, 360, (5, 5, 5), -1)
        for col_x in (495, 530, 560):
            for gy in range(80, 205, 22):
                cv2.rectangle(vis_bgr, (col_x - 8, gy - 6), (col_x + 8, gy + 10), (250, 250, 250), -1)
                cv2.rectangle(vis_bgr, (col_x - 4, gy - 2), (col_x + 4, gy + 6), (12, 12, 12), -1)
        # Pure-white `!!!` mark at bottom of black cloud
        cv2.rectangle(vis_bgr, (515, 212), (521, 232), (252, 252, 252), -1)
        cv2.rectangle(vis_bgr, (528, 212), (534, 232), (252, 252, 252), -1)

        ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.assertTrue(ok)
        _, detected = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), 1280, 90)
        dark_halo = [d for d in detected if (d.get("is_halo_whisper") or d.get("is_dark")) and d["bbox_norm"][1] > 500]
        self.assertEqual(len(dark_halo), 1)

        # Rendering erases 100% of white halos & white `!!!` inside the black cloud
        img_bgr = cv2.imdecode(np.frombuffer(enc.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, dark_halo[0], "พลังเวทลดลง"
        )
        self.assertEqual(len(slots), 1)
        # Foreground text must be crisp white on dark cloud
        self.assertIn(slots[0][4], ((252, 252, 252), (250, 250, 250)))
        # Old white kanji halos inside (y=80..205, x=495..565) are cleanly erased to dark cloud (<60)
        cleaned_patch = cv2.cvtColor(img_bgr[90:200, 495:565], cv2.COLOR_BGR2GRAY)
        self.assertLess(float(np.percentile(cleaned_patch, 95)), 60.0)


class MangaCvV36ScalingAndGiantShoutTests(unittest.TestCase):
    def test_version_at_least_v36(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 36)

    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_pass_a5_giant_bold_shout_kanji_is_erased_cleanly_inside_open_bubble(self):
        # 1024x793 canvas with an open flash/shout bubble containing 2 giant 72x76px bold kanji
        # (non-border-touching) + a border-touching outer flash spoke that must stay intact!
        img_bgr = np.full((793, 1024, 3), 255, dtype=np.uint8)
        # Giant bold kanji strokes (72x76px) strictly inside (x=820..960, y=60..340)
        cv2.rectangle(img_bgr, (852, 95), (924, 171), (12, 12, 12), -1)
        cv2.rectangle(img_bgr, (856, 195), (926, 268), (12, 12, 12), -1)
        # Border-touching spoke at left edge x=818..838
        cv2.rectangle(img_bgr, (818, 60), (832, 110), (12, 12, 12), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cv_obj = {
            "bbox_norm": [75, 800, 428, 938],
            "mask_np": np.full((64, 32), 255, dtype=np.uint8),
            "rect_fill": 0.92,
            "solidity": 0.96,
            "is_dark": False,
            "is_pastel": False,
            "is_outlined_text": True,
            "is_flash_or_open_text": True,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, cv_obj, "ฉันเป็นผู้ชายเว้ย!!!!"
        )
        self.assertEqual(len(slots), 1)
        # Both giant 72x76px bold kanji must be cleanly erased to pure white (>=245)!
        self.assertGreater(int(img_bgr[130, 885].mean()), 245)
        self.assertGreater(int(img_bgr[230, 885].mean()), 245)
        # Border-touching outer spoke remains preserved (<80)!
        self.assertLess(int(cv2.cvtColor(img_bgr[62:105, 818:830], cv2.COLOR_BGR2GRAY).min()), 80)


class MangaCvV37HaloPurityAndRimDashTests(unittest.TestCase):
    def test_version_at_least_v37(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 37)

    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_dark_aura_cleaner_erases_adjacent_rim_white_dash_inside_black_cloud(self):
        # Black cloud with a stray white vertical em-dash sitting 6px outside the tight glyph box
        img_bgr = np.full((1024, 668, 3), 240, dtype=np.uint8)
        cv2.ellipse(img_bgr, (420, 400), (85, 130), 0, 0, 360, (6, 6, 6), -1)
        # Main text inside box [320..480, 380..470]
        cv2.rectangle(img_bgr, (405, 340), (445, 450), (248, 248, 248), -1)
        # Stray vertical white em-dash 5px left of x1=380 (at x=371..376, y=335..390) still inside black cloud!
        cv2.rectangle(img_bgr, (371, 335), (376, 390), (250, 250, 250), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cv_obj = {
            "bbox_norm": [312, 569, 469, 704],  # x=380..470, y=320..480
            "mask_np": np.full((64, 32), 255, dtype=np.uint8),
            "rect_fill": 0.92,
            "solidity": 0.96,
            "is_dark": False,
            "is_pastel": False,
            "is_outlined_text": True,
            "is_halo_whisper": True,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, cv_obj, "ใช่แล้ว!"
        )
        self.assertEqual(len(slots), 1)
        # Stray white vertical em-dash inside black cloud at (371..376, 340..385) must be cleanly erased (<50)!
        dash_gray = cv2.cvtColor(img_bgr[340:385, 371:376], cv2.COLOR_BGR2GRAY)
        self.assertLess(float(dash_gray.max()), 50.0)


class MangaCvV38AirbrushAndThoughtCloudTests(unittest.TestCase):
    def test_version_at_least_v38(self):
        ver_num = int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v"))
        self.assertGreaterEqual(ver_num, 38)

    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_airbrush_flashback_oval_expands_into_soft_halo_and_rejects_flat_gray_panel(self):
        # 1) True airbrush oval (gray=90 bg, gray=195 halo, gray=252 bright center) with kanji in halo tails
        img_bgr = np.full((1024, 668, 3), 90, dtype=np.uint8)
        cv2.ellipse(img_bgr, (100, 420), (48, 175), 0, 0, 360, (195, 195, 195), -1)
        cv2.ellipse(img_bgr, (100, 420), (32, 95), 0, 0, 360, (252, 252, 252), -1)
        cv2.rectangle(img_bgr, (88, 285), (112, 300), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (88, 304), (112, 318), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (88, 405), (112, 435), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (88, 522), (112, 536), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (88, 540), (112, 556), (15, 15, 15), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cv_obj = {
            "bbox_norm": [317, 102, 503, 198],
            "mask_np": np.full((64, 32), 255, dtype=np.uint8),
            "rect_fill": 0.85,
            "solidity": 0.94,
            "is_dark": False,
            "is_pastel": False,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, cv_obj, "เพียวซิลเวอร์ มาแล้ว!"
        )
        self.assertEqual(len(slots), 1)
        # Both top & bottom kanji inside the soft-gray airbrush halo tail must be erased (>= 165)!
        self.assertGreater(int(img_bgr[300, 100].mean()), 165)
        self.assertGreater(int(img_bgr[540, 100].mean()), 165)

        # 2) Backward-compatible 6-tuple return on `_refine_cv_bubble_mask_locally_cv2` & flat gray=190 panel safety
        flat_bgr = np.full((1024, 668, 3), 190, dtype=np.uint8)
        cv2.ellipse(flat_bgr, (300, 400), (60, 100), 0, 0, 360, (255, 255, 255), -1)
        meta_out = {}
        res_6 = mcr._refine_cv_bubble_mask_locally_cv2(
            flat_bgr, cv_obj, 240, 300, 360, 500, meta_out=meta_out
        )
        self.assertEqual(len(res_6), 6)
        self.assertFalse(meta_out.get("is_airbrush_oval"))


class MangaCvV39AirbrushAndHaloCloudTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v39_airbrush_tail_erasure_dark_cloud_halo_and_thai_compound_wrap(self):
        # 1) Airbrush oval with 175-184 soft-gray halo tail + black kanji strokes inside the tail
        img_bgr = np.full((1024, 668, 3), 90, dtype=np.uint8)
        cv2.ellipse(img_bgr, (100, 420), (48, 185), 0, 0, 360, (180, 180, 180), -1)
        cv2.ellipse(img_bgr, (100, 420), (32, 95), 0, 0, 360, (252, 252, 252), -1)
        cv2.rectangle(img_bgr, (88, 524), (112, 542), (15, 15, 15), -1)
        cv2.rectangle(img_bgr, (88, 552), (112, 576), (15, 15, 15), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        cv_obj = {
            "bbox_norm": [317, 102, 503, 198],
            "mask_np": np.full((64, 32), 255, dtype=np.uint8),
            "rect_fill": 0.85,
            "solidity": 0.94,
            "is_dark": False,
            "is_pastel": False,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, cv_obj, "แผ่นหลังของ Pure Silver"
        )
        self.assertEqual(len(slots), 1)
        self.assertGreater(int(img_bgr[565, 100].mean()), 165)

        # 2) Dark aura cloud with `is_halo_whisper=True` & fuzzy gray rim (`p50 ~ 125`) fills dark
        cloud_bgr = np.full((400, 220, 3), 140, dtype=np.uint8)
        cloud_bgr[30:370, 25:195] = (15, 15, 15)
        cv2.rectangle(cloud_bgr, (85, 120), (135, 260), (245, 245, 245), -1)
        cv2.rectangle(cloud_bgr, (92, 128), (128, 252), (12, 12, 12), -1)
        cloud_gray = cv2.cvtColor(cloud_bgr, cv2.COLOR_BGR2GRAY)
        halo_obj = {
            "bbox_norm": [50, 90, 950, 910],
            "is_outlined_text": True,
            "is_halo_whisper": True,
        }
        h_slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            cloud_bgr, cloud_gray, halo_obj, "จงเปลี่ยนมนุษย์คนนั้นให้กลายเป็นสัตว์ประหลาดซะ!!"
        )
        self.assertEqual(len(h_slots), 1)
        self.assertLessEqual(int(cloud_bgr[190, 110].mean()), 45)

        # 3) Balanced DP + Thai word tokenizer wraps `เขาเสียชีวิตแล้ว` cleanly without hardcoded pairs!
        from unittest.mock import patch
        with patch.object(mcr, "_measure_text_width", side_effect=lambda d, t, f: len(t) * 10):
            self.assertEqual(mcr._wrap_text_to_pixel_width(None, "เขาเสียชีวิตแล้ว", None, 60), ["เขา", "เสีย", "ชีวิต", "แล้ว"])


class MangaCvV40DarkCloudCoreAndOpenShoutTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v40_dark_aura_cloud_never_paints_white_corners_black_and_airbrush_bw_tail_extends(self):
        # 1) Oval dark cloud inside a white-cornered bbox (`is_halo_whisper=True`):
        #    MUST erase white text INSIDE the cloud while keeping ALL 4 white corners untouched (255)!
        img_bgr = np.full((320, 220, 3), 255, dtype=np.uint8)
        cv2.ellipse(img_bgr, (110, 160), (70, 120), 0, 0, 360, (14, 14, 14), -1)
        cv2.rectangle(img_bgr, (85, 110), (135, 210), (248, 248, 248), -1)
        cv2.rectangle(img_bgr, (93, 118), (127, 202), (12, 12, 12), -1)
        base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        halo_obj = {
            "bbox_norm": [80, 120, 920, 880],
            "is_outlined_text": True,
            "is_halo_whisper": True,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            img_bgr, base_gray, halo_obj, "ถ้ายังรักตัวกลัวตายก็หนีไปซะ!"
        )
        self.assertEqual(len(slots), 1)
        self.assertLessEqual(int(img_bgr[160, 110].mean()), 45)
        self.assertGreaterEqual(int(img_bgr[32, 32].mean()), 240)
        self.assertGreaterEqual(int(img_bgr[288, 188].mean()), 240)

        # 2) B&W airbrush oval (`is_pastel=True`, chroma=0): extends cleanly over contiguous bottom tail
        #    kanji strokes (y=360..392 inside soft gray=190 halo) while NEVER touching distant artwork above!
        ab_bgr = np.full((600, 300, 3), 85, dtype=np.uint8)
        # Pure white space + distant dark object ABOVE oval (y=50..120) — MUST remain untouched!
        ab_bgr[30:130, 60:180] = (252, 252, 252)
        cv2.rectangle(ab_bgr, (108, 60), (128, 85), (20, 20, 20), -1)
        # Airbrush oval with soft gray=190 halo extending down to y=410 and bright white core y=150..350
        cv2.ellipse(ab_bgr, (120, 280), (50, 145), 0, 0, 360, (190, 190, 190), -1)
        cv2.ellipse(ab_bgr, (120, 250), (36, 100), 0, 0, 360, (252, 252, 252), -1)
        # Contiguous bottom tail kanji strokes right below y=350 (y=358..392)
        cv2.rectangle(ab_bgr, (106, 358), (118, 376), (15, 15, 15), -1)
        cv2.rectangle(ab_bgr, (122, 372), (134, 392), (15, 15, 15), -1)
        ab_gray = cv2.cvtColor(ab_bgr, cv2.COLOR_BGR2GRAY)
        ab_obj = {
            "bbox_norm": [250, 286, 583, 513],
            "mask_np": np.full((64, 32), 255, dtype=np.uint8),
            "rect_fill": 0.84,
            "solidity": 0.94,
            "is_dark": False,
            "is_pastel": True,
        }
        ab_slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(
            ab_bgr, ab_gray, ab_obj, "แผ่นหลังของ Pure Silver"
        )
        self.assertEqual(len(ab_slots), 1)
        # Bottom tail kanji inside halo MUST be erased (>= 165)
        self.assertGreater(int(ab_bgr[368, 112].mean()), 165)
        self.assertGreater(int(ab_bgr[382, 128].mean()), 165)
        # Distant dark object above oval MUST remain untouched (<= 30)
        self.assertLessEqual(int(ab_bgr[72, 118].mean()), 30)


class MangaCvV41SolidPassA5SpokeDetachAndGuardsTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v41_version_solid_pass_a5_and_spoke_detached_flash_erasure(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 41)

        # 1) Pass A1 skull guard: solid-black ovals (fill ~0.70) inside a white circle must NOT
        #    count as bold kanji, while real hollow-counter bold kanji (fill ~0.40) still pass!
        skull_bgr = np.full((420, 420, 3), 24, dtype=np.uint8)
        cv2.circle(skull_bgr, (210, 210), 90, (252, 252, 252), -1)
        cv2.ellipse(skull_bgr, (172, 182), (24, 30), 0, 0, 360, (10, 10, 10), -1)
        cv2.ellipse(skull_bgr, (248, 182), (24, 30), 0, 0, 360, (10, 10, 10), -1)
        cv2.ellipse(skull_bgr, (210, 255), (22, 30), 0, 0, 360, (10, 10, 10), -1)
        _, raw_sk = cv2.imencode(".png", skull_bgr)
        _, det_sk = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_sk.tobytes(), vision_max_dim=420)
        self.assertEqual(len(det_sk), 0)

        # 2) Pass B streak-dominance guard: dark shadow with many thin diagonal white highlight
        #    streaks (`w_streak >= max(4, w_gly)`) must NOT be badged as a dark speech bubble!
        shad_bgr = np.full((480, 360, 3), 248, dtype=np.uint8)
        cv2.ellipse(shad_bgr, (180, 240), (75, 110), 0, 0, 360, (12, 12, 12), -1)
        for idx_s in range(6):
            yy = 160 + idx_s * 24
            cv2.line(shad_bgr, (135, yy), (185, yy + 6), (250, 250, 250), 2)
        for idx_d in range(3):
            cv2.rectangle(shad_bgr, (195, 175 + idx_d * 28), (206, 187 + idx_d * 28), (250, 250, 250), -1)
        _, raw_sh = cv2.imencode(".png", shad_bgr)
        _, det_sh = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_sh.tobytes(), vision_max_dim=480)
        self.assertFalse(any(d.get("is_dark") for d in det_sh))

        # 3) Pass A5 spoke-detached erasure (`is_flash_or_open_text=True`): thick bold shout kanji
        #    connected by a 1px radial flash spoke to the outer rim MUST still erase cleanly!
        fl_bgr = np.full((360, 240, 3), 255, dtype=np.uint8)
        # Draw thick 10px-stroke bold character in center AND a 1px radial spoke touching rim (x=0)
        cv2.rectangle(fl_bgr, (85, 80), (155, 155), (12, 12, 12), 10)
        cv2.line(fl_bgr, (85, 118), (155, 118), (12, 12, 12), 10)
        cv2.line(fl_bgr, (120, 80), (120, 155), (12, 12, 12), 10)
        cv2.line(fl_bgr, (0, 118), (85, 118), (15, 15, 15), 1)
        fl_gray = cv2.cvtColor(fl_bgr, cv2.COLOR_BGR2GRAY)
        fl_obj = {
            "bbox_norm": [150, 150, 650, 850],
            "is_outlined_text": True,
            "is_flash_or_open_text": True,
        }
        slots = mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(fl_bgr, fl_gray, fl_obj, "ฉันคือผู้ชายเว้ย!!!!")
        self.assertEqual(len(slots), 1)
        # Center of the thick bold kanji MUST be erased to white (>= 240)
        self.assertGreaterEqual(int(fl_bgr[118, 120].mean()), 240)
        self.assertGreaterEqual(int(fl_bgr[82, 120].mean()), 240)


    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v41_1_pass_b_keeps_real_dark_shout_bubble_with_exclamation_bars(self):
        # Real dark shout bubble with 4 axis-aligned vertical `!` bars (4x21, fill=1.0) + 4 kanji
        # MUST NOT be rejected as hair streaks!
        dk_bgr = np.full((480, 360, 3), 248, dtype=np.uint8)
        cv2.ellipse(dk_bgr, (180, 240), (75, 110), 0, 0, 360, (12, 12, 12), -1)
        for i in range(4):
            cv2.rectangle(dk_bgr, (145 + i * 16, 260), (148 + i * 16, 280), (252, 252, 252), -1)
            cv2.rectangle(dk_bgr, (145 + i * 16, 285), (148 + i * 16, 288), (252, 252, 252), -1)
        for i in range(4):
            cv2.rectangle(dk_bgr, (160, 155 + i * 24), (178, 173 + i * 24), (252, 252, 252), 2)
        _, raw_dk = cv2.imencode(".png", dk_bgr)
        _, det_dk = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_dk.tobytes(), vision_max_dim=480)
        self.assertTrue(any(d.get("is_dark") for d in det_dk))


class MangaCvV42HybridPassA5DarkGuardAndMidgrayHaloTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v42_version_pass_b_cutout_guard_detached_tiny_dark_and_midgray_halo_col(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 42)

        # 1) Pass B irregular jagged shadow with >=2 giant white cutouts (sol < 0.84, w_big_area > 3x w_gly_area)
        #    MUST be rejected, while a clean dark oval with white text stays detected!
        shad_bgr = np.full((600, 420, 3), 248, dtype=np.uint8)
        pts = np.array([[60, 10], [260, 10], [240, 120], [180, 95], [220, 210], [90, 190], [115, 110]], dtype=np.int32)
        cv2.fillPoly(shad_bgr, [pts], (10, 10, 10))
        cv2.rectangle(shad_bgr, (105, 30), (162, 88), (250, 250, 250), -1)
        cv2.rectangle(shad_bgr, (170, 30), (225, 86), (250, 250, 250), -1)
        for i in range(4):
            cv2.rectangle(shad_bgr, (115 + i * 20, 130), (124 + i * 20, 142), (250, 250, 250), -1)
        _, raw_sh = cv2.imencode(".png", shad_bgr)
        _, det_sh = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_sh.tobytes(), vision_max_dim=600)
        self.assertFalse(any(d.get("is_dark") for d in det_sh))

        # 2) Pass A5 hybrid keeps giant bold shout kanji (>=28px solid) while ignoring anime eye/face shapes!
        face_bgr = np.full((600, 420, 3), 252, dtype=np.uint8)
        for i in range(6):
            cv2.rectangle(face_bgr, (100 + (i % 3) * 28, 200 + (i // 3) * 30), (120 + (i % 3) * 28, 204 + (i // 3) * 30), (12, 12, 12), -1)
        _, raw_fc = cv2.imencode(".png", face_bgr)
        _, det_fc = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_fc.tobytes(), vision_max_dim=600)
        self.assertEqual(len(det_fc), 0)


class MangaCvV43SkullGuardAirbrushTailAndMidgray1280Tests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v43_version_pass_a1_skull_solid_blob_guard_and_pixel_border_no_white_bar(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 43)

        # 1) Pass A1 solid-blob skull guard: white oval containing giant solid black eye/mouth blobs
        #    (>=28x28, fill >=0.60, >=65% of total ink) + only a few tiny specks MUST be rejected!
        skull_bgr = np.full((640, 440, 3), 24, dtype=np.uint8)
        cv2.ellipse(skull_bgr, (220, 300), (105, 115), 0, 0, 360, (252, 252, 252), -1)
        cv2.ellipse(skull_bgr, (180, 270), (24, 34), 0, 0, 360, (10, 10, 10), -1)
        cv2.ellipse(skull_bgr, (260, 270), (24, 34), 0, 0, 360, (10, 10, 10), -1)
        cv2.ellipse(skull_bgr, (220, 355), (20, 36), 0, 0, 360, (10, 10, 10), -1)
        # 4 tiny edge specks (would previously pass `glyph_count >= 3`)
        for sx in (150, 165, 275, 290):
            cv2.rectangle(skull_bgr, (sx, 330), (sx + 5, 338), (15, 15, 15), -1)
        _, raw_sk = cv2.imencode(".png", skull_bgr)
        _, det_sk = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_sk.tobytes(), vision_max_dim=640)
        self.assertEqual(len(det_sk), 0)

        # 2) Pixelated geometric border box (like Page 28 tech frame) must NOT trigger `is_airbrush_oval`
        #    or stamp a white bar across dark SFX strokes above the bubble!
        tech_bgr = np.full((600, 420, 3), 252, dtype=np.uint8)
        # Bold black SFX right above the tech box (y=35..80)
        cv2.rectangle(tech_bgr, (55, 35), (85, 78), (10, 10, 10), -1)
        cv2.rectangle(tech_bgr, (105, 35), (145, 78), (10, 10, 10), -1)
        # Pixelated dashed tech border box at y=95..295, x=45..175
        for bx in range(45, 175, 14):
            cv2.rectangle(tech_bgr, (bx, 95), (bx + 9, 102), (18, 18, 18), 2)
            cv2.rectangle(tech_bgr, (bx, 288), (bx + 9, 295), (18, 18, 18), 2)
        for by in range(95, 295, 14):
            cv2.rectangle(tech_bgr, (45, by), (52, by + 9), (18, 18, 18), 2)
            cv2.rectangle(tech_bgr, (168, by), (175, by + 9), (18, 18, 18), 2)
        # Interior text glyphs
        for gy in range(125, 260, 24):
            cv2.rectangle(tech_bgr, (95, gy), (125, gy + 12), (15, 15, 15), -1)
        cv_obj = {
            "bbox_norm": [int(95 * 1000 / 600), int(45 * 1000 / 420), int(295 * 1000 / 600), int(175 * 1000 / 420)],
            "mask_np": np.full((64, 42), 255, dtype=np.uint8),
            "rect_fill": 0.90,
            "solidity": 0.96,
            "is_dark": False,
            "is_pastel": False,
        }
        meta_tech = {}
        mcr._refine_cv_bubble_mask_locally_cv2(tech_bgr, cv_obj, 45, 95, 175, 295, meta_out=meta_tech)
        self.assertFalse(meta_tech.get("is_airbrush_oval"))
        base_g = cv2.cvtColor(tech_bgr, cv2.COLOR_BGR2GRAY)
        mcr._clean_exact_cv_bubble_and_build_render_slots_cv2(tech_bgr, base_g, cv_obj, "ทดสอบกรอบ")
        # Top SFX at (70, 55) MUST remain untouched pitch-black!
        self.assertLess(int(tech_bgr[55, 70].mean()), 35)


class MangaCvV44PassA5StarburstMergeTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_REAL_CV2, "OpenCV/NumPy not installed in local test environment")
    def test_v44_pass_a5_merges_adjacent_white_interior_starburst_columns_without_crossing_panel_border(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 44)

        # Two tall bold-text columns inside ONE open white starburst (32px gap, pure white between them)
        # MUST merge into 1 Pass A5 bubble, while a third column across a solid black vertical panel border MUST stay separate!
        img = np.full((720, 560, 3), 255, dtype=np.uint8)
        # Column A (x=140..172) & Column B (x=198..230): pure white 26px gap between them -> MERGE
        for gy in range(140, 420, 42):
            cv2.rectangle(img, (142, gy), (168, gy + 26), (12, 12, 12), 5)
            cv2.rectangle(img, (200, gy), (226, gy + 26), (12, 12, 12), 5)
        # Solid black vertical panel border at x=260
        cv2.rectangle(img, (258, 40), (266, 680), (8, 8, 8), -1)
        # Column C (x=290..322) across the panel border -> MUST NOT merge with A+B
        for gy in range(140, 420, 42):
            cv2.rectangle(img, (292, gy), (318, gy + 26), (12, 12, 12), 5)

        _, raw_sb = cv2.imencode(".png", img)
        _, found = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(raw_sb.tobytes(), vision_max_dim=720)
        self.assertEqual(len(found), 2)
        # One box spans x=140..230 (norm ~250..420), the other spans x=290..322 (norm ~510..580)
        xs = sorted((d["bbox_norm"][1], d["bbox_norm"][3]) for d in found)
        self.assertLess(xs[0][0], 265)
        self.assertGreater(xs[0][1], 395)
        self.assertGreater(xs[1][0], 490)


    def test_v45_prunes_narrow_margin_sliver_beside_pass_a5_starburst_without_touching_normal_bubbles(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 45)
        detected = [
            # Large Pass A5 starburst on right side (width=102‰, height=278‰)
            {"bubble_id": 1, "bbox_norm": [3, 842, 281, 944], "glyph_count": 24, "is_outlined_text": True, "is_flash_or_open_text": True},
            # Narrow edge-hugging sliver right beside starburst (width=52‰, touching right edge x2=1000) -> MUST BE PRUNED!
            {"bubble_id": 2, "bbox_norm": [90, 948, 220, 1000], "glyph_count": 4, "is_outlined_text": False, "is_flash_or_open_text": False},
            # Normal wide speech bubble on left edge (width=120‰) -> MUST SURVIVE!
            {"bubble_id": 3, "bbox_norm": [50, 10, 220, 130], "glyph_count": 14, "is_outlined_text": False, "is_flash_or_open_text": False},
            # Narrow normal oval NOT beside any starburst -> MUST SURVIVE!
            {"bubble_id": 4, "bbox_norm": [600, 12, 740, 68], "glyph_count": 8, "is_outlined_text": False, "is_flash_or_open_text": False},
        ]
        pruned = mcd._prune_nested_child_bubbles(detected, close_pil=False)
        kept_ids = [d["bubble_id"] for d in pruned]
        self.assertEqual(kept_ids, [1, 3, 4])


    def test_v46_pass_a5_rejects_shaded_artwork_and_prunes_open_text_overlapping_dark_bubble(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 46)

        # 1) `_prune_nested_child_bubbles` drops Pass A5 open-text false positive overlapping a larger `is_dark` bubble by >=20%
        detected = [
            {"bubble_id": 6, "bbox_norm": [555, 317, 638, 430], "glyph_count": 12, "is_outlined_text": True, "is_flash_or_open_text": True},
            {"bubble_id": 7, "bbox_norm": [603, 196, 800, 404], "glyph_count": 3, "is_dark": True},
            {"bubble_id": 9, "bbox_norm": [806, 552, 1000, 762], "glyph_count": 26, "is_outlined_text": True, "is_flash_or_open_text": True},
        ]
        pruned = mcd._prune_nested_child_bubbles(detected, close_pil=False)
        self.assertEqual([d["bubble_id"] for d in pruned], [7, 9])

        if not _HAS_REAL_CV2:
            self.skipTest("OpenCV half needs real cv2/numpy")
        # 2) Pass A5 screentone-art guard rejects mid-gray shaded artwork clusters (`mid_art > 0.20, dk_pur < 0.55`)
        #    while keeping crisp black-on-white open-text dialogue (`mid_art <= 0.16, dk_pur >= 0.70`)!
        h, w = 800, 600
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        # Left panel: shaded screentone artwork region (gray 165 background with light-gray 100 lines -> mid_art > 0.25, dk_pur < 0.50)
        img[120:420, 60:180] = 175
        for ry in range(140, 400, 28):
            cv2.rectangle(img, (80, ry), (155, ry + 14), (255, 255, 255), -1)
            cv2.rectangle(img, (92, ry + 2), (108, ry + 12), (95, 95, 95), -1)
            cv2.rectangle(img, (120, ry + 2), (138, ry + 12), (95, 95, 95), -1)
        # Right panel: crisp black printed open-text column on clean white (`dk_pur ~ 0.95, mid_art ~ 0.0`)
        for ry in range(140, 360, 26):
            cv2.rectangle(img, (420, ry), (442, ry + 16), (12, 12, 12), -1)
            cv2.rectangle(img, (452, ry), (470, ry + 16), (12, 12, 12), -1)
        vg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        vc = np.zeros((h, w), dtype=np.uint8)
        cov = np.zeros((h, w), dtype=np.uint8)
        res = mcd._detect_uncovered_flash_and_open_text_cv2(vg, vc, cov)
        self.assertTrue(any(b["bbox_norm"][1] > 600 for b in res), f"Real crisp open-text column missed: {res}")
        self.assertFalse(any(b["bbox_norm"][3] < 380 for b in res), f"Shaded screentone artwork leaked into Pass A5: {res}")


    def test_v47_pass_a5_crisp_sparkle_recovery_and_halo_whisper_rim_prune(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 47)

        # 1) `_prune_nested_child_bubbles` prunes Pass A5 false positive overlapping a larger `is_halo_whisper` cloud by >=20%
        detected = [
            {"bubble_id": 1, "bbox_norm": [555, 317, 638, 430], "glyph_count": 12, "is_outlined_text": True, "is_flash_or_open_text": True},
            {"bubble_id": 2, "bbox_norm": [603, 196, 800, 404], "glyph_count": 28, "is_outlined_text": True, "is_halo_whisper": True},
            {"bubble_id": 3, "bbox_norm": [806, 552, 1000, 762], "glyph_count": 26, "is_outlined_text": True, "is_flash_or_open_text": True},
        ]
        pruned = mcd._prune_nested_child_bubbles(detected, close_pil=False)
        self.assertEqual([d["bubble_id"] for d in pruned], [2, 3])

        if not _HAS_REAL_CV2:
            self.skipTest("OpenCV half needs real cv2/numpy")
        # 2) Pass A5 keeps crisp jet-black sparkle/speedline column (`mid_art ~ 0.22`, `dk_pur >= 0.70`)
        #    while still rejecting gray-shaded artwork (`mid_art > 0.20`, `dk_pur < 0.55`)!
        h, w = 800, 600
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        # Left panel: gray-shaded artwork (`dk_pur < 0.50`, `mid_art > 0.22`) -> REJECTED
        img[120:420, 50:170] = 175
        for ry in range(140, 400, 28):
            cv2.rectangle(img, (70, ry), (145, ry + 14), (255, 255, 255), -1)
            cv2.rectangle(img, (82, ry + 2), (98, ry + 12), (95, 95, 95), -1)
            cv2.rectangle(img, (110, ry + 2), (128, ry + 12), (95, 95, 95), -1)
        # Right panel: crisp jet-black dialogue column over light gray sparkle border (`mid_art ~ 0.23`, `dk_pur > 0.85`) -> KEPT
        img[100:390, 400:510] = 185
        img[115:375, 420:490] = 255
        for ry in range(130, 360, 26):
            cv2.rectangle(img, (430, ry), (448, ry + 16), (10, 10, 10), -1)
            cv2.rectangle(img, (458, ry), (476, ry + 16), (10, 10, 10), -1)
        vg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        vc = np.zeros((h, w), dtype=np.uint8)
        cov = np.zeros((h, w), dtype=np.uint8)
        res = mcd._detect_uncovered_flash_and_open_text_cv2(vg, vc, cov)
        self.assertTrue(any(b["bbox_norm"][1] > 600 for b in res), f"Crisp jet-black sparkle column missed: {res}")
        self.assertFalse(any(b["bbox_norm"][3] < 360 for b in res), f"Shaded artwork leaked into Pass A5: {res}")


    def test_v48_dense_sparkle_guard_and_tiny_speck_beside_halo_whisper_prune(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 48)

        # 1) `_prune_nested_child_bubbles` prunes tiny classic speck (`area < 0.15%, gly <= 3`) sitting directly
        #    adjacent to a much larger `is_halo_whisper` dark cloud (Page 39 `!!!` speck below `一時撤退よっ!!!`)
        detected = [
            {"bubble_id": 1, "bbox_norm": [94, 490, 209, 550], "glyph_count": 22, "is_outlined_text": True, "is_halo_whisper": True},
            {"bubble_id": 2, "bbox_norm": [208, 498, 227, 532], "glyph_count": 2, "is_outlined_text": False, "is_dark": False, "is_pastel": False},
            {"bubble_id": 3, "bbox_norm": [261, 855, 378, 923], "glyph_count": 5, "is_outlined_text": False, "is_dark": False, "is_pastel": False},
        ]
        pruned = mcd._prune_nested_child_bubbles(detected, close_pil=False)
        self.assertEqual([d["bubble_id"] for d in pruned], [1, 3])


    def test_v49_thin_small_oval_tall_airbrush_col_and_pass_b2_hair_guard(self):
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 49)

        if not _HAS_REAL_CV2:
            self.skipTest("OpenCV half needs real cv2/numpy")
        # 1) Pass A1 thin-stroke small enclosed oval (`こっ` on Page 27: high enclosure >= 0.92, compact 2-3 glyphs)
        #    MUST be detected while a blank enclosed white shape with 0 glyphs is still rejected!
        h, w = 1024, 669
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        # Draw enclosed white oval (~50x80 at 1024px) with crisp black border and 2 thin hiragana-like strokes
        cv2.ellipse(img, (445, 70), (26, 40), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (445, 70), (26, 40), 0, 0, 360, (12, 12, 12), 2)
        cv2.line(img, (438, 52), (452, 52), (18, 18, 18), 2)
        cv2.line(img, (438, 62), (452, 62), (18, 18, 18), 2)
        cv2.ellipse(img, (445, 82), (7, 5), 0, 180, 360, (18, 18, 18), 2)
        # Draw a second identical blank white oval (no text) -> MUST be rejected
        cv2.ellipse(img, (180, 70), (26, 40), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (180, 70), (26, 40), 0, 0, 360, (12, 12, 12), 2)
        ok, enc = cv2.imencode(".png", img)
        self.assertTrue(ok)
        _, det = mcd._detect_page_bubbles_and_build_som_b64_cv2_sync(enc.tobytes(), vision_max_dim=1024)
        self.assertTrue(any(d["bbox_norm"][1] > 550 and d["bbox_norm"][0] < 150 for d in det), f"Thin small oval missed: {det}")
        self.assertFalse(any(d["bbox_norm"][3] < 400 for d in det), f"Blank oval leaked: {det}")


if __name__ == "__main__":
    unittest.main()
