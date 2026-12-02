import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import _support  # noqa: F401

import config
import media_context as mc
import manga_translator as mt
import ui_interactions as ui


class MultiBatchSplittingTests(unittest.TestCase):
    def test_balanced_splitting_preserves_single_batch_up_to_12_and_balances_above_12(self):
        # 1..12 pages -> always 1 single batch (zero extra API calls / zero overhead)
        for n in (1, 2, 4, 8, 12):
            chunks = mc._split_items_into_balanced_batches(list(range(n)), 12)
            self.assertEqual([len(c) for c in chunks], [n], f"n={n}")
            m_chunks = mt._split_pages_into_balanced_vision_batches(list(range(n)), 12)
            self.assertEqual([len(c) for c in m_chunks], [n], f"manga n={n}")

        # 13..24 pages -> balanced batches of <= 12 (never an awkward 12+1 tail)
        expected = {
            13: [7, 6],
            14: [7, 7],
            15: [8, 7],
            16: [8, 8],
            20: [10, 10],
            24: [12, 12],
        }
        for n, exp_lens in expected.items():
            chunks = mc._split_items_into_balanced_batches(list(range(n)), 12)
            self.assertEqual([len(c) for c in chunks], exp_lens, f"mc n={n}")
            self.assertEqual([x for c in chunks for x in c], list(range(n)))
            m_chunks = mt._split_pages_into_balanced_vision_batches(list(range(n)), 12)
            self.assertEqual([len(c) for c in m_chunks], exp_lens, f"mt n={n}")
            self.assertEqual([x for c in m_chunks for x in c], list(range(n)))

    def test_limits_support_20_image_x_posts(self):
        self.assertEqual(config.MAX_TEMP_IMG_CACHE_IMAGES, 24)
        self.assertGreaterEqual(config.TEMP_IMG_CACHE_MAX_BYTES, 50 * 1024 * 1024)
        self.assertEqual(mc.MAX_BATCH_IMAGES, 24)
        self.assertEqual(mc.MAX_VISION_OCR_BATCH_SIZE, 12)
        self.assertEqual(mt.MAX_MANGA_BATCH_PAGES, 24)
        self.assertEqual(mt.MAX_MANGA_VISION_BATCH_PAGES, 12)
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 23))


class MultiBatchOcrExecutionTests(unittest.TestCase):
    def test_20_image_ocr_splits_into_10_plus_10_reuses_triage_and_carries_roster(self):
        batch_calls = []

        async def _fake_single_batch(
            target_list,
            post_meta_hint="",
            pre_triage=None,
            preencoded_first=None,
            page_offset=0,
            total_all_pages=0,
        ):
            batch_calls.append((len(target_list), page_offset, total_all_pages, post_meta_hint, pre_triage))
            out = (
                f"=== Unified Multi-Image Visual & OCR Analysis ({len(target_list)} Images) ===\n"
                "[ImageTriage: type=manga_comic | conf=0.91 | has_japanese_dialogue=True]\n"
                "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
                " - [Canonical Character Names & Terms]: SampleChar / SampleChar / แซมเปิลจัง\n"
                f"2. [Page-by-Page Story]: Pages {page_offset + 1}..{page_offset + len(target_list)}"
            )
            triage_out = {
                "image_type": "manga_comic",
                "image_type_confidence": 0.91,
                "has_japanese_dialogue": True,
                "needs_source_lookup": False,
            }
            return out, triage_out

        imgs = [(b"img", f"p{i:02d}.jpg", f"https://x.com/i/{i}") for i in range(1, 21)]
        with (
            patch.object(mc, "_extract_multi_images_single_vision_batch", side_effect=_fake_single_batch),
            patch.object(mc, "release_unused_memory", return_value=(120.0, 118.0)),
        ):
            merged = asyncio.run(mc.extract_multi_images_batch_ocr(imgs, post_meta_hint="Author / Artist: Test (@test)"))

        self.assertEqual(len(batch_calls), 2)
        self.assertEqual(batch_calls[0][:3], (10, 0, 20))
        self.assertEqual(batch_calls[1][:3], (10, 10, 20))
        # Batch 2 reuses Batch 1's triage and receives Batch 1's canonical character roster!
        self.assertIsNotNone(batch_calls[1][4])
        self.assertEqual(batch_calls[1][4]["image_type"], "manga_comic")
        self.assertIn("แซมเปิลจัง", batch_calls[1][3])
        self.assertIn("20 Images, 2 Batches", merged)
        self.assertIn("Pages 1..10", merged)
        self.assertIn("Pages 11..20", merged)


class MultiBatchMangaExecutionTests(unittest.TestCase):
    def test_20_page_manga_splits_into_10_plus_10_and_carries_glossary(self):
        calls = []

        async def _fake_single_manga_batch(
            pages_input,
            target_lang_name,
            series_context_hint="",
            req_id="",
            progress_cb=None,
            batch_label="",
        ):
            calls.append((len(pages_input), series_context_hint, batch_label))
            res = [
                (
                    [
                        {
                            "bubble_id": 1,
                            "speaker_or_note": "Heroine (female)",
                            "source_text": "明乃ちゃん！",
                            "translated_text": "อาเกโนะจัง!",
                        }
                    ],
                    f"สรุปฉาก {fname}",
                )
                for _, fname in pages_input
            ]
            cv = [[{"bubble_id": 1}] for _ in pages_input]
            return res, cv, False

        pages = [(f"/tmp/in_p{i:02d}.bin", f"p{i:02d}.jpg") for i in range(1, 21)]
        with (
            patch.object(mt, "_extract_and_translate_manga_single_batch", side_effect=_fake_single_manga_batch),
            patch.object(mt, "release_unused_memory", return_value=(120.0, 118.0)),
        ):
            all_res, all_cv, unavail = asyncio.run(
                mt.extract_and_translate_manga_pages_batch(pages, "Thai", series_context_hint="Post Meta", req_id="mb-test")
            )

        self.assertFalse(unavail)
        self.assertEqual(len(all_res), 20)
        self.assertEqual(len(all_cv), 20)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], 10)
        self.assertEqual(calls[1][0], 10)
        # Batch 2 receives carryover Thai character name + recent page summaries from Batch 1
        self.assertIn("อาเกโนะ", calls[1][1])
        self.assertIn("สรุปฉาก p10.jpg", calls[1][1])


class MangaAckMessageTests(unittest.TestCase):
    def test_temp_cache_count_and_ack_message_formatting(self):
        self.assertEqual(
            ui._format_manga_ack_message(1, "ภาษาไทย"),
            "เดี๋ยวฉันแปลหน้านี้เป็นภาษาไทยให้ รอสักครู่นะคะ",
        )
        self.assertEqual(
            ui._format_manga_ack_message(20, "ภาษาไทย"),
            "เดี๋ยวฉันแปลทั้ง 20 หน้านี้เป็นภาษาไทยให้ รอสักครู่นะคะ",
        )
        self.assertEqual(
            ui._format_manga_ack_message(4, "ภาษาอังกฤษ"),
            "เดี๋ยวฉันแปลทั้ง 4 หน้านี้เป็นภาษาอังกฤษให้ รอสักครู่นะคะ",
        )
        self.assertEqual(
            ui._format_manga_ack_message(0, "ภาษาไทย", has_link=True),
            "เดี๋ยวฉันดึงภาพจากลิงก์แล้วแปลเป็นภาษาไทยให้ รอสักครู่นะคะ",
        )

    def test_estimate_page_count_from_cache_attachments_and_ocr_ctx(self):
        # 1) Cache metadata hit (fast path — 0 image bytes read)
        fake_msg = SimpleNamespace(id=555, attachments=[], embeds=[], reference=None, content="https://x.com/a/status/1")
        with patch.object(ui, "get_temp_image_cache_count", return_value=18):
            self.assertEqual(ui._estimate_manga_page_count_for_ack(source_message=fake_msg), 18)

        # 2) Direct Discord attachments
        att_msg = SimpleNamespace(
            id=0,
            attachments=[SimpleNamespace(filename="p1.jpg"), SimpleNamespace(filename="p2.png"), SimpleNamespace(filename="note.txt")],
            embeds=[],
            reference=None,
            content="",
        )
        with patch.object(ui, "get_temp_image_cache_count", return_value=0):
            self.assertEqual(ui._estimate_manga_page_count_for_ack(source_message=att_msg), 2)

        # 3) Multi-image OCR context header fallback
        ctx_multi = "=== Unified Multi-Image Visual & OCR Analysis (16 Images, 2 Batches) ===\n..."
        with patch.object(ui, "get_temp_image_cache_count", return_value=0):
            self.assertEqual(ui._estimate_manga_page_count_for_ack(source_ctx=ctx_multi), 16)


if __name__ == "__main__":
    unittest.main()
