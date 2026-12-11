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
        self.assertEqual(mt.MAX_MANGA_BATCH_PAGES, 48)
        self.assertEqual(mt.MAX_MANGA_VISION_BATCH_PAGES, 6)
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
        self.assertEqual(len(calls), 4)
        self.assertEqual([c[0] for c in calls], [5, 5, 5, 5])
        # Batch 2 receives carryover Thai character name + recent page summaries from Batch 1
        self.assertIn("อาเกโนะ", calls[1][1])
        self.assertIn("สรุปฉาก p05.jpg", calls[1][1])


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


    def test_48_page_12_part_limits_and_tail_continuation_skips_cached_parts(self):
        self.assertEqual(mt.MAX_MANGA_BATCH_PAGES, 48)
        self.assertEqual(mt.MAX_MANGA_VISION_BATCH_PAGES, 6)
        # 24 pages splits into 4 balanced 6-page Vision batches (sharp 1120px furigana!)
        m_chunks = mt._split_pages_into_balanced_vision_batches(list(range(24)), mt.MAX_MANGA_VISION_BATCH_PAGES)
        self.assertEqual([len(c) for c in m_chunks], [6, 6, 6, 6])

        # Extract Part 6 tail tweet ID from 6-part cached embed metadata
        meta_6p = [
            "=== Embedded X (Twitter) Post Metadata & Caption ===\n"
            "Platform: X (Twitter) Multi-Part Thread (6 Connected Parts) | Root URL: https://x.com/artist/status/1001\n"
            "[Part 1/6 — https://x.com/artist/status/1001 (4 photo(s))]\nCaption: 1/11\n"
            "[Part 6/6 — https://x.com/artist/status/1006 (4 photo(s))]\nCaption: 6/11"
        ]
        h, tid = asyncio.run(mt._extract_tail_tweet_from_embed_meta(meta_6p, None, None))
        self.assertEqual((h, tid), ("artist", "1006"))

        # Continuation fetches ONLY Parts 7..8 and skips already-cached image dedup keys
        fake_tweets = {
            "1006": {"id": "1006", "conversation_id": "1001", "author_name": "Art", "author_handle": "artist", "text": "6/11", "url": "https://x.com/artist/status/1006", "created_timestamp": 106, "replying_to": "artist", "replying_to_status": "1005", "photos": ["https://pbs.twimg.com/media/OLD1.jpg"]},
            "1007": {"id": "1007", "conversation_id": "1001", "author_name": "Art", "author_handle": "artist", "text": "7/11", "url": "https://x.com/artist/status/1007", "created_timestamp": 107, "replying_to": "artist", "replying_to_status": "1006", "photos": ["https://pbs.twimg.com/media/OLD1.jpg", "https://pbs.twimg.com/media/NEW1.jpg"]},
            "1008": {"id": "1008", "conversation_id": "1001", "author_name": "Art", "author_handle": "artist", "text": "8/11", "url": "https://x.com/artist/status/1008", "created_timestamp": 108, "replying_to": "artist", "replying_to_status": "1007", "photos": ["https://pbs.twimg.com/media/NEW2.jpg"]},
        }

        async def _fake_single(sn, t_id):
            return fake_tweets.get(t_id)

        async def _fake_pool(t_id, author, include_profile_scan=False):
            return [fake_tweets["1007"], fake_tweets["1008"]]

        downloaded_urls = []

        async def _fake_dl(u, referer=""):
            downloaded_urls.append(u)
            return b"JPEGDATA", u.rsplit("/", 1)[-1]

        with (
            patch.object(mc, "_fetch_single_x_tweet_normalized", side_effect=_fake_single),
            patch.object(mc, "_fetch_x_thread_candidates_from_fxembed_v2", side_effect=_fake_pool),
            patch.object(mc, "_download_remote_image_safe", side_effect=_fake_dl),
        ):
            extra_imgs, extra_meta = asyncio.run(
                mc.fetch_x_thread_continuation_after_part_async(
                    "artist", "1006", existing_dedup_keys={"twimg:OLD1"}, max_extra_parts=6, max_extra_images=24
                )
            )
        self.assertEqual(len(extra_imgs), 2)
        self.assertEqual(downloaded_urls, ["https://pbs.twimg.com/media/NEW1.jpg", "https://pbs.twimg.com/media/NEW2.jpg"])
        self.assertIn("Extended X (Twitter) Thread Continuation", extra_meta[0])


    def test_root_tweet_id_fallback_and_accounted_bids_alignment_when_batch1_fails(self):
        # 1) Root tweet ID extracted from [Part 1/6 — ...] is used as conversation_id fallback on Part 6!
        meta_6p = [
            "=== Embedded X (Twitter) Post Metadata & Caption ===\n"
            "Platform: X (Twitter) Multi-Part Thread (6 Connected Parts) | Root URL: https://x.com/artist/status/9001\n"
            "[Part 1/6 — https://x.com/artist/status/9001 (4 photo(s))]\nCaption: 1/11\n"
            "[Part 6/6 — https://x.com/artist/status/9006 (4 photo(s))]\nCaption: 6/11"
        ]
        self.assertEqual(mt._extract_root_tweet_id_from_embed_meta(meta_6p), "9001")

        # Anchor Part 6 omits `conversation_id`, Part 7 has `conversation_id="9001"` (not "9006")
        fake_tweets = {
            "9006": {"id": "9006", "conversation_id": "", "author_name": "Art", "author_handle": "artist", "text": "6/11", "url": "https://x.com/artist/status/9006", "created_timestamp": 106, "replying_to": "artist", "replying_to_status": "9005", "photos": ["https://pbs.twimg.com/media/OLD6.jpg"]},
            "9007": {"id": "9007", "conversation_id": "9001", "author_name": "Art", "author_handle": "artist", "text": "", "url": "https://x.com/artist/status/9007", "created_timestamp": 107, "replying_to": "artist", "replying_to_status": "", "photos": ["https://pbs.twimg.com/media/NEW7.jpg"]},
        }

        async def _fake_single(sn, t_id):
            return fake_tweets.get(t_id)

        async def _fake_pool(t_id, author, include_profile_scan=False):
            return [fake_tweets["9007"]]

        async def _fake_dl(u, referer=""):
            return b"JPEGDATA", u.rsplit("/", 1)[-1]

        with (
            patch.object(mc, "_fetch_single_x_tweet_normalized", side_effect=_fake_single),
            patch.object(mc, "_fetch_x_thread_candidates_from_fxembed_v2", side_effect=_fake_pool),
            patch.object(mc, "_download_remote_image_safe", side_effect=_fake_dl),
        ):
            extra_imgs, _ = asyncio.run(
                mc.fetch_x_thread_continuation_after_part_async(
                    "artist", "9006", existing_dedup_keys={"twimg:OLD6"}, max_extra_parts=6, max_extra_images=24, root_tweet_id="9001"
                )
            )
        self.assertEqual(len(extra_imgs), 1)
        self.assertEqual(extra_imgs[0][1], "NEW7.jpg")

        # 2) If Sub-Batch 1 fails (0 bubbles, no accounted bids) and Sub-Batch 2 succeeds,
        # `_LAST_BATCH_ACCOUNTED_BIDS[req_id]` MUST align Sub-Batch 2 at indices 5..9 (NOT 0..4)!
        call_n = {"n": 0}

        async def _fake_sub(pages_in, lang, series_context_hint="", req_id="", progress_cb=None, batch_label=""):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return [([], "") for _ in pages_in], [[{"bubble_id": 1}] for _ in pages_in], True
            mt._LAST_BATCH_ACCOUNTED_BIDS[req_id] = [{1, 2} for _ in pages_in]
            return [([{"bubble_id": 1, "translated_text": "โอเค"}], "s") for _ in pages_in], [[{"bubble_id": 1}] for _ in pages_in], False

        pages_10 = [(f"/tmp/p{i}.bin", f"p{i}.jpg") for i in range(1, 11)]
        with (
            patch.object(mt, "_extract_and_translate_manga_single_batch", side_effect=_fake_sub),
            patch.object(mt, "release_unused_memory", return_value=(100.0, 100.0)),
        ):
            asyncio.run(mt.extract_and_translate_manga_pages_batch(pages_10, "Thai", req_id="mb-align"))
        acc = mt._LAST_BATCH_ACCOUNTED_BIDS.pop("mb-align", [])
        mt._LAST_BATCH_DEGRADED_PAGES.pop("mb-align", None)
        self.assertEqual(len(acc), 10)
        self.assertEqual(acc[:5], [set(), set(), set(), set(), set()])
        self.assertEqual(acc[5:], [{1, 2}] * 5)


    def test_v17_28_cf_multi_image_ocr_subchunks_12_images_into_6_plus_6(self):
        # 12 images sent to `_call_cf_multi_image_batch` must split into 2 balanced 6-image sub-calls
        # so Cloudflare Workers AI never times out on 12-page multi-image OCR batches!
        posted_img_counts = []

        class _FakeResp:
            status = 200
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def json(self):
                return {"choices": [{"message": {"content": "1. [Series]: OK\n2. [Story]: OK"}}]}

        class _FakeSess:
            def post(self, url, headers=None, json=None, timeout=None):
                imgs_in = [p for p in json["messages"][1]["content"] if p.get("type") == "image_url"]
                posted_img_counts.append(len(imgs_in))
                return _FakeResp()

        enc_12 = [("B64", "image/jpeg", f"p{i:02d}.jpg") for i in range(1, 13)]
        with (
            patch.object(mc, "CF_ACCOUNT_ID", "acc"),
            patch.object(mc, "CF_API_TOKEN", "tok"),
            patch.object(mc, "get_http_session", return_value=_FakeSess()),
        ):
            out = asyncio.run(mc._call_cf_multi_image_batch(enc_12, "Analyze pages", timeout_sec=50))
        self.assertEqual(posted_img_counts, [6, 6])
        self.assertIn("Part 1/2", out)
        self.assertIn("Part 2/2", out)


    def test_v17_29_batch_ocr_encode_params_preserve_furigana_sharpness(self):
        dim12, q12, _ = mc.get_batch_ocr_encode_params(12)
        dim6, q6, _ = mc.get_batch_ocr_encode_params(6)
        self.assertGreaterEqual(dim12, 960)
        self.assertGreaterEqual(q12, 82)
        self.assertGreaterEqual(dim6, 1024)
        self.assertGreaterEqual(q6, 84)


    def test_v17_30_multi_batch_ocr_backpropagates_later_furigana_roster(self):
        # Batch 1 sees un-furigana'd Kanji; Batch 2 sees furigana-confirmed roster.
        # Merged MultiImageOCR must prepend Batch 2's verified roster right at the top!
        call_n = {"n": 0}

        async def _fake_batch(target_list, post_meta_hint="", pre_triage=None, preencoded_first=None, page_offset=0, total_all_pages=0):
            call_n["n"] += 1
            if call_n["n"] == 1:
                out = (
                    "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                    "[ImageTriage: type=manga_comic | conf=0.95 | has_japanese_dialogue=True]\n"
                    "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
                    " - [Canonical Character Names & Terms]: SampleA / SampleA / แซมเปิลเอ\n"
                    "2. [Page-by-Page Story]: Pages 1..12"
                )
            else:
                out = (
                    "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                    "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
                    " - [Canonical Character Names & Terms]: SampleB(さんぷる) / SampleB / แซมเปิลบี\n"
                    "2. [Page-by-Page Story]: Pages 13..24"
                )
            return out, {"image_type": "manga_comic", "image_type_confidence": 0.95, "has_japanese_dialogue": True}

        imgs_24 = [(b"img", f"p{i:02d}.jpg", f"https://x.com/i/{i}") for i in range(1, 25)]
        with (
            patch.object(mc, "_extract_multi_images_single_vision_batch", side_effect=_fake_batch),
            patch.object(mc, "release_unused_memory", return_value=(120.0, 118.0)),
        ):
            merged = asyncio.run(mc.extract_multi_images_batch_ocr(imgs_24))
        self.assertIn("Verified Full-Thread Character Roster", merged.splitlines()[2])
        self.assertIn("แซมเปิลบี", merged[:800])


    def test_v17_31_anchor_batch_forwards_prefer_anchor_model_only_to_batch1(self):
        seen_anchor_flags = []

        async def _fake_single_kw(pages_in, lang, series_context_hint="", req_id="", progress_cb=None, batch_label="", prefer_anchor_model=False):
            seen_anchor_flags.append(prefer_anchor_model)
            return [([{"bubble_id": 1, "translated_text": "โอเค"}], "s") for _ in pages_in], [[{"bubble_id": 1}] for _ in pages_in], False

        pages_10 = [(f"/tmp/p{i}.bin", f"p{i}.jpg") for i in range(1, 11)]
        with (
            patch.object(mt, "_extract_and_translate_manga_single_batch", side_effect=_fake_single_kw),
            patch.object(mt, "release_unused_memory", return_value=(100.0, 100.0)),
        ):
            asyncio.run(
                mt.extract_and_translate_manga_pages_batch(
                    pages_10, "Thai", req_id="mb-anchor", prefer_anchor_model=True
                )
            )
        self.assertEqual(seen_anchor_flags, [True, False])


class EmbedSummaryAnchorAndAuthorCleanTests(unittest.TestCase):
    def test_clean_social_author_display_name_strips_promo_tail_and_preserves_normal_names(self):
        core, tail = mc._clean_social_author_display_name(
            "林哲也☆ 冬コミ3日目(木)“ね”49a(西1ホール) 漫画『テスト』個人連載中！"
        )
        self.assertEqual(core, "林哲也")
        self.assertIn("冬コミ", tail)

        # Normal Japanese & English artist names stay 100% verbatim
        for intact in ("林哲也", "KOTATSU ROOM", "水あさと", "Artist Name Illustration"):
            c2, t2 = mc._clean_social_author_display_name(intact)
            self.assertEqual(c2, intact)
            self.assertEqual(t2, "")

    def test_manga_batch1_multi_image_ocr_promotes_full_flash_ahead_of_lite(self):
        seen_pref = []

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "manga_comic",
                "image_type_confidence": 0.96,
                "has_japanese_dialogue": True,
                "needs_source_lookup": False,
            }

        async def _fake_gemini_batch(encoded_images, batch_prompt, **kwargs):
            seen_pref.append((kwargs.get("page_offset", 0), kwargs.get("preferred_models")))
            self.assertIn("ONLY for proper character names", batch_prompt)
            return "=== Unified Multi-Image Visual & OCR Analysis (2 Images) ===\n1. [Series]: OK"

        imgs = [(b"a", "p1.jpg", "https://x.com/1"), (b"b", "p2.jpg", "https://x.com/2")]
        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "CF_ACCOUNT_ID", ""),
            patch.object(mc, "CF_API_TOKEN", ""),
            patch.object(mc, "_compress_image_for_vision_ocr_sync", return_value=("AAA", "image/jpeg", True)),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_multi_image_batch", side_effect=_fake_gemini_batch),
            patch.object(mc, "get_google_model_cooldown", return_value=0.0),
        ):
            asyncio.run(mc._extract_multi_images_single_vision_batch(imgs, page_offset=0, total_all_pages=2))
            asyncio.run(mc._extract_multi_images_single_vision_batch(imgs, page_offset=12, total_all_pages=24))

        self.assertEqual(len(seen_pref), 2)
        # Batch 1 (`page_offset=0`) promotes full-tier Flash ahead of flash-lite!
        self.assertIsNotNone(seen_pref[0][1])
        self.assertEqual(seen_pref[0][1][0], mc.GEMINI_PREVIEW_MODEL)
        # Batch 2 (`page_offset=12`) stays on fast default chain (`None`)
        self.assertIsNone(seen_pref[1][1])


class MultiBatchRosterCarryoverAndNonMangaSafetyTests(unittest.TestCase):
    def test_extract_roster_handles_thai_markdown_and_unnumbered_headings(self):
        b1_thai = (
            "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
            "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
            "### 1. [การระบุชื่อซีรีส์และตัวละคร]\n"
            "* **ชื่อซีรีส์:** テスト漫画 (Test Manga)\n"
            "* **ตัวละครหลัก:**\n"
            "* **Aoi (蒼 - あおい) / อาโออิ:** ตัวเอก\n"
            "* **Ren (蓮 - れん) / เร็น:** เพื่อนสนิท\n"
            "---\n"
            "### 2. [รายละเอียดเนื้อเรื่องและบทสนทนาหน้าต่อหน้า]\n"
            "**หน้า 1** (4 ช่อง)"
        )
        extracted_b1 = mc._extract_ocr_carryover_roster(b1_thai)
        self.assertIn("蒼 - あおい", extracted_b1)
        self.assertIn("蓮 - れん", extracted_b1)
        self.assertNotIn("หน้า 1", extracted_b1)

        b2_unnum = (
            "### Series / Franchise & Character Identification\n"
            "- **Series / Franchise**: Unknown / Unconfirmed Series\n"
            "- **Characters Appearing**:\n"
            "- **蒼** (`Sou`) — wrong onyomi guess\n"
            "---\n"
            "### Page-by-Page Story, Framing & Panel-by-Panel Dialogue/SFX\n"
            "#### Page 13"
        )
        extracted_b2 = mc._extract_ocr_carryover_roster(b2_unnum)
        self.assertIn("Unknown / Unconfirmed Series", extracted_b2)
        self.assertNotIn("Page 13", extracted_b2)

        # Furigana-confirmed Batch 1 roster MUST outscore un-furigana'd Unknown-Series Batch 2!
        s1 = mc._score_ocr_carryover_roster(extracted_b1, batch_idx=1)
        s2 = mc._score_ocr_carryover_roster(extracted_b2, batch_idx=2)
        self.assertGreater(s1, s2)

    def test_batch1_thai_furigana_roster_carries_to_batch2_and_wins_over_unknown_batch2(self):
        seen_meta = []

        async def _fake_batch(target_list, post_meta_hint="", pre_triage=None, preencoded_first=None, page_offset=0, total_all_pages=0):
            seen_meta.append(post_meta_hint)
            if page_offset == 0:
                out = (
                    "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                    "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
                    "### 1. [การระบุชื่อซีรีส์และตัวละคร]\n"
                    "* **ชื่อซีรีส์:** テスト作品\n"
                    "* **Aoi (蒼 - あおい) / อาโออิ:** ตัวเอก\n"
                    "* **Ren (蓮 - れん) / เร็น:** เพื่อนสนิท\n"
                    "---\n"
                    "### 2. [รายละเอียดเนื้อเรื่อง]\n"
                    "หน้า 1..12"
                )
            else:
                out = (
                    "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                    "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
                    "### Series / Franchise & Character Identification\n"
                    "- **Series / Franchise**: Unknown / Unconfirmed Series\n"
                    "- **蒼** (`Sou`) — unconfirmed guess\n"
                    "---\n"
                    "### Page-by-Page Story\n"
                    "Page 13..24"
                )
            return out, {"image_type": "manga_comic", "image_type_confidence": 0.99, "has_japanese_dialogue": True}

        imgs_24 = [(b"img", f"p{i:02d}.jpg", f"https://x.com/i/{i}") for i in range(1, 25)]
        with (
            patch.object(mc, "_extract_multi_images_single_vision_batch", side_effect=_fake_batch),
            patch.object(mc, "release_unused_memory", return_value=(120.0, 118.0)),
        ):
            merged = asyncio.run(mc.extract_multi_images_batch_ocr(imgs_24, post_meta_hint="Author / Artist: Test (@t)"))

        # Batch 2 MUST receive Batch 1's extracted Thai-headed roster!
        self.assertIn("Previous Batch Character Roster", seen_meta[1])
        self.assertIn("蒼 - あおい", seen_meta[1])
        # Final prepended Verified Full-Thread Character Roster MUST keep Batch 1's confirmed furigana roster!
        self.assertIn("Verified Full-Thread Character Roster", merged.splitlines()[2])
        roster_hdr_block = merged.split("--- Batch 1/")[0]
        self.assertIn("蒼 - あおい", roster_hdr_block)
        self.assertNotIn("Sou", roster_hdr_block)

    def test_non_manga_technical_and_product_batches_have_no_manga_roster_hallucination(self):
        # 1) Technical code/document batches must NEVER inject a Character Roster header!
        async def _fake_doc_batch(target_list, post_meta_hint="", pre_triage=None, preencoded_first=None, page_offset=0, total_all_pages=0):
            self.assertNotIn("Character Roster", post_meta_hint)
            return (
                "=== Unified Multi-Image Visual & OCR Analysis (8 Images) ===\n"
                "[ImageTriage: type=document_table | conf=0.94 | has_japanese_dialogue=False]\n"
                "1. [Financial Summary Table]: Q1 Revenue = $120,000\n"
                "2. [Details]: Row 1..10",
                {"image_type": "document_table", "image_type_confidence": 0.94, "has_japanese_dialogue": False},
            )

        imgs_16 = [(b"doc", f"d{i:02d}.png", f"https://example.com/{i}") for i in range(1, 17)]
        with (
            patch.object(mc, "_extract_multi_images_single_vision_batch", side_effect=_fake_doc_batch),
            patch.object(mc, "release_unused_memory", return_value=(100.0, 99.0)),
        ):
            merged_doc = asyncio.run(mc.extract_multi_images_batch_ocr(imgs_16))
        self.assertNotIn("Character Roster", merged_doc)
        self.assertNotIn("Thai spellings", merged_doc)

        # 2) Real-world product multi-batch uses neutral Product Identification carryover (no Thai-spelling lock!)
        seen_prod_meta = []

        async def _fake_prod_batch(target_list, post_meta_hint="", pre_triage=None, preencoded_first=None, page_offset=0, total_all_pages=0):
            seen_prod_meta.append(post_meta_hint)
            return (
                "=== Unified Multi-Image Visual & OCR Analysis (8 Images) ===\n"
                "[ImageTriage: type=real_world_product | conf=0.96 | has_japanese_dialogue=False]\n"
                "1. [Subject / Franchise / Product Identification]: Bandai 1/500 Scale Model Kit\n"
                "2. [Angle-by-Angle Details & Visible Text]: Box art and runner sprues",
                {"image_type": "real_world_product", "image_type_confidence": 0.96, "has_japanese_dialogue": False},
            )

        with (
            patch.object(mc, "_extract_multi_images_single_vision_batch", side_effect=_fake_prod_batch),
            patch.object(mc, "release_unused_memory", return_value=(100.0, 99.0)),
        ):
            merged_prod = asyncio.run(mc.extract_multi_images_batch_ocr(imgs_16))
        self.assertIn("Previous Batch Subject / Product Identification", seen_prod_meta[1])
        self.assertIn("Verified Full-Thread Subject / Product Identification", merged_prod)
        self.assertNotIn("Thai spellings", merged_prod)

    def test_chat_pipeline_path_b_keeps_preview_flash_before_flash_lite(self):
        from pathlib import Path
        cp_src = (Path(__file__).resolve().parent.parent / "chat_pipeline.py").read_text(encoding="utf-8")
        self.assertIn(
            "(GEMINI_CODE_FLASH_MODEL, GEMINI_PREVIEW_MODEL, GEMINI_SEARCH_MODEL, GEMINI_FALLBACK_MODEL)",
            cp_src,
        )
        self.assertIn('or (is_japanese_or_social_media and "--- Batch 1/" in user_content)', cp_src)


    def test_v17_39_batch2_keeps_full_roster_ahead_of_long_thread_metadata(self):
        seen_prompts = []

        async def _fake_gemini_batch(encoded_images, batch_prompt, **kwargs):
            seen_prompts.append(batch_prompt)
            if kwargs.get("page_offset", 0) == 0:
                return (
                    "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                    "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
                    "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
                    "- **Series Title**: テスト漫画\n"
                    "- **Character Identification**:\n"
                    "  - **蒼(あおい) / Aoi / อาโออิ**: Spiky haired boy protagonist.\n"
                    "  - **蓮(れん) / Ren / เร็น**: Calm dark-haired childhood friend.\n"
                    "  - **星(ほし) / Hoshi / โฮชิ**: Older sister neighbor with glasses.\n"
                    "2. [Page-by-Page Story]: Pages 1..12"
                )
            return (
                "=== Unified Multi-Image Visual & OCR Analysis (12 Images) ===\n"
                "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
                "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
                "- **Series Title**: テスト漫画\n"
                "2. [Page-by-Page Story]: Pages 13..24"
            )

        # Simulate a long 6-part X thread metadata header (>1100 chars) that previously truncated Batch 1's roster at [:1400]!
        long_thread_meta = (
            "=== Embedded X (Twitter) Post Metadata & Caption ===\n"
            "Author / Artist: TestAuthor (@test_auth)\n"
            + "\n".join(
                f"[Part {i}/6 — https://x.com/test_auth/status/200000000000000000{i} (4 photo(s))]\n"
                f"Caption: 長いテスト用スレッドのキャプション説明文 ({i}/11) #manga #comic #test"
                for i in range(1, 7)
            )
        )
        self.assertGreater(len(long_thread_meta), 800)
        imgs_24 = [(b"img", f"p{i:02d}.jpg", f"https://x.com/i/{i}") for i in range(1, 25)]
        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "CF_ACCOUNT_ID", ""),
            patch.object(mc, "CF_API_TOKEN", ""),
            patch.object(mc, "_compress_image_for_vision_ocr_sync", return_value=("AAA", "image/jpeg", True)),
            patch.object(
                mc,
                "triage_image_with_decision_1",
                return_value={"image_type": "manga_comic", "image_type_confidence": 0.99, "has_japanese_dialogue": True, "needs_source_lookup": False},
            ),
            patch.object(mc, "_call_gemini_multi_image_batch", side_effect=_fake_gemini_batch),
            patch.object(mc, "get_google_model_cooldown", return_value=0.0),
            patch.object(mc, "release_unused_memory", return_value=(120.0, 118.0)),
        ):
            asyncio.run(mc.extract_multi_images_batch_ocr(imgs_24, post_meta_hint=long_thread_meta))

        self.assertEqual(len(seen_prompts), 2)
        # Batch 2 prompt MUST include ALL 3 characters from Batch 1's roster (NOT sliced off by [:1400]!)
        self.assertIn("Previous Batch Character Roster", seen_prompts[1])
        self.assertIn("蒼(あおい) / Aoi / อาโออิ", seen_prompts[1])
        self.assertIn("蓮(れん) / Ren / เร็น", seen_prompts[1])
        self.assertIn("星(ほし) / Hoshi / โฮชิ", seen_prompts[1])


if __name__ == "__main__":
    unittest.main()
