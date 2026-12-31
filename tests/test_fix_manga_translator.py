"""Regression tests for the L6a manga translator review findings."""

import asyncio
import json
import os
import time
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import manga_translator as mt


def _bubble(bid, src, tr, flag=True):
    return {"bubble_id": bid, "should_translate": flag, "source_text": src, "translated_text": tr}


class MangaTranslatorFixTests(unittest.TestCase):
    def test_thai_question_is_not_flagged_as_truncated(self):
        self.assertFalse(mt._is_stage1_severely_truncated_draft(
            "本当にそれでいいと思っているの？", "คิดว่าดีแล้วเหรอ", "Thai"))

    def test_english_page_is_translated_but_labels_on_japanese_page_stay(self):
        english = [_bubble(1, "I will never forgive you!", "ฉันไม่ยกโทษให้!")]
        self.assertEqual(len(mt._normalize_and_validate_bubbles(english, "Thai")), 1)
        self.assertEqual(mt._normalize_and_validate_bubbles(english, "English"), [])
        sheet = [_bubble(1, "Character Profile", "ประวัติ"), _bubble(2, "年齢", "อายุ")]
        self.assertEqual([b["bubble_id"] for b in mt._normalize_and_validate_bubbles(sheet, "Thai")], [2])

    def test_polish_chunk_rejects_renumbered_keys(self):
        self.assertEqual(mt._scope_polish_map({0: "a", 1: "b"}, {22, 23}, 0), {})
        self.assertEqual(mt._scope_polish_map({0: "a", 1: "b", 22: "c"}, {22, 23}, 0), {})
        self.assertEqual(mt._scope_polish_map({0: "a", 9: "x"}, {0, 1}, 0), {0: "a"})
        self.assertEqual(mt._scope_polish_map({22: "a", 23: "b"}, {22, 23}, 0), {22: "a", 23: "b"})

    def test_extra_and_bad_page_numbers_never_replace_real_pages(self):
        def pages(nums):
            return json.dumps({"pages": [
                {"page_index": n, "summary": f"s{i}", "bubbles": []} for i, n in enumerate(nums, 1)
            ]})

        def sums(raw, count):
            return [s for _, s in mt._parse_manga_pages_batch_json(raw, count, "Thai")]

        self.assertEqual(sums(pages([1, 2, 3, 4, 5, 6]), 3), ["s1", "s2", "s3"])
        self.assertEqual(sums(pages(["one", 2]), 2), ["s1", "s2"])
        self.assertEqual(sums(pages([0, 1]), 2), ["s1", "s2"])
        self.assertEqual(sums(pages([2, 2]), 3), ["", "s1", ""])

    def test_source_language_phrase_does_not_pick_the_target(self):
        self.assertEqual(mt._detect_target_translation_lang("แปลจากภาษาอังกฤษ")[0], "th")
        self.assertEqual(mt._detect_target_translation_lang("แปลอังกฤษเป็นไทย")[0], "th")
        self.assertEqual(mt._detect_target_translation_lang("แปลเป็นภาษาอังกฤษ")[0], "en")

    def test_punctuation_reply_to_tiny_exclamation_is_valid(self):
        self.assertTrue(mt._is_valid_target_script("?!", "えっ！？", "English"))
        self.assertFalse(mt._is_valid_target_script("?!", "待ってください！？", "English"))

    def test_two_real_bubbles_with_the_same_line_both_stay(self):
        cv = [
            {"bubble_id": i, "glyph_count": 10, "rect_fill": 0.8, "solidity": 0.95, "bbox_norm": box}
            for i, box in ((1, [100, 100, 200, 200]), (2, [100, 220, 200, 320]))
        ]
        bubbles = [_bubble(i, "やめてよ！", "หยุดนะ!") for i in (1, 2)]
        kept = mt._dedupe_hallucinated_page_bubbles([(bubbles, "")], [cv])[0][0]
        self.assertEqual([b["bubble_id"] for b in kept], [1, 2])

    def test_live_job_folder_survives_stale_prune(self):
        root = os.path.join(mt.tempfile.gettempdir(), "l6a_fix_jobs")
        with patch.object(mt, "MANGA_STREAM_TMP_ROOT", root):
            first = mt._create_manga_job_dir_sync("queued")
            os.utime(first, (time.time() - 3000,) * 2)
            second = mt._create_manga_job_dir_sync("new")
            try:
                self.assertTrue(os.path.isdir(first))
            finally:
                mt._cleanup_manga_job_dir_sync(first)
                mt._cleanup_manga_job_dir_sync(second)
                os.rmdir(root)

    def _recover(self, accounted, unavailable):
        calls = []

        async def _fake_single(src, fn, lang, series_context_hint="", req_id=""):
            calls.append(fn)
            return [], "", []

        pages = [(f"p{i}", f"p{i}.jpg") for i in range(3)]
        cv = [[{"bubble_id": 1, "glyph_count": 8}] for _ in pages]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_single):
            asyncio.run(mt._recover_omitted_pages_async(
                pages, [([], "") for _ in pages], cv, "Thai",
                accounted_bids_per_page=accounted, service_unavailable=unavailable,
            ))
        return len(calls)

    def test_recovery_skips_answered_pages_and_stops_during_outage(self):
        self.assertEqual(self._recover([{1}, {1}, {1}], False), 0)
        self.assertEqual(self._recover(None, True), 1)
        self.assertEqual(self._recover(None, False), 3)

    def test_upload_groups_fit_the_size_limit(self):
        class _Fp:
            name = __file__

        class _File:
            fp = _Fp()

        size = os.path.getsize(__file__)
        with patch.object(mt, "_DISCORD_UPLOAD_LIMIT_BYTES", size * 2):
            groups = mt._group_files_by_upload_size([_File() for _ in range(5)])
        self.assertEqual([len(g) for g in groups], [2, 2, 1])


    def test_cloudflare_sub_chunks_get_a_prompt_for_their_own_page_count(self):
        import config

        prompts = []

        class _Resp:
            status = 200

            def __init__(self, n):
                self.n = n

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def json(self):
                content = json.dumps({"pages": [
                    {"page_index": i, "summary": "s", "bubbles": [
                        {"bubble_id": 1, "should_translate": True, "source_text": "あ", "translated_text": "ok"}]}
                    for i in range(1, self.n + 1)]})
                return {"choices": [{"message": {"content": content}}]}

        class _Session:
            def post(self, url, headers=None, json=None, timeout=None):
                parts = json["messages"][1]["content"]
                prompts.append(parts[-1]["text"])
                return _Resp(sum(1 for p in parts if p["type"] == "image_url"))

        with (
            patch.object(config, "CF_ACCOUNT_ID", "a"),
            patch.object(config, "CF_API_TOKEN", "t"),
            patch.object(mt, "GEMINI_API_KEY", ""),
            patch.object(mt, "OPENROUTER_API_KEY", ""),
            patch.object(mt, "get_http_session", return_value=_Session()),
            patch.object(mt, "_detect_page_bubbles_from_source_sync", return_value=("eA==", [{"bubble_id": 1}])),
        ):
            results, _, unavailable = asyncio.run(mt._extract_and_translate_manga_single_batch(
                [(b"x", f"p{i}.jpg") for i in range(5)], "English", req_id="mb-cf"))

        self.assertFalse(unavailable)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(b for b, _ in results))
        self.assertEqual(sorted(p.count("all 3 page(s)") + p.count("all 2 page(s)") > 0 for p in prompts), [True, True])
        for prompt in prompts:
            self.assertNotIn("5 page", prompt)
            self.assertNotIn("When translating to Thai", prompt)

    def test_failed_job_tells_the_user(self):
        import image_engine

        sent = []

        async def _fake_send(channel, reply_to, content=None, **kwargs):
            sent.append(content)

        class _Attachment:
            filename = "p.jpg"

            async def read(self):
                raise OSError("download failed")

        class _Channel:
            id = 1

        class _Message:
            id = 0
            reference = None
            content = "!manga th"
            attachments = [_Attachment()]
            channel = _Channel()

        with (
            patch.object(image_engine, "_send_or_reply", side_effect=_fake_send),
            patch.object(mt, "load_temp_image_cache", return_value=None),
        ):
            asyncio.run(mt.process_manga_translation_request(_Message(), "th"))
        self.assertEqual(len(sent), 1)


    def test_nmt_rescue_keeps_only_valid_output(self):
        answers = {"待って": "รอก่อน", "行くぞ": "let us go"}

        class _Resp:
            status = 200

            def __init__(self, text):
                self.text = text

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def json(self, content_type=None):
                return [[[self.text]]]

        class _Session:
            def get(self, url, **kwargs):
                from urllib.parse import unquote_plus

                return _Resp(answers[unquote_plus(url.split("&q=")[1])])

        async def _no_polish(*args, **kwargs):
            return {}, {}, "", 0.0

        bubbles = [_bubble(1, "待って", "待って"), _bubble(2, "行くぞ", "行くぞ")]
        with (
            patch.object(mt, "_polish_single_chunk_gemma_async", side_effect=_no_polish),
            patch.object(mt, "get_http_session", return_value=_Session()),
        ):
            out = asyncio.run(mt._polish_manga_translations_gemma_async([(bubbles, "")], "Thai"))
        self.assertEqual(out[0][0][0]["translated_text"], "รอก่อน")
        self.assertNotEqual(out[0][0][1]["translated_text"], "let us go")


if __name__ == "__main__":
    unittest.main()
