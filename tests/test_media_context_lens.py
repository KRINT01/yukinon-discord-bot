import asyncio
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import media_context as mc


class WebVerifyQueryFilters(unittest.TestCase):
    def test_blocks_generic_kana_exclamations_and_dialogue(self):
        for bad_q in (
            "なんじゃこりゃー",
            "なんじゃこりゃー!?!",
            "うわぁ！？",
            "きゃああああっ！",
            "え、ちょっと…!?",
            "なにこれ",
        ):
            with self.subTest(q=bad_q):
                self.assertTrue(mc._is_generic_dialogue_or_exclamation_query(bad_q))

    def test_allows_real_kanji_romaji_and_entity_queries(self):
        for good_q in (
            "氷渡さん",
            "氷渡 学園アイドルマスター",
            "星街すいせい",
            "すいせい ホロライブ",
            "Hoshimachi Suisei hololive",
            "blue hair cat ears yellow star brooch character",
            "ブルアカ",
        ):
            with self.subTest(q=good_q):
                self.assertFalse(mc._is_generic_dialogue_or_exclamation_query(good_q))


class CharacterIdEscalation(unittest.TestCase):
    def test_unconfirmed_detector(self):
        self.assertTrue(mc._needs_character_id_escalation("1. [Identification]\n- Unknown / Unconfirmed Series"))
        self.assertTrue(mc._needs_character_id_escalation("1. [Identification]\n- Unidentified character in sailor top"))
        self.assertFalse(
            mc._needs_character_id_escalation(
                "1. [Identification]\n- Character: Sample Heroine from Sample Series (canonical outfit)"
            )
        )

    def test_escalates_on_unconfirmed_manga_and_blocks_exclamation_search(self):
        calls = []
        searched_queries = []

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "manga_comic",
                "image_type_confidence": 0.85,
                "has_japanese_dialogue": True,
                "needs_source_lookup": True,
                "is_anime_screenshot": False,
                "anime_screenshot_prob": 0.05,
            }

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            calls.append((purpose, kwargs.get("preferred_models"), kwargs.get("thinking_level")))
            if "Escalation" in purpose:
                return (
                    "1. [Persistent Visual Anchors]: Light-blue side ponytail, star collar brooch.\n"
                    "2. [Character & Franchise Identification]: Confirmed Test Character (Test Franchise).\n"
                    "[WEB_VERIFY_QUERY: Confirmed Test Character Test Franchise]"
                )
            return (
                "1. [Identification & Visual Context]: Unknown / Unconfirmed Series.\n"
                "2. [Ordered Dialogue & Verbatim OCR Text]: なんじゃこりゃー!?!\n"
                "[WEB_VERIFY_QUERY: なんじゃこりゃー]"
            )

        async def _fake_search(q, max_results=3):
            searched_queries.append(q)
            return f"verified:{q}"

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "_is_google_ai_studio_congested", return_value=False),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
            patch.object(mc, "run_safe_web_search_async", side_effect=_fake_search),
        ):
            out = asyncio.run(
                mc.extract_image_via_transient_ocr(
                    b"fake-img",
                    "sample.jpg",
                    run_source_lookup=True,
                    preencoded_ocr=("AAAA", "image/jpeg", True, 1280, 90),
                )
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0], "Image OCR Strong-ID Escalation")
        self.assertEqual(calls[1][1], ["gemini-3-flash-preview"])
        self.assertIn("Strong Visual Character Identification", out)
        self.assertIn("Confirmed Test Character", out)
        self.assertIn("なんじゃこりゃー!?!", out)
        self.assertNotIn("なんじゃこりゃー", searched_queries)
        self.assertEqual(searched_queries, ["Confirmed Test Character Test Franchise"])

    def test_no_escalation_when_tier1_already_identified_character(self):
        calls = []

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "anime_fanart",
                "image_type_confidence": 0.90,
                "has_japanese_dialogue": False,
                "needs_source_lookup": True,
                "is_anime_screenshot": False,
                "anime_screenshot_prob": 0.05,
            }

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            calls.append(purpose)
            return "1. [Identification & Visual Context]: Confirmed Character from Confirmed Agency (cropped frame)."

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "SAUCENAO_API_KEY", ""),
            patch.object(mc, "_is_google_ai_studio_congested", return_value=False),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
        ):
            out = asyncio.run(
                mc.extract_image_via_transient_ocr(
                    b"fake-img",
                    "cropped.jpg",
                    run_source_lookup=False,
                    preencoded_ocr=("AAAA", "image/jpeg", True, 1280, 90),
                )
            )

        self.assertEqual(calls, ["Image OCR Tier 1 Gemini"])
        self.assertNotIn("Strong Visual Character Identification", out)

    def test_genuine_oc_stays_unconfirmed_without_fabricating_name(self):
        searched_queries = []

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "manga_comic",
                "image_type_confidence": 0.85,
                "has_japanese_dialogue": True,
                "needs_source_lookup": True,
                "is_anime_screenshot": False,
                "anime_screenshot_prob": 0.05,
            }

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            if "Escalation" in purpose:
                return "1. [Persistent Visual Anchors]: Brown hair.\n2. [Character & Franchise Identification]: Unknown / Unconfirmed Series."
            return "1. [Identification & Visual Context]: Unknown / Unconfirmed Series.\n2. [Ordered Dialogue]: なんじゃこりゃー\n[WEB_VERIFY_QUERY: なんじゃこりゃー]"

        async def _fake_search(q, max_results=3):
            searched_queries.append(q)
            return ""

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "_is_google_ai_studio_congested", return_value=False),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
            patch.object(mc, "run_safe_web_search_async", side_effect=_fake_search),
        ):
            out = asyncio.run(
                mc.extract_image_via_transient_ocr(
                    b"fake-img",
                    "oc.jpg",
                    run_source_lookup=True,
                    preencoded_ocr=("AAAA", "image/jpeg", True, 1280, 90),
                )
            )

        self.assertNotIn("Strong Visual Character Identification", out)
        self.assertEqual(searched_queries, [])


class EmbedWebVerifyAndComicGrounding(unittest.TestCase):
    def test_embed_web_verify_gate_blocks_redundant_costume_swap_noise(self):
        self.assertFalse(
            mc._should_run_embed_web_verify(
                "まな CharacterA CharacterB costume swap",
                run_source_lookup=False,
                triage_type="manga_comic",
                used_gemini_tier1=True,
                strong_id_raw="",
            )
        )
        # Concise Kanji surname verification on an embed IS still allowed
        self.assertTrue(
            mc._should_run_embed_web_verify(
                "氷渡さん",
                run_source_lookup=False,
                triage_type="manga_comic",
                used_gemini_tier1=True,
                strong_id_raw="",
            )
        )
        # Direct uploads, Strong-ID escalations, fallback vision, and real-world products remain enabled
        self.assertTrue(mc._should_run_embed_web_verify("Sample Char Series", True, "manga_comic", True, ""))
        self.assertTrue(mc._should_run_embed_web_verify("Sample Char Series", False, "manga_comic", True, "esc"))
        self.assertTrue(mc._should_run_embed_web_verify("Sample Char Series", False, "anime_fanart", False, ""))
        self.assertTrue(mc._should_run_embed_web_verify("Scale Kit 1/1000", False, "real_world_product", True, ""))

    def test_comic_ocr_prompt_enforces_panel_count_and_outfit_swap_binding(self):
        prompt = mc._build_tailored_single_image_ocr_prompt("", "manga_comic")
        self.assertIn("Total Panels:", prompt)
        self.assertIn("OUTFIT-SWAP", prompt)
        self.assertIn("OMIT this tag completely", prompt)

    def test_already_identified_social_embed_skips_redundant_costume_swap_search(self):
        searched_queries = []

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "manga_comic",
                "image_type_confidence": 0.91,
                "has_japanese_dialogue": True,
                "needs_source_lookup": True,
                "is_anime_screenshot": False,
                "anime_screenshot_prob": 0.08,
            }

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            return (
                "1. [Identification & Visual Context]: Total Panels: 3. CharacterA and CharacterB swap outfits.\n"
                "[WEB_VERIFY_QUERY: まな CharacterA CharacterB costume swap]"
            )

        async def _fake_search(q, max_results=3):
            searched_queries.append(q)
            return f"verified:{q}"

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "_is_google_ai_studio_congested", return_value=False),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
            patch.object(mc, "run_safe_web_search_async", side_effect=_fake_search),
        ):
            asyncio.run(
                mc.extract_image_via_transient_ocr(
                    b"fake-img",
                    "swap.jpg",
                    run_source_lookup=False,
                    preencoded_ocr=("AAAA", "image/jpeg", True, 1280, 90),
                )
            )
        self.assertEqual(searched_queries, [])


class MultiImageWebVerifyAndHydrogenGateTests(unittest.TestCase):
    def test_multi_image_confirmed_social_embed_skips_redundant_web_verify(self):
        searched = []

        async def _fake_triage(*args, **kwargs):
            return {"image_type": "manga_comic", "image_type_confidence": 0.95, "has_japanese_dialogue": True, "needs_source_lookup": True}

        async def _fake_gemini_batch(encoded_images, batch_prompt, **kwargs):
            self.assertIn("OMIT this tag completely", batch_prompt)
            return (
                "=== Unified Multi-Image Visual & OCR Analysis (2 Images) ===\n"
                "[ImageTriage: type=manga_comic | conf=0.95 | has_japanese_dialogue=True]\n"
                "1. [Series / Franchise & Character Identification]: Confirmed Character A & B\n"
                "[WEB_VERIFY_QUERY: テストキャラ]"
            )

        async def _fake_search(q, max_results=3):
            searched.append(q)
            return "web-hit"

        imgs = [(b"a", "p1.jpg", "https://x.com/1"), (b"b", "p2.jpg", "https://x.com/2")]
        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "CF_ACCOUNT_ID", ""),
            patch.object(mc, "CF_API_TOKEN", ""),
            patch.object(mc, "_compress_image_for_vision_ocr_sync", return_value=("AAA", "image/jpeg", True)),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_multi_image_batch", side_effect=_fake_gemini_batch),
            patch.object(mc, "run_safe_web_search_async", side_effect=_fake_search),
        ):
            out = asyncio.run(
                mc.extract_multi_images_batch_ocr(
                    imgs, post_meta_hint="=== Embedded X (Twitter) Post Metadata & Caption ===\nPlatform: X (Twitter)"
                )
            )
        self.assertEqual(searched, [])
        self.assertNotIn("WEB_VERIFY_QUERY", out)

    def test_chat_pipeline_social_embed_exempt_from_length_only_heavy_doc_hydrogen(self):
        from pathlib import Path
        cp_src = (Path(__file__).resolve().parent.parent / "chat_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("is_heavy_doc_len =", cp_src)
        self.assertIn("and not is_fresh_social_embed", cp_src)
        self.assertIn("and not is_japanese_or_social_media", cp_src)


if __name__ == "__main__":
    unittest.main()
