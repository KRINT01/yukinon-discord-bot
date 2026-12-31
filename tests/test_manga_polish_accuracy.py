import asyncio
import json
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import manga_translator as mt


class MangaPolishAccuracyAndFallbackTests(unittest.TestCase):
    def test_version_at_least_v17_24(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 24))

    def test_stage1_thai_prompt_bans_japanese_romaji_and_requests_pose_cues(self):
        rule_th = mt._build_english_preservation_prompt_rule("Thai")
        self.assertIn("Romaji", rule_th)
        self.assertIn("physical pose/action", rule_th)

        rule_en = mt._build_english_preservation_prompt_rule("English")
        self.assertIn("physical pose/action", rule_en)

    def test_stage2_prefers_flash_lite_over_cloudflare_when_ai_studio_gemma_503s(self):
        call_order = []
        captured_payloads = []

        async def _fake_ai_gemma(model_id, prompt_text, req_id, timeout_sec=22.0):
            call_order.append(f"ai:{model_id}")
            return "", 0.18

        async def _fake_gemini(payload, **kwargs):
            call_order.append("gemini:flash-lite")
            captured_payloads.append(payload)
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "s": {"1": "สรุปฉากสะอาด"},
                                            "b": {"0": "โอ๊ะ ก้มแล้ว ก้มแล้ว", "1": "เห็นหน่อย เห็นหน่อย!!"},
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

        async def _fake_cf(*args, **kwargs):
            call_order.append("cf:gemma-4-26b")
            return '{"s":{"1":"cf"},"b":{"0":"cf0","1":"cf1"}}'

        chunk_pages = [
            {
                "p": 1,
                "sum": "สรุปฉาก",
                "b": [
                    {"i": 0, "spk": "Friend (male)", "src": "おっ 屈むぞ屈むぞ", "draft": "โอ๊ะ ก้มแล้ว ก้มแล้ว"},
                    {"i": 1, "spk": "Friend (male)", "src": "見えろ 見えろ!!", "draft": "เห็นหน่อย เห็นหน่อย!!"},
                ],
            }
        ]
        ai_sem = asyncio.Semaphore(2)
        cf_sem = asyncio.Semaphore(4)

        with (
            patch.object(mt, "GEMINI_API_KEY", "test-key"),
            patch.object(mt, "_call_gemma_ai_studio_polish_json", side_effect=_fake_ai_gemma),
            patch.object(mt, "call_gemini_generate_content_self_healing", side_effect=_fake_gemini),
            patch.object(mt, "call_cloudflare_gemma_chat", side_effect=_fake_cf),
        ):
            s_m, b_m, model_used, _ = asyncio.run(
                mt._polish_single_chunk_gemma_async(
                    1, 1, chunk_pages, "", "Thai", "", "req-1", ai_sem, cf_sem
                )
            )

        # Tier 1 AI Studio Gemma 26B -> Tier 2 Gemini Flash-Lite (Cloudflare NOT called!)
        self.assertEqual(call_order, ["gemini:flash-lite"])
        self.assertEqual(model_used, "gemini-flash-lite-polish")
        self.assertEqual(b_m[0], "โอ๊ะ ก้มแล้ว ก้มแล้ว")
        self.assertEqual(b_m[1], "เห็นหน่อย เห็นหน่อย!!")
        self.assertEqual(s_m[1], "สรุปฉากสะอาด")

        # Verify LOW thinkingLevel + 8192 maxOutputTokens + visual-action & no-Romaji rules in prompt
        self.assertEqual(captured_payloads[0]["generationConfig"]["thinkingConfig"]["thinkingLevel"], "LOW")
        self.assertGreaterEqual(captured_payloads[0]["generationConfig"]["maxOutputTokens"], 8192)
        sys_sent = captured_payloads[0]["systemInstruction"]["parts"][0]["text"]
        user_sent = captured_payloads[0]["contents"][0]["parts"][0]["text"]
        self.assertIn("การกระทำทางกายภาพ", sys_sent)
        self.assertIn("มาลาของกริยา", sys_sent)
        self.assertIn("Romaji", sys_sent)
        self.assertNotIn("มาลาของกริยา", user_sent)
        self.assertIn("INPUT:", user_sent)

    def test_stage2_falls_back_to_cloudflare_when_google_ai_studio_is_down(self):
        call_order = []

        async def _fake_ai_gemma(model_id, prompt_text, req_id, timeout_sec=22.0):
            call_order.append(f"ai:{model_id}")
            return "", 0.2

        async def _fake_gemini(payload, **kwargs):
            call_order.append("gemini:flash-lite")
            return None

        async def _fake_cf(*args, **kwargs):
            call_order.append("cf:gemma-4-26b")
            return '{"s":{"1":"สรุปฉาก"},"b":{"0":"แปลแล้ว"}}'

        chunk_pages = [
            {
                "p": 1,
                "sum": "สรุปฉาก",
                "b": [{"i": 0, "spk": "Girl (female)", "src": "テスト", "draft": "ทดสอบ"}],
            }
        ]
        ai_sem = asyncio.Semaphore(2)
        cf_sem = asyncio.Semaphore(4)

        with (
            patch.object(mt, "GEMINI_API_KEY", "test-key"),
            patch.object(mt, "_call_gemma_ai_studio_polish_json", side_effect=_fake_ai_gemma),
            patch.object(mt, "call_gemini_generate_content_self_healing", side_effect=_fake_gemini),
            patch.object(mt, "call_cloudflare_gemma_chat", side_effect=_fake_cf),
        ):
            _, b_m, model_used, _ = asyncio.run(
                mt._polish_single_chunk_gemma_async(
                    1, 1, chunk_pages, "", "Thai", "", "req-2", ai_sem, cf_sem
                )
            )

        self.assertEqual(call_order, ["gemini:flash-lite", "ai:gemma-4-26b-a4b-it", "cf:gemma-4-26b"])
        self.assertEqual(model_used, "cf-gemma-4-26b")
        self.assertEqual(b_m[0], "แปลแล้ว")


    def test_furigana_rule_badge_number_echo_guard_and_sequential_shift_detector(self):
        rule_th = mt._build_english_preservation_prompt_rule("Thai")
        rule_en = mt._build_english_preservation_prompt_rule("English")
        self.assertIn("FURIGANA", rule_th)
        self.assertIn("ฟูริคานะ", rule_th)
        self.assertIn("FURIGANA", rule_en)
        self.assertNotIn("โคโคโระ", rule_th)
        self.assertNotIn("Soul", rule_en)

        # Bare badge-number echoes (e.g. OpenRouter Nemotron reading badge '3', '6', '10') are rejected!
        raw_bubs = [
            {"id": 1, "bubble_id": 1, "should_translate": True, "speaker_or_note": "Girl", "source_text": "魔力が落ちて", "translated_text": "พลังเวทลดลง"},
            {"id": 3, "bubble_id": 3, "should_translate": True, "speaker_or_note": "Girl", "source_text": "3", "translated_text": "3"},
            {"id": 6, "bubble_id": 6, "should_translate": True, "speaker_or_note": "Girl", "source_text": "6", "translated_text": "6"},
        ]
        cleaned = mt._normalize_and_validate_bubbles(raw_bubs, target_lang_name="Thai")
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["bubble_id"], 1)

        # Sequential shift detector catches 1..6 returned out of 12 CV bubbles when trailing badges have >=6 glyphs
        page_cv = [{"bubble_id": i, "glyph_count": 12} for i in range(1, 13)]
        shifted_bubs = [{"bubble_id": i, "translated_text": f"line {i}"} for i in range(1, 7)]
        is_sh, missing = mt._detect_sequential_badge_shift(shifted_bubs, page_cv)
        self.assertTrue(is_sh)
        self.assertEqual(missing, [7, 8, 9, 10, 11, 12])

        # Properly accounted false positives (via `should_translate: false`) do NOT trigger false shift
        is_sh2, _ = mt._detect_sequential_badge_shift(shifted_bubs, page_cv, accounted_bids=set(range(1, 13)))
        self.assertFalse(is_sh2)

        import manga_cv_detect as mcd
        self.assertGreaterEqual(int(mcd.MANGA_CV_RENDER_VERSION.lstrip("v")), 34)


    def test_v17_27_batch_model_chain_uncapped_zero_recovery_and_degraded_glossary_filter(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 27))

        # 1) `_discover_manga_batch_models` includes healthy Flash preview/code models & puts 26B before 31B
        with (
            patch.object(mt, "GEMINI_API_KEY", "test-key"),
            patch.object(mt, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mt, "GEMINI_CODE_FLASH_MODEL", "gemini-3.6-flash"),
            patch.object(mt, "_fetch_google_ai_studio_model_names", return_value=[]),
        ):
            chain = asyncio.run(mt._discover_manga_batch_models())
        names = [m[0] for m in chain]
        self.assertIn("gemini-3-flash-preview", names)
        self.assertIn("gemini-3.6-flash", names)
        self.assertLess(names.index("gemini-3-flash-preview"), names.index("gemma-4-26b-a4b-it"))
        self.assertLess(names.index("gemma-4-26b-a4b-it"), names.index("gemma-4-31b-it"))

        # 2) Uncapped zero-bubble recovery rescues ALL 5/5 pages (including 1-bubble pages!)
        recovered_calls = []

        async def _fake_single_page(src, fn, lang, series_context_hint="", req_id=""):
            recovered_calls.append(fn)
            return [{"bubble_id": 1, "translated_text": f"ok-{fn}"}], f"sum-{fn}", [{"bubble_id": 1}]

        pages_5 = [(f"/tmp/p{i}.bin", f"p{i}.jpg") for i in range(1, 6)]
        empty_res = [([], "") for _ in range(5)]
        cv_5 = [[{"bubble_id": 1, "glyph_count": 8}] for _ in range(5)]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_single_page):
            new_res, _ = asyncio.run(
                mt._recover_omitted_pages_async(pages_5, empty_res, cv_5, "Thai", req_id="req-z5", max_pages_to_recover=4)
            )
        self.assertEqual(len(recovered_calls), 5)
        self.assertTrue(all(len(b) == 1 for b, _ in new_res))

        # 3) Degraded Nemotron fallback pages do NOT poison the cross-chapter carryover glossary
        good_page = ([{"speaker_or_note": "Girl", "source_text": "明乃ちゃん", "translated_text": "อาเกโนะจัง"}], "ฉากดี")
        bad_page = ([{"speaker_or_note": "Boy", "source_text": "魂ちゃん", "translated_text": "วิญญาณจัง"}], "ฉากเพี้ยน")
        hint = mt._build_cross_batch_manga_carryover_hint(
            [good_page, bad_page], "Thai", degraded_flags=[False, True]
        )
        self.assertIn("อาเกโนะ", hint)
        self.assertNotIn("วิญญาณ", hint)

        # 4) Generic shortened-nickname rule present in prompt without hardcoded manga names
        rule_th = mt._build_english_preservation_prompt_rule("Thai")
        self.assertIn("NICKNAME", rule_th)
        self.assertNotIn("โคโคโระ", rule_th)


    def test_v17_28_stage2_english_flip_guard_and_zero_bubble_splash_fast_exit(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 28))

        # 1) Blocks Stage 2 from flipping native Japanese Kanji/Hiragana names or Kanji nouns into Romaji/English,
        #    while PERMITTING Stage 2 to fix >=4-char English-origin Katakana codenames into clean English!
        self.assertTrue(
            mt._stage2_introduced_unexpected_latin(
                "明乃ちゃん！",
                "อาเกโนะจัง!",
                "Akeno-chan!",
                "Thai",
            )
        )
        self.assertTrue(
            mt._stage2_introduced_unexpected_latin(
                "悪魔具憑依",
                "สิงสถิตอาวุธปีศาจ",
                "Possession อาวุธปีศาจ",
                "Thai",
            )
        )
        self.assertFalse(
            mt._stage2_introduced_unexpected_latin(
                "ピュアシルバーになんつぅ～…",
                "ทำอะไรกับปิวะชิลเบอร์น่ะ...",
                "ทำอะไรกับ Pure Silver น่ะ...",
                "Thai",
            )
        )
        # Preserves legitimate English terms when Stage 1 draft OR source_text already had English
        self.assertFalse(
            mt._stage2_introduced_unexpected_latin(
                "ブースト発動",
                "เปิดใช้งาน Boost",
                "เปิดใช้งาน Boost!",
                "Thai",
            )
        )
        self.assertFalse(
            mt._stage2_introduced_unexpected_latin(
                "HP 100 回復",
                "ฟื้นฟู HP 100",
                "ฟื้นฟู HP 100 หน่วย",
                "Thai",
            )
        )

        # 2) MangaSingle fast-exits cleanly on Tier 1 Gemini HTTP 200 OK with explicit 0-dialogue splash page
        #    (NEVER cascades through 5 fallback tiers for 69 seconds!)
        fallback_called = []

        async def _fake_gemini_zero(payload, **kwargs):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "ฉากเปิดตัวแบบไม่มีบทพูด",
                                            "bubbles": [
                                                {"id": 1, "bubble_id": 1, "should_translate": False, "speaker_or_note": "Background", "source_text": "", "translated_text": ""},
                                                {"id": 2, "bubble_id": 2, "should_translate": False, "speaker_or_note": "Artwork", "source_text": "", "translated_text": ""},
                                            ],
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

        async def _unexpected_fb(*args, **kwargs):
            fallback_called.append("called")
            return ""

        with (
            patch.object(mt, "GEMINI_API_KEY", "test-key"),
            patch.object(mt, "_detect_page_bubbles_from_source_sync", return_value=("BASE64IMG", [{"bubble_id": 1}, {"bubble_id": 2}])),
            patch.object(mt, "call_gemini_generate_content_self_healing", side_effect=_fake_gemini_zero),
            patch.object(mt, "call_gemma_ai_studio_vision", side_effect=_unexpected_fb),
            patch.object(mt, "call_cloudflare_vision_chat", side_effect=_unexpected_fb),
        ):
            bubs, summ, _ = asyncio.run(mt.extract_and_translate_manga_bubbles(b"IMG", "p29.jpg", "Thai", req_id="req-splash"))
        self.assertEqual(bubs, [])
        self.assertIn("ไม่มีบทพูด", summ)
        self.assertEqual(fallback_called, [])


    def test_v17_29_katakana_glossary_unification_and_outlined_substring_dedupe(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 29))

        # 1) Katakana proper-noun glossary learns canonical spelling from Chapter 1 & unifies
        #    transliteration drift in Chapter 2/3 bubbles + summaries without boundary slippage!
        ch1 = [
            ([{"speaker_or_note": "Narration", "source_text": "『ピュアシルバー』", "translated_text": '"เพียวซิลเวอร์"'}], "เปิดตัวเพียวซิลเวอร์"),
        ]
        prior_gloss = mt._build_combined_thai_glossary(ch1)
        self.assertEqual(prior_gloss.get("ピュアシルバー"), "เพียวซิลเวอร์")

        ch3_in = [
            (
                [
                    {"speaker_or_note": "Villain", "source_text": "ピュアシルバーとその小娘の言う通りよ！", "translated_text": "ก็จริงอย่างที่พิตต์ซิลเวอร์กับยัยหนูนั่นพูดนั่นแหละ!"},
                    {"speaker_or_note": "Girl", "source_text": "ピュアシルバー推参！", "translated_text": "ปิวาสิลเวอร์ มาปรากฏตัวแล้ว!"},
                ],
                "พิตต์ซิลเวอร์เข้าต่อสู้",
            )
        ]
        unified = mt._unify_thai_character_names_across_batch(
            ch3_in, "Thai", req_id="req-u", external_glossary=prior_gloss
        )
        bubs_u, sum_u = unified[0]
        self.assertEqual(bubs_u[0]["translated_text"], "ก็จริงอย่างที่เพียวซิลเวอร์กับยัยหนูนั่นพูดนั่นแหละ!")
        self.assertEqual(bubs_u[1]["translated_text"], "เพียวซิลเวอร์ มาปรากฏตัวแล้ว!")
        self.assertEqual(sum_u, "เพียวซิลเวอร์เข้าต่อสู้")

        # 2) Substring + 3-char CJK dedupe drops false halo/outlined badge duplicating enclosed bubble
        cv_page = [
            {"bubble_id": 1, "bbox_norm": [167, 423, 267, 561], "glyph_count": 13, "rect_fill": 0.92, "solidity": 0.96, "is_outlined_text": True, "is_halo_whisper": True},
            {"bubble_id": 2, "bbox_norm": [310, 55, 480, 175], "glyph_count": 11, "rect_fill": 0.88, "solidity": 0.95, "is_outlined_text": False, "is_halo_whisper": False},
        ]
        dup_batch = [
            (
                [
                    {"bubble_id": 1, "source_text": "課長の『五十嵐』だ", "translated_text": 'ผมคือหัวหน้าแผนก "อิงาราชิ"'},
                    {"bubble_id": 2, "source_text": "…課長の『五十嵐』だ", "translated_text": 'ผมคือหัวหน้าแผนก "อิงาราชิ"'},
                ],
                "ฉาก",
            )
        ]
        deduped = mt._dedupe_hallucinated_page_bubbles(dup_batch, [cv_page], req_id="req-d")
        self.assertEqual([b["bubble_id"] for b in deduped[0][0]], [2])


    def test_v17_30_furigana_overrides_single_kanji_guess_and_stage2_truncation_guard(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 30))

        # 1) Un-furigana'd single-Kanji guess (`魂` -> `ทะมะชี`) is NOT hard-locked across chapters,
        #    while multi-Kanji honorific names (`明乃ちゃん`) & furigana-confirmed (`魂（こころ）ちゃん`) ARE,
        #    and ordinary furigana'd vocabulary (`魔物（まもの）に襲われた`) is NEVER added as a character name!
        ch1 = [
            (
                [
                    {"speaker_or_note": "Boy (male)", "source_text": "魂ちゃん", "translated_text": "ทะมะชีจัง"},
                    {"speaker_or_note": "Girl (female)", "source_text": "明乃ちゃん", "translated_text": "อาเกโนะจัง"},
                    {"speaker_or_note": "Narration", "source_text": "魔物（まもの）に襲われた", "translated_text": "ถูกปีศาจโจมตี"},
                ],
                "ฉาก 1",
            )
        ]
        g1 = mt._build_combined_thai_glossary(ch1)
        self.assertNotIn("魂", g1)
        self.assertNotIn("魔物", g1)
        self.assertEqual(g1.get("明乃"), "อาเกโนะ")

        ch2 = [
            ([{"speaker_or_note": "Girl (female)", "source_text": "魂（こころ）ちゃん！", "translated_text": "โคโคโระจัง!"}], "ฉาก 2"),
        ]
        g2 = mt._build_combined_thai_glossary(ch1 + ch2)
        self.assertEqual(g2.get("魂"), "โคโคโระ")

        # 2) Stage 2 length-collapse & dangling-consonant truncation guard
        self.assertTrue(
            mt._stage2_corrupted_or_truncated_draft(
                "บังอาจทำกับเพียวซิลเวอร์แบบนี้...",
                "กล้าดียังไงถึง...",
                "Thai",
            )
        )
        self.assertTrue(
            mt._stage2_corrupted_or_truncated_draft(
                'แต่กลับกลายเป็น "สาวน้อยเวทมนตร์" ไป',
                'แต่กลับกลายเป็น "สาวน้อยเวทมนตร์ " ท',
                "Thai",
            )
        )
        self.assertFalse(
            mt._stage2_corrupted_or_truncated_draft(
                "เมื่อวานมัวแต่อ่านหนังสือสอบเลยนอนดึกไปหน่อย...",
                "เมื่อวานมัวแต่อ่านหนังสือสอบก็เลยนอนดึกไปหน่อย...",
                "Thai",
            )
        )

        # 3) Pure-kana decorative animal/detail SFX is dropped while spoken dialogue stays
        sfx_bubs = [
            {"id": 1, "bubble_id": 1, "should_translate": True, "speaker_or_note": "SFX / Bird", "source_text": "チュン…", "translated_text": "จิ๊บ..."},
            {"id": 2, "bubble_id": 2, "should_translate": True, "speaker_or_note": "Detail: tentacles", "source_text": "ビクッ♡", "translated_text": "สะดุ้ง"},
            {"id": 3, "bubble_id": 3, "should_translate": True, "speaker_or_note": "Girl (female)", "source_text": "まずっ", "translated_text": "แย่แล้ว"},
        ]
        norm_b = mt._normalize_and_validate_bubbles(sfx_bubs, target_lang_name="Thai")
        self.assertEqual([b["bubble_id"] for b in norm_b], [3])


    def test_v17_31_recovery_schema_order_katakana_english_furigana_and_detail_guard(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 31))

        # 1) `source_text` precedes `speaker_or_note` in both SoM schemas (eliminates premature speaker bias)
        b_order = mt.MANGA_BATCH_SOM_SCHEMA["properties"]["pages"]["items"]["properties"]["bubbles"]["items"]["propertyOrdering"]
        s_order = mt.MANGA_SINGLE_SOM_SCHEMA["properties"]["bubbles"]["items"]["propertyOrdering"]
        self.assertLess(b_order.index("source_text"), b_order.index("speaker_or_note"))
        self.assertLess(s_order.index("source_text"), s_order.index("speaker_or_note"))

        # 2) Katakana glossary prefers clean English codenames over garbled Thai, AND `_unify_thai_character_names_across_batch`
        #    NEVER doubles multi-word English speaker names (e.g. `Pure Silver` -> `Pure Pure Silver Pure Silver`)!
        pages_k = [
            ([{"speaker_or_note": "Pure Silver (female)", "source_text": "『ピュアシルバー』", "translated_text": '"ปิวะชิลเบอร์"'}], "s1"),
            ([{"speaker_or_note": "Pure Silver (female)", "source_text": "ピュアシルバー", "translated_text": "Pure Silver"}], "s2"),
        ]
        gk = mt._build_combined_thai_glossary(pages_k)
        self.assertEqual(gk.get("ピュアシルバー"), "Pure Silver")
        unif_en = mt._unify_thai_character_names_across_batch(
            [([{"speaker_or_note": "Pure Silver (female)", "source_text": "ピュアシルバー推参！", "translated_text": "Pure Silver มาปรากฏตัวแล้ว!"}], "s")],
            "Thai",
            req_id="req-en-nodup",
            external_glossary=gk,
        )
        self.assertEqual(unif_en[0][0][0]["translated_text"], "Pure Silver มาปรากฏตัวแล้ว!")

        # 3) Furigana extractor handles parenthesized, space-after, space-before, and 2-word bracketed full names,
        #    and `_JP_HONORIFIC_NAME_RE` matches inline `<Kanji>(<furigana>)ちゃん` seamlessly!
        f_bubs = [
            {"source_text": "魂 こころ ちゃ…ん…", "translated_text": "โคโคโระ...จัง..."},
            {"source_text": "せい 静くん おはよ～っ", "translated_text": "เซย์คุง อรุณสวัสดิ์~"},
            {"source_text": "『赤井魂（あかいこころ）』と断定", "translated_text": 'ระบุตัวตนคือ "อาไค โคโคโระ"'},
            {"source_text": "魔物（まもの）に襲われた", "translated_text": "ถูกปีศาจโจมตี"},
        ]
        f_map = mt._extract_furigana_confirmed_names_for_thai(f_bubs)
        self.assertEqual(f_map.get("魂"), "โคโคโระ")
        self.assertEqual(f_map.get("静"), "เซย์")
        self.assertEqual(f_map.get("赤井魂"), "อาไค โคโคโระ")
        self.assertNotIn("魔物", f_map)
        self.assertEqual(mt._JP_HONORIFIC_NAME_RE.findall("明乃(あけの)ちゃん！"), [("明乃", "ちゃん")])

        # 4) Detail: bust close-up (`デカい`) is preserved while pure-Katakana twitch (`ビクッ♡`) & SFX (`チュン…`) drop
        det_bubs = [
            {"id": 1, "bubble_id": 1, "should_translate": True, "speaker_or_note": "Detail: chest/bust close-up", "source_text": "デカい", "translated_text": "หน้าอกใหญ่"},
            {"id": 2, "bubble_id": 2, "should_translate": True, "speaker_or_note": "Detail: tentacles", "source_text": "ビクッ♡", "translated_text": "สะดุ้ง"},
            {"id": 3, "bubble_id": 3, "should_translate": True, "speaker_or_note": "SFX / Bird", "source_text": "チュン…", "translated_text": "จิ๊บ..."},
        ]
        cleaned = mt._normalize_and_validate_bubbles(det_bubs, target_lang_name="Thai")
        self.assertEqual([b["bubble_id"] for b in cleaned], [1])


    def test_v17_32_no_english_codename_to_monster_corruption_and_inline_furigana_confirmation(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 32))

        # 1) `_unify_thai_character_names_across_batch` NEVER maps `Pure` or `Silver` to `สัตว์ประหลาด`!
        ch3_bubs = [
            (
                [
                    {"speaker_or_note": "Narration", "source_text": "ピュアシルバー、魔物と接敵っ!!!", "translated_text": "Pure Silver ปะทะกับสัตว์ประหลาดแล้ว!"},
                    {"speaker_or_note": "Operator (male)", "source_text": "頼んだぞピュアシルバー", "translated_text": "ฝากด้วยนะ Pure Silver"},
                    {"speaker_or_note": "Pure Silver (female)", "source_text": "しまっ", "translated_text": "แย่แล้ว"},
                    {"speaker_or_note": "Boy (male)", "source_text": "俺は純姉の…ピュアシルバーみたいな！", "translated_text": "ฉันอยากจะเหมือนกับพี่จุน... Pure Silver ยังไงล่ะ!"},
                ],
                "Pure Silver เผชิญหน้ากับสัตว์ประหลาด",
            )
        ]
        synced = mt._unify_thai_character_names_across_batch(
            ch3_bubs, "Thai", req_id="req-v32-clean", external_glossary={"ピュアシルバー": "Pure Silver", "純": "จุน"}
        )
        for b in synced[0][0]:
            self.assertNotIn("สัตว์ประหลาด สัตว์ประหลาด", b["translated_text"])
        self.assertEqual(synced[0][0][1]["translated_text"], "ฝากด้วยนะ Pure Silver")

        # 2) Inline non-honorific furigana confirms real character names & surnames while rejecting
        #    vocabulary/okurigana false positives (`魔物`, `少(すこ)し`, `出来(でき)なくって`, `何(なん)たって`)!
        inline_bubs = [
            {"speaker_or_note": "Sei (male)", "source_text": "魂(こころ)が魔物(まもの)に襲(おそ)われた", "translated_text": "ครั้งนั้นคือตอนที่โคโคโระถูกสัตว์ประหลาดโจมตี"},
            {"speaker_or_note": "Kokoro (male)", "source_text": "なななっナニを言ってんだ静(せい)!!!", "translated_text": "พูดเรื่องอะไรของนายน่ะเซย์!!!"},
            {"speaker_or_note": "Kokoro (male)", "source_text": "ピュアシルバーに少(すこ)し似(に)てるな", "translated_text": "รู้สึกว่าคล้ายๆ กับ Pure Silver นิดหน่อย"},
            {"speaker_or_note": "Kokoro (male)", "source_text": "震(ふる)えることしか出来(でき)なくって…", "translated_text": "ฉันทำได้แค่ยืนตัวสั่น..."},
            {"speaker_or_note": "Bully (male)", "source_text": "なんだよ ちび赤井(あかい)！", "translated_text": "อะไรของแกวะไอ้เตี้ยอาคาอิ!"},
        ]
        f_map, k_map = mt._extract_furigana_confirmed_names_for_thai(inline_bubs, return_kana_readings=True)
        self.assertEqual(f_map.get("魂"), "โคโคโระ")
        self.assertEqual(k_map.get("魂"), "こころ")
        self.assertEqual(f_map.get("静"), "เซย์")
        self.assertEqual(f_map.get("赤井"), "อาคาอิ")
        self.assertEqual(k_map.get("赤井"), "あかい")
        for non_name in ("魔物", "少", "出来"):
            self.assertNotIn(non_name, f_map)

        # 3) Carryover hint includes `魂(こころ)=โคโคโระ` so `ここ…` on Page 41 connects to `โคโคโระ`
        hint = mt._build_cross_batch_manga_carryover_hint([(inline_bubs, "ฉาก")], "Thai")
        self.assertIn("魂(こころ)=โคโคโระ", hint)
        self.assertIn("赤井(あかい)=อาคาอิ", hint)


    def test_v17_32_1_generic_stammer_prompts_and_shared_thai_text_utils(self):
        import thai_text_utils as ttu

        # 1) Zero concrete manga stammer examples in permanent Stage 1 / Stage 2 / carryover prompts
        rule_th = mt._build_english_preservation_prompt_rule("Thai")
        for forbidden_ex in ("ここ…", "โคโค...", "ぴ…", "เพี...", "ที่นี่"):
            self.assertNotIn(forbidden_ex, rule_th)

        hint = mt._build_cross_batch_manga_carryover_hint(
            [([{"speaker_or_note": "Girl (female)", "source_text": "明乃ちゃん", "translated_text": "อาเกโนะจัง"}], "ฉาก")],
            "Thai",
        )
        self.assertNotIn("ここ…", hint)
        self.assertNotIn("ぴ…", hint)

        # 2) Shared `thai_text_utils` Balanced DP wraps `เขาเสียชีวิตแล้ว` cleanly (NEVER `เสียชี / วิต`)
        #    BOTH when `pythainlp` is present AND when mocked unavailable (syllable fallback)!
        import manga_cv_render as mcr
        with patch.object(mcr, "_measure_text_width", side_effect=lambda d, t, f: len(t) * 10):
            wrapped_auto = mcr._wrap_text_to_pixel_width(None, "เขาเสียชีวิตแล้ว", None, 60, allow_midword_split=False)
            self.assertEqual(wrapped_auto, ["เขา", "เสีย", "ชีวิต", "แล้ว"])
            with patch.object(ttu, "_get_word_tokenize", return_value=None):
                wrapped_fb = mcr._wrap_text_to_pixel_width(None, "เขาเสียชีวิตแล้ว", None, 60, allow_midword_split=False)
                self.assertEqual(wrapped_fb, ["เขา", "เสีย", "ชีวิต", "แล้ว"])

        # 3) Shared `split_thai_text_for_chunks` splits cleanly under max_chars
        long_th = "เขาเสียชีวิตแล้ว " * 10
        chunks = ttu.split_thai_text_for_chunks(long_th, max_chars=40, fallback_fn=mcr._tokenize_thai_syllables)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 40 for c in chunks))


    def test_v17_33_furigana_contradiction_override_adjacent_suffix_dedupe_and_furi_unify(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 33))

        # 1) Adjacent suffix-overlap trimmer strips duplicated neighbor text & sets `_suffix_trimmed=True`
        p31_in = [
            (
                [
                    {"id": 3, "bubble_id": 3, "source_text": "シルバーは？魔力源消失したまま", "translated_text": "แล้วซิลเวอร์ล่ะ? แหล่งพลังเวทยังคงหายไปอยู่"},
                    {"id": 4, "bubble_id": 4, "source_text": "魔力源消失したまま", "translated_text": "แหล่งพลังเวทยังคงหายไปอยู่"},
                ],
                "s",
            )
        ]
        cv_p31 = [
            [
                {"bubble_id": 3, "bbox_norm": [360, 460, 490, 560], "glyph_count": 8, "rect_fill": 0.8, "solidity": 0.92},
                {"bubble_id": 4, "bbox_norm": [380, 360, 495, 470], "glyph_count": 10, "rect_fill": 0.82, "solidity": 0.92},
            ]
        ]
        deduped = mt._dedupe_hallucinated_page_bubbles(p31_in, cv_p31, req_id="req-v33-sfx")
        self.assertEqual(deduped[0][0][0]["source_text"], "シルバーは？")
        self.assertEqual(deduped[0][0][0]["translated_text"], "แล้วซิลเวอร์ล่ะ?")
        self.assertTrue(deduped[0][0][0].get("_suffix_trimmed"))
        self.assertEqual(deduped[0][0][1]["source_text"], "魔力源消失したまま")

        # 2) Furigana-contradiction detector catches `静(せい)` contradicting earlier un-furigana'd guess `ชิซุกะ`!
        ch1_bubs = [
            {"speaker_or_note": "Friend (female)", "source_text": "静くんもう来てるわよ", "translated_text": "ชิซุกะคุงมาถึงแล้วนะ"},
            {"speaker_or_note": "Kokoro (male)", "source_text": "ナニを言ってんだ静(せい)!!!", "translated_text": "พูดอะไรของนายเนี่ย ชิซุกะ!!!"},
            {"speaker_or_note": "Friend (female)", "source_text": "魂(こころ)が襲われた", "translated_text": "โคโคโระถูกโจมตี"},
        ]
        pol_gloss = {"静": "ชิซุกะ", "魂": "โคโคโระ"}
        overrides = mt._detect_furigana_contradictions_for_thai(ch1_bubs, pol_gloss)
        self.assertEqual(overrides, [("静", "せい", "ชิซุกะ")])
        self.assertNotIn("静", pol_gloss)
        self.assertEqual(pol_gloss.get("魂"), "โคโคโระ")

        # 3) Once furigana confirms `静(せい)=เซย์`, `_unify_thai_character_names_across_batch` fixes
        #    any remaining `ชิซุกะคุง` -> `เซย์คุง` even with 0 shared Thai characters!
        unify_in = [
            (
                [
                    {"speaker_or_note": "Friend (female)", "source_text": "静くんもう来てるわよ", "translated_text": "ชิซุกะคุงมาถึงแล้วนะ"},
                    {"speaker_or_note": "Sei (male)", "source_text": "静(せい)くんおはよう", "translated_text": "เซย์คุง อรุณสวัสดิ์"},
                ],
                "s",
            )
        ]
        synced = mt._unify_thai_character_names_across_batch(unify_in, "Thai", req_id="req-v33-furi")
        self.assertEqual(synced[0][0][0]["translated_text"], "เซย์คุงมาถึงแล้วนะ")


    def test_v17_34_kinship_normalizer_extended_overlap_trimmer_and_katakana_codename_unlock(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 34))

        # 1) Universal kinship normalizer strips duplicated `พี่...เน่` / `พี่...นี่` and fixes vowel drift,
        #    while preserving real character names that legitimately end in `นี่`/`เน่`!
        self.assertEqual(mt._normalize_thai_kinship_phrase("ทะ...พี่จูนเน่...!!!?", "จุน"), "ทะ...พี่จุน...!!!?")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่จุนเน่เนี่ย...", "จุน"), "พี่จุนเนี่ย...")
        self.assertEqual(mt._normalize_thai_kinship_phrase("เดิมทีพี่ฉันนี่ก็...", "จุน"), "เดิมทีพี่จุนก็...")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่เรนนี่อยู่ไหน", "เรนนี่"), "พี่เรนนี่อยู่ไหน")

        # 2) Extended adjacent overlap trimmer trims middle-embedded duplicates on the immediately next bubble,
        #    without self-trimming exact duplicates or shorter substrings!
        p_in = [
            (
                [
                    {"id": 3, "bubble_id": 3, "source_text": "シルバーは? 魔力源 消失したまま", "translated_text": "แล้วซิลเวอร์ล่ะ? แหล่งพลังเวทยังคงหายไป"},
                    {"id": 4, "bubble_id": 4, "source_text": "そっ 魔力源 消失したまま \"敵\"も驚き…?", "translated_text": "งั้นเหรอ... แม้แต่ศัตรูยังตกใจ...?"},
                ],
                "s",
            )
        ]
        cv_in = [
            [
                {"bubble_id": 3, "bbox_norm": [360, 460, 490, 560], "glyph_count": 8, "rect_fill": 0.8, "solidity": 0.92},
                {"bubble_id": 4, "bbox_norm": [380, 360, 495, 470], "glyph_count": 10, "rect_fill": 0.82, "solidity": 0.92},
            ]
        ]
        deduped = mt._dedupe_hallucinated_page_bubbles(p_in, cv_in, req_id="req-v34-ov")
        self.assertEqual(deduped[0][0][0]["source_text"], "シルバーは?")
        self.assertTrue(deduped[0][0][0].get("_suffix_trimmed"))
        self.assertIn("敵", deduped[0][0][1]["source_text"])

        # 3) Kinship unification inside `_unify_thai_character_names_across_batch` fixes `純姉` -> `พี่จุน`
        kin_batch = [
            (
                [
                    {"speaker_or_note": "Boy (male)", "source_text": "純(じゅん)姉…", "translated_text": "พี่จุน..."},
                    {"speaker_or_note": "Boy (male)", "source_text": "じ…純姉っ !!!?", "translated_text": "ทะ...พี่จูนเน่...!!!?"},
                    {"speaker_or_note": "Boy (male)", "source_text": "でもどうして純姉の変身が", "translated_text": "แต่ทำไมการแปลงร่างของพี่ฉันนี่ถึงคลายลง"},
                ],
                "s",
            )
        ]
        synced = mt._unify_thai_character_names_across_batch(kin_batch, "Thai", req_id="req-v34-kin")
        self.assertEqual(synced[0][0][1]["translated_text"], "ทะ...พี่จุน...!!!?")
        self.assertIn("พี่จุนถึงคลายลง", synced[0][0][2]["translated_text"])


    def test_v17_34_1_precommit_edge_cases_kinship_furi_after_no_vowel_collisions_and_hiragana_overlap_guard(self):
        # 1) Exact vowel-length normalizer never collides distinct names (`พี่จิน`/`พี่เจน`/`พี่ชิน`),
        #    never matches inside `รุ่นพี่`/`ลูกพี่`, never strips Thai particles (`นี่`/`นี้`),
        #    never breaks `พี่ฉันนี่แหละ`/`พี่ฉันนี่เอง` or 1st-person possessive (`allow_pron_corrupt=False`),
        #    and works before ANY Thai word (`คุณพี่จูนเน่คะ`, `พี่จูนถูกจับ`)!
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่จินอยู่ไหน", "จุน"), "พี่จินอยู่ไหน")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่เจนมาแล้ว", "จุน"), "พี่เจนมาแล้ว")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่ชินเน่...", "จุน"), "พี่ชินเน่...")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่เมย์นี้ไม่ไหวเลย", "เมย์"), "พี่เมย์นี้ไม่ไหวเลย")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่จุนนี่เก่งจังเลยนะ", "จุน"), "พี่จุนนี่เก่งจังเลยนะ")
        self.assertEqual(mt._normalize_thai_kinship_phrase("รุ่นพี่จุนเน่มาแล้ว", "จุน"), "รุ่นพี่จุนเน่มาแล้ว")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่ฉันนี่แหละที่เป็นคนทำ", "จุน"), "พี่ฉันนี่แหละที่เป็นคนทำ")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่ฉันนี่...?", "จุน", allow_pron_corrupt=False), "พี่ฉันนี่...?")
        self.assertEqual(mt._normalize_thai_kinship_phrase("คุณพี่จูนเน่คะ", "จุน"), "คุณพี่จุนคะ")
        self.assertEqual(mt._normalize_thai_kinship_phrase("พี่จูนถูกจับไปแล้ว!", "จุน"), "พี่จุนถูกจับไปแล้ว!")

        # 2) Post-kinship furigana `純姉(じゅんねぇ)` confirms `純`->`จุน` & `じゅん`, while rejecting `義姉(ぎし)`
        #    and keeping real names ending in `นี่` (`พี่เรนนี่`, `พี่มินนี่`) 100% intact!
        furi_bubs = [
            {"source_text": "俺は純姉（じゅんねぇ）の…", "translated_text": "แบบเดียวกับพี่จุนเน่..."},
            {"source_text": "義姉(ぎし)が来た", "translated_text": "พี่สะใภ้มาแล้ว"},
            {"source_text": "レニー(れにー)姉どこ？", "translated_text": "พี่เรนนี่อยู่ไหน?"},
        ]
        conf, kmap = mt._extract_furigana_confirmed_names_for_thai(furi_bubs, return_kana_readings=True)
        self.assertEqual(conf.get("純"), "จุน")
        self.assertEqual(kmap.get("純"), "じゅん")
        self.assertNotIn("義", conf)
        self.assertEqual(mt._extract_thai_name_after_phi("พี่เรนนี่อยู่ไหน", expected_kana="れにー"), "เรนนี่")
        self.assertEqual(mt._extract_thai_name_after_phi("พี่ฉันนี่...?", expected_kana="じゅん"), "")

        # 3) Middle-overlap trimmer does NOT false-trim shared pure-Hiragana grammatical endings
        p_hira = [
            (
                [
                    {"id": 1, "bubble_id": 1, "source_text": "ずっとそう思っているんだ", "translated_text": "คิดแบบนั้นมาตลอดเลยล่ะ"},
                    {"id": 2, "bubble_id": 2, "source_text": "やっぱり思っているんだってさ", "translated_text": "ว่าแล้วเชียวว่าคิดแบบนั้น"},
                ],
                "s",
            )
        ]
        cv_hira = [
            [
                {"bubble_id": 1, "bbox_norm": [100, 500, 220, 620], "glyph_count": 8, "rect_fill": 0.8, "solidity": 0.92},
                {"bubble_id": 2, "bbox_norm": [120, 350, 240, 470], "glyph_count": 8, "rect_fill": 0.8, "solidity": 0.92},
            ]
        ]
        kept_h = mt._dedupe_hallucinated_page_bubbles(p_hira, cv_hira, req_id="req-v34-1-hira")
        self.assertEqual(kept_h[0][0][0]["source_text"], "ずっとそう思っているんだ")
        self.assertFalse(kept_h[0][0][0].get("_suffix_trimmed", False))


    def test_v17_35_anchor_flash_promotion_nmt_codename_guard_furi_kana_and_dark_recovery(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 35))

        # 1) `_extract_furigana_confirmed_names_for_thai` records `kana_map["魂"] = "こころ"` even when
        #    Stage 1 dropped a syllable (`โคโระ`), enabling BOTH furigana contradiction override AND Page 41 `ここ…` stammer!
        p17_bubs = [
            {"speaker_or_note": "Kokoro (male)", "source_text": "魂(こころ)後(うし)ろっ!!!!", "translated_text": "โคโระ ข้างหลัง!!!!"},
            {"speaker_or_note": "Friend (female)", "source_text": "魂ちゃんおはよう", "translated_text": "โคโระจัง อรุณสวัสดิ์"},
        ]
        conf, kmap = mt._extract_furigana_confirmed_names_for_thai(p17_bubs, return_kana_readings=True)
        self.assertEqual(kmap.get("魂"), "こころ")
        pol_gloss = {"魂": "โคโระ"}
        overrides = mt._detect_furigana_contradictions_for_thai(p17_bubs, pol_gloss)
        self.assertEqual(overrides, [("魂", "こころ", "โคโระ")])
        self.assertNotIn("魂", pol_gloss)

        # 2) Multi-occurrence single-Kanji honorific names (`>= 2` times, including `さん -> คุณ<Name>`)
        #    carry forward across chapters while 1-off un-furigana'd guesses & common `คุณ...` nouns do NOT lock!
        ch1_repeat = [
            (
                [
                    {"speaker_or_note": "Friend (female)", "source_text": "純さんこの時間に登校は珍しいね", "translated_text": "แปลกจังนะคะที่คุณจุนมาโรงเรียนเวลานี้เนี่ย"},
                    {"speaker_or_note": "Boy (male)", "source_text": "純さんすごい", "translated_text": "คุณจุนสุดยอด"},
                    {"speaker_or_note": "Girl (female)", "source_text": "謎くん", "translated_text": "นาโซะคุง"},
                ],
                "s",
            )
        ]
        g_rep = mt._build_combined_thai_glossary(ch1_repeat)
        self.assertEqual(g_rep.get("純"), "จุน")
        self.assertNotIn("謎", g_rep)
        self.assertEqual(mt._extract_thai_name_after_khun("คุณครูมาแล้ว"), "")
        self.assertEqual(mt._extract_thai_name_after_khun("คุณภาพดีมาก"), "")

        # 3) Katakana-English codename rescue prevents NMT from translating `――ピュア… シルバー…が` into `--เพียว... เงิน...`!
        rescued_en = mt._rescue_stuttered_katakana_codename(
            "――ピュア… シルバー…が",
            {"ピュアシルバー": "Pure Silver"},
            "Thai",
        )
        self.assertIn("Pure Silver", rescued_en)
        self.assertNotIn("เงิน", rescued_en)

        # 4) `_recover_omitted_pages_async` recovers pages that omitted a real `is_dark` bubble (glyph_count >= 6)!
        rec_calls = []

        async def _fake_single(src, fn, lang, series_context_hint="", req_id=""):
            rec_calls.append(fn)
            return [
                {"bubble_id": 1, "translated_text": "a"},
                {"bubble_id": 2, "translated_text": "b"},
                {"bubble_id": 3, "translated_text": "c"},
                {"bubble_id": 4, "translated_text": "Pure Silver"},
            ], "s", [{"bubble_id": i} for i in range(1, 5)]

        pages_2 = [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p2.bin", "p2.jpg")]
        res_2 = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            (
                [
                    {"bubble_id": 1, "translated_text": "a"},
                    {"bubble_id": 2, "translated_text": "b"},
                    {"bubble_id": 3, "translated_text": "c"},
                ],
                "s2",
            ),
        ]
        cv_2 = [
            [{"bubble_id": 1, "glyph_count": 8}],
            [
                {"bubble_id": 1, "glyph_count": 10},
                {"bubble_id": 2, "glyph_count": 10},
                {"bubble_id": 3, "glyph_count": 10},
                {"bubble_id": 4, "glyph_count": 9, "is_dark": True},
            ],
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_single):
            out_res, _ = asyncio.run(
                mt._recover_omitted_pages_async(pages_2, res_2, cv_2, "Thai", req_id="req-v35-dk")
            )
        self.assertEqual(rec_calls, ["p2.jpg"])
        self.assertEqual(len(out_res[1][0]), 4)


    def test_v17_36_no_common_noun_furi_hijack_exact_stammer_prefix_and_shift_recovery(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 36))

        # 1) Quoted common noun with furigana (`“金(かね)”` -> `"เงิน"`, `『悪魔具(アクマグ)』` -> `"อุปกรณ์ปีศาจ"`)
        #    MUST NOT be added to `confirmed` / `kana_map` or hijacked into `"คะเนะ"` by furigana override!
        p11_bubs = [
            {"speaker_or_note": "Delinquent (male)", "source_text": '――よう静(せい)… 昨日言った“金(かね)”は持ってきたか？', "translated_text": '...ว่าไงเซย์... "เงิน" ที่บอกเมื่อวาน เอามาหรือเปล่า?'},
            {"speaker_or_note": "Enemy (female)", "source_text": '『悪魔具(アクマグ)』！', "translated_text": '"อุปกรณ์ปีศาจ"!'},
            {"speaker_or_note": "Narration", "source_text": '『順一(じゅんいち)』兄は', "translated_text": '"จุนอิจิ" พี่ชาย'},
        ]
        conf, kmap = mt._extract_furigana_confirmed_names_for_thai(p11_bubs, return_kana_readings=True)
        self.assertNotIn("金", conf)
        self.assertNotIn("金", kmap)
        self.assertNotIn("悪魔具", conf)
        self.assertNotIn("悪魔具", kmap)
        self.assertEqual(conf.get("順一"), "จุนอิจิ")
        pol_gloss = dict(conf)
        self.assertEqual(mt._detect_furigana_contradictions_for_thai(p11_bubs, pol_gloss), [])

        # 2) Dynamic Thai syllable stammer prefix computes exact 2-syllable prefix (`ここ` -> `โคโค`, `さゆ` -> `ซายู`)
        self.assertEqual(mt._thai_stammer_prefix_for_kana("โคโคโระ", "こころ", "ここ"), "โคโค")
        self.assertEqual(mt._thai_stammer_prefix_for_kana("ซายูริ", "さゆり", "さゆ"), "ซายู")
        self.assertEqual(mt._thai_stammer_prefix_for_kana("จุนอิจิ", "じゅんいち", "じゅん"), "จุน")

        # 3) `_detect_sequential_badge_shift` catches trailing `is_dark` badge with `glyph_count >= 3`
        #    AND catches internal shift where `empty_badge_ids` hid a trailing real dark badge while a tiny badge got a long line!
        page_cv_dk = [
            {"bubble_id": 1, "glyph_count": 10},
            {"bubble_id": 2, "glyph_count": 10},
            {"bubble_id": 3, "glyph_count": 4},
            {"bubble_id": 4, "glyph_count": 12, "is_dark": True},
            {"bubble_id": 5, "glyph_count": 4},
            {"bubble_id": 6, "glyph_count": 4, "is_dark": True},
        ]
        shifted_bubs = [
            {"bubble_id": 1, "source_text": "aaa", "translated_text": "aaa"},
            {"bubble_id": 2, "source_text": "bbb", "translated_text": "bbb"},
            {"bubble_id": 3, "source_text": "ccc", "translated_text": "ccc"},
            {"bubble_id": 4, "source_text": "ddd", "translated_text": "ddd"},
            {"bubble_id": 5, "source_text": "あの人間を魔物に変容しなさいっ!!!", "translated_text": "จงเปลี่ยนมนุษย์ผู้นั้นให้กลายเป็นอสูรซะ!!!"},
        ]
        is_sh, miss_ids = mt._detect_sequential_badge_shift(shifted_bubs, page_cv_dk, {1, 2, 3, 4, 5})
        self.assertTrue(is_sh)
        self.assertIn(6, miss_ids)
        # Even if model put #6 in empty_badge_ids, long dialogue on tiny #5 while trailing #6 is_dark flags shift!
        is_sh2, _ = mt._detect_sequential_badge_shift(shifted_bubs, page_cv_dk, {1, 2, 3, 4, 5, 6})
        self.assertTrue(is_sh2)


    def test_v17_37_gibberish_loop_stammer_enforce_kinship_ha_guard_name_drop_and_recovery(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 37))

        # 1) `_is_valid_target_script` rejects English coordinate/gibberish repetition loop even when prefixed by Thai (`หา!! Line 880 to 920...`)
        self.assertFalse(
            mt._is_valid_target_script(
                "หา!! Line 880 to 920 bottom frame corner left side speech slice sound character vocal noise",
                "なっ",
                "Thai",
            )
        )
        # Valid Thai + short grounded English codename still passes!
        self.assertTrue(
            mt._is_valid_target_script(
                "แล้ว Pure Silver ล่ะ?",
                "ピュアシルバーは?",
                "Thai",
            )
        )

        # 2) Clean glossary boundaries: no verb bleed (`วาตานาเบะพัง`) and no leading hiragana clause (`せせせ静`, `いいんだ純`)
        self.assertEqual(
            mt._extract_thai_name_after_khun("เรื่องสัตว์อสูรเมื่อคืนน่ะ บ้านของคุณวาตานาเบะพังไปครึ่งหลังแน่ะ~"),
            "วาตานาเบะ",
        )
        g_clean = mt._build_dialogue_name_glossary_for_thai(
            [
                {"source_text": "せせせ静くん！ 払った方がいいですよ？", "translated_text": "เซย์คุง! จ่ายเถอะนะ"},
                {"source_text": "いいんだ純君 ご苦労だった", "translated_text": "ไม่เป็นไรหรอก จุนคุง"},
            ]
        )
        self.assertEqual(g_clean.get("静"), "เซย์")
        self.assertEqual(g_clean.get("純"), "จุน")
        self.assertNotIn("せせせ静", g_clean)
        self.assertNotIn("いいんだ純", g_clean)

        # 3) Stage 2 guards: block `ちゃん -> พี่` hallucination, block surname deletion (`อาไค`),
        #    enforce female `ฮะ -> นะ`, and enforce confirmed kana stammer (`ここ… -> โคโค...`) even if Stage 2 leaves `ที่นี่`!
        self.assertTrue(
            mt._stage2_hallucinated_kinship_or_dropped_name(
                "魂(こころ)ちゃん ダメ…！",
                "โคโคโระจัง อย่าฮะ...!",
                "พี่โคโคโระ อย่าฮะ...!",
                "Thai",
                known_thai_names={"โคโคโระ"},
            )
        )
        self.assertTrue(
            mt._stage2_hallucinated_kinship_or_dropped_name(
                "なんだよ ちび赤井！",
                "ว่าไงนะ เจ้าเด็กเตี้ยอาไค!",
                "ว่าไงนะ ไอ้เด็กเตี้ย!",
                "Thai",
                known_thai_names={"อาไค", "โคโคโระ"},
            )
        )
        # Deterministic stammer enforcement fixes `ที่นี่... เอ๊ะ...??` -> `โคโค... เอ๊ะ...??`
        self.assertEqual(
            mt._enforce_confirmed_kana_stammer_thai(
                "ここ…え…??",
                "ที่นี่... เอ๊ะ...??",
                {"ここ": "โคโค"},
            ),
            "โคโค... เอ๊ะ...??",
        )
        # Severe Stage 1 clause truncation (`?` dropped from long JP question) is flagged!
        self.assertTrue(
            mt._is_stage1_severely_truncated_draft(
                "—よう静… 昨日言った“金”は持って来たか？",
                "-ว่าไง เซย์...",
                "Thai",
            )
        )
        self.assertFalse(
            mt._is_stage1_severely_truncated_draft(
                "—よう静… 昨日言った“金”は持って来たか？",
                "-ว่าไงเซย์... เงินที่บอกเมื่อวานเอามาหรือเปล่า?",
                "Thai",
            )
        )

        # 4) Strip raw X `Caption:` lines from `series_context_hint` so weak fallbacks (Nemotron) cannot copy captions into speech bubbles
        cleaned_meta = mt._strip_raw_social_captions_from_hint(
            "Platform: X (Twitter)\nAuthor / Artist: 林哲也 (@tetuya_hayashi)\nCaption: メス堕ちしたら男にゃ戻れなくなるTS魔法少女の話(1/11)\nAuthor Profile Tag: テスト"
        )
        self.assertIn("Author / Artist:", cleaned_meta)
        self.assertNotIn("メス堕ちしたら", cleaned_meta)
        self.assertNotIn("Caption:", cleaned_meta)

        # 5) `_recover_omitted_pages_async` accepts `missing_dense_badge` recovery on EQUAL count (`7 -> 7`)
        #    when `new_bubbles` actually covers the omitted dense badge ID!
        async def _fake_rec_eq(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [{"bubble_id": i, "translated_text": f"ok{i}"} for i in (1, 2, 3, 4, 5, 6, 9)],
                "sum",
                [{"bubble_id": i} for i in range(1, 10)],
            )

        pages_2 = [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p2.bin", "p2.jpg")]
        res_2 = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            ([{"bubble_id": i, "translated_text": f"old{i}"} for i in range(1, 8)], "s2"),
        ]
        cv_2 = [
            [{"bubble_id": 1, "glyph_count": 8}],
            [{"bubble_id": i, "glyph_count": (18 if i == 9 else 10)} for i in range(1, 10)],
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_eq):
            out_r, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    pages_2, res_2, cv_2, "Thai", req_id="req-v37-eq", accounted_bids_per_page=[{1}, {1, 2, 3, 4, 5, 6, 7}]
                )
            )
        self.assertIn(9, {b["bubble_id"] for b in out_r[1][0]})


    def test_v17_38_clean_name_like_kinship_furi_degraded_isolation_recovery_and_furigana_dedupe(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 38))

        # 1) `_detect_furigana_contradictions_for_thai` must NOT ban `พี่จุน` for `純(じゅん)` (strips Thai kinship prefix `พี่`/`คุณ`),
        #    while still catching genuine contradictions (`魂(こころ)` vs `ชิซึ` / `静(せい)` vs `ชิซุกะ`)!
        p_furi = [
            {"source_text": "純(じゅん)さんおはよう", "translated_text": "คุณจุน อรุณสวัสดิ์"},
            {"source_text": "魂(こころ)後ろっ！", "translated_text": "โคโคโระ ข้างหลัง!"},
        ]
        g_test = {"純": "พี่จุน", "魂": "ชิซึ"}
        overrides = mt._detect_furigana_contradictions_for_thai(p_furi, g_test)
        self.assertEqual(overrides, [("魂", "こころ", "ชิซึ")])
        self.assertEqual(g_test.get("純"), "พี่จุน")
        self.assertNotIn("魂", g_test)

        # 2) Stage 2 glossary extraction ignores generic `"Mysterious Character"` dialogue sentences AND
        #    excludes `degraded_pages=True` (Nemotron) pages so degraded hallucinations never poison `Stage2Context`!
        seen_overviews = []

        async def _fake_chunk_v38(chunk_idx, total_chunks, chunk_pages, story_overview, target_lang_name, series_context_hint, req_id, ai_sem, cf_sem):
            seen_overviews.append(story_overview)
            b_map = {item["i"]: item["draft"] for pg in chunk_pages for item in pg.get("b", [])}
            return {pg["p"]: pg.get("sum", "") for pg in chunk_pages}, b_map, "gemma-4-26b-a4b-it", 0.05

        ch_pages_v38 = [
            # Page 1: degraded Nemotron hallucination (`魂=ชิซึ`, `せん=เซ็น`) -> MUST be excluded from Stage2Context!
            (
                [
                    {"bubble_id": 1, "speaker_or_note": "Boy", "source_text": "せんくんもう来てるよ", "translated_text": "เซ็นคุง มาแล้วนะ"},
                    {"bubble_id": 2, "speaker_or_note": "Boy", "source_text": "魂ちゃん静か", "translated_text": "ชิซึจัง เงียบๆ"},
                ],
                "Degraded page 1",
            ),
            # Page 2: trusted Gemini page (`純(じゅん)=จุน`, plus `"Mysterious Character"` dialogue that MUST NOT enter `name_pairs`!)
            (
                [
                    {"bubble_id": 1, "speaker_or_note": "Mysterious Character (female)", "source_text": "アタシが解放してあげる♡", "translated_text": "เดี๋ยวฉันจะปลดปล่อยให้เองนะ♡"},
                    {"bubble_id": 2, "speaker_or_note": "Boy", "source_text": "純(じゅん)くんおはよう", "translated_text": "จุนคุง อรุณสวัสดิ์"},
                ],
                "Trusted page 2",
            ),
        ]
        with patch.object(mt, "_polish_single_chunk_gemma_async", side_effect=_fake_chunk_v38):
            asyncio.run(
                mt._polish_manga_translations_gemma_async(
                    ch_pages_v38,
                    "Thai",
                    req_id="req-v38-deg",
                    degraded_pages=[True, False],
                )
            )
        self.assertTrue(seen_overviews)
        ov0 = seen_overviews[0]
        self.assertIn("純(じゅん)=จุน", ov0)
        self.assertNotIn("เซ็น", ov0)
        self.assertNotIn("ชิซึ", ov0)
        self.assertNotIn("アタシが解放", ov0)

        # 3) `_dedupe_hallucinated_page_bubbles` drops adjacent pure-kana furigana split duplicate (`いちじてったい` vs `一時撤退よっ!!!`)
        cv_p39 = [
            {"bubble_id": 2, "bbox_norm": [95, 480, 210, 540], "glyph_count": 7, "rect_fill": 0.90, "solidity": 0.95, "is_dark": True},
            {"bubble_id": 3, "bbox_norm": [205, 485, 232, 535], "glyph_count": 5, "rect_fill": 0.85, "solidity": 0.92, "is_dark": True},
            {"bubble_id": 4, "bbox_norm": [600, 100, 750, 240], "glyph_count": 12, "rect_fill": 0.80, "solidity": 0.90, "is_dark": False},
        ]
        res_p39 = [
            (
                [
                    {"bubble_id": 2, "source_text": "いちじてったい", "translated_text": "ถอยทัพชั่วคราว"},
                    {"bubble_id": 3, "source_text": "一時撤退よっ!!!", "translated_text": "ถอยทัพชั่วคราวก่อนโว้ย!!!"},
                    {"bubble_id": 4, "source_text": "なんとか なったのか?", "translated_text": "จัดการได้แล้วงั้นเหรอ?"},
                ],
                "Page 39",
            )
        ]
        dedup_p39 = mt._dedupe_hallucinated_page_bubbles(res_p39, [cv_p39], req_id="req-v38-furi")
        kept_ids = [b["bubble_id"] for b in dedup_p39[0][0]]
        self.assertEqual(kept_ids, [3, 4])

        # 4) `_detect_sequential_badge_shift` catches tiny-area SFX badge (`area < 1.2%`, 6 glyphs) holding long dialogue while trailing real badge is omitted!
        cv_p41 = [
            {"bubble_id": i, "bbox_norm": [100 + i * 50, 100, 180 + i * 50, 240], "glyph_count": 12, "is_dark": False}
            for i in range(1, 11)
        ] + [
            {"bubble_id": 11, "bbox_norm": [880, 180, 945, 245], "glyph_count": 6, "is_dark": False},  # area = 0.0042 (< 1.2%)
            {"bubble_id": 12, "bbox_norm": [835, 10, 990, 190], "glyph_count": 18, "is_dark": False},
        ]
        bubs_p41 = [{"bubble_id": i, "source_text": f"台詞{i}", "translated_text": f"บทพูด{i}"} for i in range(1, 11)] + [
            {"bubble_id": 11, "source_text": "赤井魂の“従妹”の…", "translated_text": "เป็น... \"ลูกพี่ลูกน้อง\" ของอาไก โคโคโระ..."}
        ]
        shifted_41, miss_41 = mt._detect_sequential_badge_shift(bubs_p41, cv_p41, accounted_bids=set(range(1, 13)))
        self.assertTrue(shifted_41)
        self.assertIn(12, miss_41)

        # 5) `_recover_omitted_pages_async`:
        #    (a) Rejects degraded Nemotron equal-count (`5 -> 5`) overwrite over non-degraded Gemini batch;
        #    (b) Accepts non-degraded Gemini `sequential_shift` (`8 -> 7`) when `new` covers omitted trailing badge `[9]`!
        async def _fake_rec_v38(src, fn, lang, series_context_hint="", req_id=""):
            if req_id.endswith("-p1"):
                mt._LAST_SINGLE_DEGRADED[req_id] = True
                return (
                    [{"bubble_id": i, "translated_text": f"nem{i}"} for i in range(1, 6)],
                    "nem",
                    [{"bubble_id": i} for i in range(1, 7)],
                )
            mt._LAST_SINGLE_DEGRADED[req_id] = False
            return (
                [{"bubble_id": i, "translated_text": f"gem{i}"} for i in (1, 2, 3, 4, 5, 6, 9)],
                "gem",
                [{"bubble_id": i} for i in range(1, 10)],
            )

        pages_v38 = [("/tmp/p12.bin", "p12.jpg"), ("/tmp/p13.bin", "p13.jpg")]
        res_v38 = [
            ([{"bubble_id": i, "translated_text": f"old12_{i}"} for i in range(1, 6)], "s12"),
            ([{"bubble_id": i, "translated_text": f"old13_{i}"} for i in range(1, 9)], "s13"),
        ]
        cv_v38 = [
            [{"bubble_id": i, "glyph_count": 10} for i in range(1, 7)],
            [{"bubble_id": i, "glyph_count": (16 if i == 9 else 10)} for i in range(1, 10)],
        ]
        mt._LAST_BATCH_DEGRADED_PAGES["req-v38-rec"] = [False, False]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_v38):
            out_v38, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    pages_v38,
                    res_v38,
                    cv_v38,
                    "Thai",
                    req_id="req-v38-rec",
                    accounted_bids_per_page=[{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5, 6, 7, 8}],
                )
            )
        mt._LAST_BATCH_DEGRADED_PAGES.pop("req-v38-rec", None)
        # Page 12 kept Gemini `old12_1` (blocked degraded Nemotron `5 -> 5` regression!)
        self.assertEqual(out_v38[0][0][0]["translated_text"], "old12_1")
        # Page 13 accepted cleaner non-degraded Gemini `8 -> 7` covering omitted badge `#9`!
        self.assertIn(9, {b["bubble_id"] for b in out_v38[1][0]})
        self.assertEqual(out_v38[1][0][0]["translated_text"], "gem1")


    def test_v17_39_katakana_english_upgrade_sfx_skip_visual_roster_pastel_dedupe_and_merged_recovery(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 39))

        # 1) `_build_katakana_proper_noun_glossary_for_thai`:
        #    - Prefers unbracketed clean English codename (`Silver Wing`) over garbled Thai (`ซิลเวอร์วิงง`)!
        #    - Skips repetitive Katakana laughter/SFX (`シシシッ -> หึๆๆ`)!
        bubs_kata = [
            {"source_text": "『シルバーウィング』", "translated_text": '"ซิลเวอร์วิงง"'},
            {"source_text": "シルバーウィングを守るんだ！", "translated_text": "ต้องปกป้อง Silver Wing ให้ได้!"},
            {"source_text": "シシシ…ッ", "translated_text": "หึๆๆ..."},
        ]
        k_gloss = mt._build_katakana_proper_noun_glossary_for_thai(bubs_kata)
        self.assertEqual(k_gloss.get("シルバーウィング"), "Silver Wing")
        self.assertNotIn("シシシッ", k_gloss)

        # 2) `_build_cross_batch_manga_carryover_hint`:
        #    - Keeps English-rendered Katakana codenames hard-locked (`シルバーウィング=Silver Wing`),
        #      while keeping Thai-only Katakana drafts advisory (never hard-locking garbled Thai across chapters!)
        thai_only_kata = [([{"source_text": "『スターブレイド』", "translated_text": '"สตาร์เบลท"'}], "ฉาก")]
        hint_adv = mt._build_cross_batch_manga_carryover_hint(thai_only_kata, "Thai")
        self.assertIn("prefer clean English", hint_adv)
        self.assertNotIn("keep spelling consistent): スターブレイド=สตาร์เบลท", hint_adv)

        # 3) `_extract_verified_visual_roster_from_cached_ocr`:
        #    - Accepts `[Verified Full-Thread Character Roster]` when it contains furigana-confirmed entries (`Kanji(kana)`),
        #      and rejects un-furigana'd / `[VisionFallback: non_gemini]` OCR!
        good_ocr = (
            "=== Unified Multi-Image Visual & OCR Analysis (24 Images, 2 Batches) ===\n"
            "[ImageTriage: type=manga_comic | conf=0.99 | has_japanese_dialogue=True]\n"
            "[Verified Full-Thread Character Roster (use these exact Thai spellings throughout summary)]:\n"
            "1. [Series / Franchise & Character Identification]:\n"
            "- **蒼(あおい) / Aoi / อาโออิ**: Spiky-haired boy protagonist.\n"
            "- **蓮(れん) / Ren / เร็น**: Calm dark-haired boy.\n\n"
            "--- Batch 1/2 ---"
        )
        vis_roster = mt._extract_verified_visual_roster_from_cached_ocr(good_ocr)
        self.assertIn("Spiky-haired boy protagonist", vis_roster)
        self.assertIn("蒼(あおい)", vis_roster)

        bad_ocr_unverified = (
            "[Verified Full-Thread Character Roster]:\n"
            "- **蒼 / Sou**: Unconfirmed guess with no furigana\n\n--- Batch 1/2 ---"
        )
        self.assertEqual(mt._extract_verified_visual_roster_from_cached_ocr(bad_ocr_unverified), "")
        self.assertEqual(
            mt._extract_verified_visual_roster_from_cached_ocr("[VisionFallback: non_gemini]\n" + good_ocr),
            "",
        )

        # 4) `_dedupe_hallucinated_page_bubbles` drops non-adjacent `is_pastel` duplicate when a classic enclosed bubble has the same text!
        cv_p25 = [
            {"bubble_id": 3, "bbox_norm": [33, 128, 108, 217], "glyph_count": 9, "rect_fill": 0.67, "solidity": 0.83, "is_pastel": True},
            {"bubble_id": 5, "bbox_norm": [222, 72, 356, 123], "glyph_count": 8, "rect_fill": 0.79, "solidity": 0.96, "is_pastel": False},
        ]
        res_p25 = [([
            {"bubble_id": 3, "source_text": "イジメ…るう", "translated_text": "รังแก... กัน..."},
            {"bubble_id": 5, "source_text": "イジメ…るう", "translated_text": "รังแก... กัน..."},
        ], "P25")]
        dedup_p25 = mt._dedupe_hallucinated_page_bubbles(res_p25, [cv_p25], req_id="req-v39-p25")
        self.assertEqual([b["bubble_id"] for b in dedup_p25[0][0]], [5])

        # 5) `_recover_omitted_pages_async` detects `merged_bubble_omission` (e.g. Page 37 `#5` merged `#6` and dumped `#6` into empty_badge_ids!)
        async def _fake_rec_merged(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [
                    {"bubble_id": 1, "source_text": "台詞1", "translated_text": "บทพูด1"},
                    {"bubble_id": 2, "source_text": "え?そんなん知らねぇし", "translated_text": "หา? ฉันไม่รู้เรื่องเว้ย"},
                    {"bubble_id": 3, "source_text": "ボクを握って～", "translated_text": "กำฉันไว้สิ~"},
                ],
                "sum",
                [
                    {"bubble_id": 1, "bbox_norm": [100, 700, 250, 900], "glyph_count": 12, "rect_fill": 0.80, "solidity": 0.92},
                    {"bubble_id": 2, "bbox_norm": [477, 39, 599, 97], "glyph_count": 20, "rect_fill": 0.79, "solidity": 0.88},
                    {"bubble_id": 3, "bbox_norm": [577, 19, 692, 75], "glyph_count": 10, "rect_fill": 0.75, "solidity": 0.86},
                ],
            )

        cv_m = [
            [{"bubble_id": 1, "bbox_norm": [100, 100, 200, 250], "glyph_count": 10, "rect_fill": 0.80, "solidity": 0.92}],
            [
                {"bubble_id": 1, "bbox_norm": [100, 700, 250, 900], "glyph_count": 12, "rect_fill": 0.80, "solidity": 0.92},
                {"bubble_id": 2, "bbox_norm": [477, 39, 599, 97], "glyph_count": 20, "rect_fill": 0.79, "solidity": 0.88},
                {"bubble_id": 3, "bbox_norm": [577, 19, 692, 75], "glyph_count": 10, "rect_fill": 0.75, "solidity": 0.86},
            ],
        ]
        res_m = [
            ([{"bubble_id": 1, "source_text": "ok", "translated_text": "โอเค"}], "s1"),
            (
                [
                    {"bubble_id": 1, "source_text": "台詞1", "translated_text": "บทพูด1"},
                    {"bubble_id": 2, "source_text": "え?そんなん知らねぇしボクを握って～", "translated_text": "หา? ฉันไม่รู้เรื่องเว้ย กำฉันไว้ส-"},
                ],
                "s2",
            ),
        ]
        # Note: badge #3 was dumped into `empty_badge_ids` (so accounted_bids={1,2,3})!
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_merged):
            out_m, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p37.bin", "p37.jpg")],
                    res_m,
                    cv_m,
                    "Thai",
                    req_id="req-v39-merge",
                    accounted_bids_per_page=[{1}, {1, 2, 3}],
                )
            )
        self.assertEqual(len(out_m[1][0]), 3)


    def test_v17_40_katakana_en_sync_abstract_noun_guard_midpage_shift_dark_recovery_and_hygiene(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 40))

        # 1) Verified roster extracts Katakana -> English codenames (`ピュアシルバー -> Pure Silver`)
        roster_txt = (
            "1. [Series / Franchise & Character Identification]:\n"
            "- **魂(こころ) / Kokoro / โคโคโระ**: Protagonist.\n"
            "- **ピュアシルバー / Pure Silver**: Legendary Magical Girl.\n"
            "- **ジェンダレス / Genderless**: Villain priest.\n"
        )
        en_seed = mt._extract_verified_en_codenames_from_roster(roster_txt)
        self.assertEqual(en_seed.get("ピュアシルバー"), "Pure Silver")
        self.assertEqual(en_seed.get("ジェンダレス"), "Genderless")

        # 2) Deterministic Katakana -> English codename unifier catches all Thai phonetic drifts without false positives!
        ch_drift = [
            (
                [
                    {"source_text": "ピュアシルバー魔物と接敵っ!!!", "translated_text": "พิอัวร์ซิลเวอร์ ปะทะกับปีศาจแล้ว...!!!"},
                    {"source_text": "―ピュア…シルバー…が", "translated_text": "-พิอัวร์... ซิลเวอร์... ถูก..."},
                    {"source_text": "ピュアシルバーを守る", "translated_text": "ปกป้องพิวอร์ซิลเวอร์ให้ได้"},
                    {"source_text": "《限定魔法(リミテッドマジック)》発動キキ!!", "translated_text": "เปิดใช้งานลิมิเต็ดแมจิกคิกิ!!"},
                    {"source_text": "魔物が現れた", "translated_text": "ปะทะกับปีศาจแล้ว...!!!"},
                ],
                "พิอัวร์ซิลเวอร์เข้าปะทะกับสัตว์ประหลาด",
            )
        ]
        synced = mt._unify_thai_character_names_across_batch(
            ch_drift,
            "Thai",
            req_id="req-v40-en",
            external_glossary={"ピュアシルバー": "Pure Silver", "リミテッドマジック": "Limited Magic"},
        )
        sb, ss = synced[0]
        self.assertEqual(sb[0]["translated_text"], "Pure Silver ปะทะกับปีศาจแล้ว...!!!")
        self.assertEqual(sb[1]["translated_text"], "-Pure Silver... ถูก...")
        self.assertEqual(sb[2]["translated_text"], "ปกป้อง Pure Silver ให้ได้")
        # Must NOT eat trailing mascot tic `คิกิ`!
        self.assertIn("Limited Magic", sb[3]["translated_text"])
        self.assertIn("คิกิ", sb[3]["translated_text"])
        # Unrelated bubble without `ピュアシルバー` in source must stay untouched!
        self.assertEqual(sb[4]["translated_text"], "ปะทะกับปีศาจแล้ว...!!!")
        self.assertEqual(ss, "Pure Silver เข้าปะทะกับสัตว์ประหลาด")

        # 3) Protect abstract-noun translations from Stage 2 character-name overwrite (Page 26 `#3`)
        self.assertTrue(
            mt._stage2_hallucinated_kinship_or_dropped_name(
                "“魂(こころ)”のデカさだ",
                'แต่วัดกันที่ความยิ่งใหญ่ของ "จิตวิญญาณ" ต่างหาก!',
                'แต่วัดกันที่ความยิ่งใหญ่ของ "โคโคโระ" ต่างหาก!',
                "Thai",
                known_thai_names={"โคโคโระ", "เซย์"},
            )
        )
        # Normal person-name fix still allowed when `src` is NOT abstract-noun grammar
        self.assertFalse(
            mt._stage2_hallucinated_kinship_or_dropped_name(
                "魂(こころ)が魔物に襲われた時",
                "ตอนที่วิญญาณถูกปีศาจโจมตี",
                "ตอนที่โคโคโระถูกปีศาจโจมตี",
                "Thai",
                known_thai_names={"โคโคโระ"},
            )
        )

        # 4) Mid-page tiny-badge overflow shift detection (Page 9 `#2` crammed into tiny gap while huge `#3` omitted!)
        cv_p9 = [
            {"bubble_id": 1, "bbox_norm": [0, 591, 344, 1000], "glyph_count": 76, "is_dark": False},
            {"bubble_id": 2, "bbox_norm": [220, 460, 290, 530], "glyph_count": 4, "is_dark": False},  # area = 0.49% (< 0.8%)
            {"bubble_id": 3, "bbox_norm": [322, 60, 639, 340], "glyph_count": 65, "is_dark": False},  # area = 8.88% omitted!
            {"bubble_id": 4, "bbox_norm": [661, 740, 842, 906], "glyph_count": 53, "is_dark": False},
            {"bubble_id": 5, "bbox_norm": [719, 413, 925, 583], "glyph_count": 55, "is_dark": False},
        ]
        bubs_p9 = [
            {"bubble_id": 1, "source_text": "守れるような！", "translated_text": "ปกป้องให้ได้!"},
            {"bubble_id": 2, "source_text": "魔物と戦うカッケェ男の正義の味方になりてぇんだよ〜!!!!", "translated_text": 'ฉันอยากเป็น "ฝ่ายธรรมะ" สุดเท่ที่เป็นผู้ชาย คอยต่อสู้กับปีศาจ!!!!'},
            {"bubble_id": 4, "source_text": "女の子だけでしょ？", "translated_text": "มีแค่ผู้หญิงไม่ใช่เหรอ?"},
            {"bubble_id": 5, "source_text": "男の魔法戦士になる！", "translated_text": "จะเป็นนักรบเวทมนตร์ชาย!"},
        ]
        sh9, miss9 = mt._detect_sequential_badge_shift(bubs_p9, cv_p9, accounted_bids={1, 2, 3, 4, 5})
        self.assertTrue(sh9)
        self.assertIn(3, miss9)

        # 5) `_recover_omitted_pages_async` recovers omitted prominent dark speech bubble (Page 22 `area=4.78%, gly=3`)
        async def _fake_rec_p22(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [{"bubble_id": i, "translated_text": f"ok{i}"} for i in (1, 2, 3, 4)],
                "sum",
                [{"bubble_id": i} for i in (1, 2, 3, 4)],
            )

        cv_p22 = [
            [{"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8}],
            [
                {"bubble_id": 1, "bbox_norm": [75, 837, 252, 923], "glyph_count": 10, "is_outlined_text": True},
                {"bubble_id": 2, "bbox_norm": [217, 105, 465, 195], "glyph_count": 13, "is_outlined_text": True},
                {"bubble_id": 3, "bbox_norm": [644, 647, 750, 736], "glyph_count": 12},
                {"bubble_id": 4, "bbox_norm": [708, 0, 989, 170], "glyph_count": 3, "is_dark": True},  # area = 4.78%
            ],
        ]
        res_p22 = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            ([{"bubble_id": i, "translated_text": f"old{i}"} for i in (1, 2, 3)], "s2"),
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_p22):
            out_22, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p22.bin", "p22.jpg")],
                    res_p22,
                    cv_p22,
                    "Thai",
                    req_id="req-v40-dk",
                    accounted_bids_per_page=[{1}, {1, 2, 3, 4}],
                )
            )
        self.assertEqual(len(out_22[1][0]), 4)

        # 6) Text hygiene: stray Thai char after `!?` (`...!?ย`), honorific boundary (`โคโคโระจังเซย์คุง`), & Thai BPE spiral
        self.assertEqual(
            mt._strip_stray_post_ellipsis_artifact(
                "あ 有るうう ！！！?",
                "อะ... มีด้วยเหรอเนี่ย...!??",
                "อะ... มีด้วยเหรอเนี่ย...!?ย",
                "Thai",
            ),
            "อะ... มีด้วยเหรอเนี่ย...!?",
        )
        self.assertEqual(
            mt._extract_thai_name_before_honorific("โคโคโระจังเซย์คุงอรุณสวัสดิ์จ้า~", "คุง"),
            "เซย์",
        )
        self.assertFalse(
            mt._is_valid_target_script(
                "ของโปรดที่สุดเลยเว้ยเฮ้ยยยยยั่บหายยยาศการ์ดเรกเก้!!!!",
                "大好物なんだあああああ!!!!",
                "Thai",
            )
        )
        # Normal single stretched shout stays valid!
        self.assertTrue(
            mt._is_valid_target_script(
                "ของโปรดที่สุดเลยโว้ยยยยย!!!!",
                "大好物なんだあああああ!!!!",
                "Thai",
            )
        )


    def test_v17_41_batch_model_order_ei_phonetics_short_alias_summary_sync_and_recovery(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 41))

        # 1) `_discover_manga_batch_models` promotes full Flash ahead of `gemini-3.1-flash-lite`
        with (
            patch.object(mt, "GEMINI_API_KEY", "test-key"),
            patch.object(mt, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mt, "GEMINI_CODE_FLASH_MODEL", "gemini-3.6-flash"),
            patch.object(mt, "_fetch_google_ai_studio_model_names", return_value=[]),
        ):
            chain = asyncio.run(mt._discover_manga_batch_models())
        names = [m[0] for m in chain]
        self.assertEqual(names[0], "gemini-3.5-flash-lite")
        self.assertLess(names.index("gemini-3-flash-preview"), names.index("gemini-3.1-flash-lite"))
        self.assertLess(names.index("gemini-3.6-flash"), names.index("gemini-3.1-flash-lite"))
        self.assertLess(names.index("gemini-3.1-flash-lite"), names.index("gemma-4-26b-a4b-it"))

        # 2) Shortened Katakana alias (`ブレイド` from `スターブレイド=Star Blade`) stays `Blade` (NEVER expanded to `Star Blade`),
        #    while full `スターブレイド` stays `Star Blade`, and stutter-page summary still unifies Thai drift!
        short_alias_batch = [
            (
                [
                    {"source_text": "ブレイドは？", "translated_text": "แล้ว Star Blade ล่ะ?"},
                    {"source_text": "ブレイドが消えた", "translated_text": "เบลดหายไปแล้ว"},
                    {"source_text": "スターブレイド推参！", "translated_text": "สตาร์เบลดมาแล้ว!"},
                ],
                "สตาร์เบลดเข้าต่อสู้",
            ),
            (
                [
                    {"source_text": "—ス…", "translated_text": "-ส..."},
                ],
                "จู่ๆ สตาร์เบลดก็ปรากฏตัวขึ้น",
            ),
        ]
        synced = mt._unify_thai_character_names_across_batch(
            short_alias_batch,
            "Thai",
            req_id="req-v41-alias",
            external_glossary={"スターブレイド": "Star Blade"},
        )
        p1_b, p1_s = synced[0]
        p2_b, p2_s = synced[1]
        self.assertEqual(p1_b[0]["translated_text"], "แล้ว Blade ล่ะ?")
        self.assertEqual(p1_b[1]["translated_text"], "Blade หายไปแล้ว")
        self.assertEqual(p1_b[2]["translated_text"], "Star Blade มาแล้ว!")
        self.assertEqual(p1_s, "Star Blade เข้าต่อสู้")
        # Even on stutter page (`—ス…`), summary unifies Thai drift -> `Star Blade`!
        self.assertEqual(p2_s, "จู่ๆ Star Blade ก็ปรากฏตัวขึ้น")

        # 3) Equal-count `missing_dark_bubble` recovery is accepted when new bubbles cover the omitted dark bubble (Page 34)
        async def _fake_rec_dk_eq(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [{"bubble_id": 1, "translated_text": "a"}, {"bubble_id": 5, "translated_text": "dark_fixed"}],
                "sum",
                [{"bubble_id": 1}, {"bubble_id": 5}],
            )

        cv_eq = [
            [{"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8}],
            [
                {"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8},
                {"bubble_id": 2, "bbox_norm": [120, 10, 200, 100], "glyph_count": 4},
                {"bubble_id": 5, "bbox_norm": [342, 545, 547, 745], "glyph_count": 11, "is_dark": True},
            ],
        ]
        res_eq = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            ([{"bubble_id": 1, "translated_text": "a"}, {"bubble_id": 2, "translated_text": "drifted"}], "s2"),
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_dk_eq):
            out_eq, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p34.bin", "p34.jpg")],
                    res_eq,
                    cv_eq,
                    "Thai",
                    req_id="req-v41-dkeq",
                    accounted_bids_per_page=[{1}, {1, 2, 5}],
                )
            )
        self.assertEqual([b["bubble_id"] for b in out_eq[1][0]], [1, 5])

        # 4) Large omitted classic white bubble (`area>=2.0%, gly>=22`) triggers `missing_dense_badge` even when in `empty_badge_ids` (Page 7)
        async def _fake_rec_p7(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [{"bubble_id": i, "translated_text": f"t{i}"} for i in (1, 2, 3)],
                "sum",
                [{"bubble_id": i} for i in (1, 2, 3)],
            )

        cv_p7 = [
            [{"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8}],
            [
                {"bubble_id": 1, "bbox_norm": [10, 10, 150, 150], "glyph_count": 12},
                {"bubble_id": 2, "bbox_norm": [160, 10, 300, 150], "glyph_count": 12},
                {"bubble_id": 3, "bbox_norm": [747, 289, 925, 430], "glyph_count": 28, "rect_fill": 0.92, "solidity": 0.99},  # area = 2.51%
            ],
        ]
        res_p7 = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            ([{"bubble_id": 1, "translated_text": "t1"}, {"bubble_id": 2, "translated_text": "t2"}], "s2"),
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_p7):
            out_p7, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p7.bin", "p7.jpg")],
                    res_p7,
                    cv_p7,
                    "Thai",
                    req_id="req-v41-p7",
                    accounted_bids_per_page=[{1}, {1, 2, 3}],
                )
            )
        self.assertEqual(len(out_p7[1][0]), 3)

        # 5) Thai `-ei -> -เย์` phonetic guidance present in Stage 1/2 prompts & the multi-image OCR prompt
        import media_context as mc_mod
        self.assertIn("-เย์", mt._build_english_preservation_prompt_rule("Thai"))

        prompts = []

        async def _fake_triage(*args, **kwargs):
            return {}

        async def _fake_gemini_batch(encoded, batch_prompt, **kwargs):
            prompts.append(batch_prompt)
            return "ok"

        with (
            patch.object(mc_mod, "GEMINI_API_KEY", "k"),
            patch.object(mc_mod, "_compress_image_for_vision_ocr_sync", return_value=("AAA", "image/jpeg", True)),
            patch.object(mc_mod, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc_mod, "_call_gemini_multi_image_batch", side_effect=_fake_gemini_batch),
            patch.object(mc_mod, "get_google_model_cooldown", return_value=0.0),
        ):
            asyncio.run(mc_mod._extract_multi_images_single_vision_batch(
                [(b"a", "p1.jpg", "https://x.com/1"), (b"b", "p2.jpg", "https://x.com/2")]
            ))
        self.assertIn("เรย์", prompts[0])


    def test_v17_42_codename_false_match_guard_spaced_furi_demonstrative_fix_dark_aura_and_ocr_budget(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 42))

        # 1) `MangaNameSync` must NEVER corrupt unrelated Thai words like `สภาวะสับสน` into `ส Pure Silver สน`,
        #    while still unifying genuine phonetic drifts on full & stutter pages!
        ch_sum = [
            (
                [{"source_text": "魔物の力だ", "translated_text": "พลังของปีศาจ"}],
                "ตัวร้ายโจมตีขณะที่ตัวเอกตกอยู่ในสภาวะสับสนและถูกครอบงำ",
            ),
            (
                [{"source_text": "—ス…", "translated_text": "-ส..."}],
                "จู่ๆ สตาร์เบลดก็ปรากฏตัวขึ้น",
            ),
        ]
        synced = mt._unify_thai_character_names_across_batch(
            ch_sum,
            "Thai",
            req_id="req-v42-safe",
            external_glossary={"ピュアシルバー": "Pure Silver", "スターブレイド": "Star Blade"},
        )
        self.assertIn("สภาวะสับสน", synced[0][1])
        self.assertNotIn("Pure Silver", synced[0][1])
        self.assertEqual(synced[1][1], "จู่ๆ Star Blade ก็ปรากฏตัวขึ้น")

        # 2) `_detect_furigana_contradictions_for_thai` strips spaces in multi-word Thai names (`อาไค โคโคโระ` vs `あかいこころ`)
        p_sp = [{"source_text": "『赤井心(あかいこころ)』…ですぅ〜", "translated_text": '"อาไค โคโคโระ"...ค่ะ~'}]
        g_sp = {"赤井心": "อาไค โคโคโระ"}
        self.assertEqual(mt._detect_furigana_contradictions_for_thai(p_sp, g_sp), [])
        self.assertEqual(g_sp.get("赤井心"), "อาไค โคโคโระ")

        # 3) Stage 2 surname literalization detector ignores demonstratives (`あの背中(せなか)`, `この俺様(おれさま)`),
        #    while still catching diminutive nickname prefix (`ちび<K2>(<kana>)`) when literalized!
        seen_ov = []

        async def _fake_chunk_v42(chunk_idx, total_chunks, chunk_pages, story_overview, target_lang_name, series_context_hint, req_id, ai_sem, cf_sem):
            seen_ov.append(story_overview)
            b_map = {item["i"]: item["draft"] for pg in chunk_pages for item in pg.get("b", [])}
            return {pg["p"]: pg.get("sum", "") for pg in chunk_pages}, b_map, "gemma-4-26b-a4b-it", 0.01

        ch_sn = [
            (
                [
                    {"bubble_id": 1, "source_text": "あの背中(せなか)を見た瞬間", "translated_text": "วินาทีที่เห็นแผ่นหลังนั้น"},
                    {"bubble_id": 2, "source_text": "この俺様(おれさま)に楯突く気か", "translated_text": "คิดจะลองดีกับท่านผู้นี้รึไง"},
                    {"bubble_id": 3, "source_text": "なんだよちび赤井(あかい)！", "translated_text": "อะไรวะ ไอ้หัวแดงเตี้ย!"},
                ],
                "P1",
            ),
            (
                [{"bubble_id": 1, "source_text": "テスト", "translated_text": "ทดสอบ"}],
                "P2",
            ),
        ]
        with patch.object(mt, "_polish_single_chunk_gemma_async", side_effect=_fake_chunk_v42):
            asyncio.run(mt._polish_manga_translations_gemma_async(ch_sn, "Thai", req_id="req-v42-sn"))
        self.assertTrue(seen_ov)
        self.assertNotIn("背中", seen_ov[0])
        self.assertNotIn("俺様", seen_ov[0])
        self.assertIn("赤井(あかい)", seen_ov[0])

        # 4) `_recover_omitted_pages_async` recovers prominent omitted dark-aura `is_halo_whisper` bubble (Page 15)
        async def _fake_rec_halo(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [{"bubble_id": 1, "translated_text": "a"}, {"bubble_id": 2, "translated_text": "dark_aura_ok"}],
                "sum",
                [{"bubble_id": 1}, {"bubble_id": 2}],
            )

        cv_h = [
            [{"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8}],
            [
                {"bubble_id": 1, "bbox_norm": [364, 55, 519, 226], "glyph_count": 20, "is_dark": True},
                {"bubble_id": 2, "bbox_norm": [644, 55, 817, 238], "glyph_count": 6, "is_halo_whisper": True},  # area = 3.17%
            ],
        ]
        res_h = [
            ([{"bubble_id": 1, "translated_text": "ok"}], "s1"),
            ([{"bubble_id": 1, "translated_text": "a"}], "s2"),
        ]
        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_halo):
            out_h, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p15.bin", "p15.jpg")],
                    res_h,
                    cv_h,
                    "Thai",
                    req_id="req-v42-halo",
                    accounted_bids_per_page=[{1}, {1, 2}],
                )
            )
        self.assertEqual(len(out_h[1][0]), 2)

        # 5) `media_context.py` gives 12p MultiImageOCR adequate wall budget (`>=105s`) & 45s CF 6p sub-chunk timeout
        import media_context as mc_mod
        wall_budgets, sub_timeouts = [], []

        async def _fake_gemini(payload, **kwargs):
            wall_budgets.append(kwargs["max_wall_sec"])
            return None

        class _FakeSession:
            def post(self, url, **kwargs):
                sub_timeouts.append(kwargs["timeout"])
                raise TimeoutError

        imgs = [("AAA", "image/jpeg", f"p{i}.jpg") for i in range(12)]
        with (
            patch.object(mc_mod, "GEMINI_API_KEY", "k"),
            patch.object(mc_mod, "CF_ACCOUNT_ID", "a"),
            patch.object(mc_mod, "CF_API_TOKEN", "t"),
            patch.object(mc_mod, "call_gemini_generate_content_self_healing", side_effect=_fake_gemini),
            patch.object(mc_mod, "get_http_session", return_value=_FakeSession()),
            patch.object(mc_mod.aiohttp, "ClientTimeout", side_effect=lambda total: total),
        ):
            asyncio.run(mc_mod._call_gemini_multi_image_batch(imgs, "prompt"))
            asyncio.run(mc_mod._call_cf_multi_image_batch(imgs, "prompt", timeout_sec=60))
        self.assertGreaterEqual(wall_budgets[0], 105.0)
        self.assertEqual(sub_timeouts, [45.0, 45.0])


    def test_v17_43_katakana_bpe_glossary_guard_and_dark_halo_merged_recovery(self):
        self.assertGreaterEqual(
            tuple(int(x) for x in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split(".")),
            (17, 43),
        )

        # 1) Stage2Context must NEVER lock a Thai+Latin BPE glitch (`シシシ…ッ=ฮ C_...!`) into Katakana->English terms,
        #    while still locking clean English codenames (`ピュアシルバー=Pure Silver`)!
        seen_ov = []

        async def _fake_chunk_v43(chunk_idx, total_chunks, chunk_pages, story_overview, target_lang_name, series_context_hint, req_id, ai_sem, cf_sem):
            seen_ov.append(story_overview)
            b_map = {item["i"]: item["draft"] for pg in chunk_pages for item in pg.get("b", [])}
            return {pg["p"]: pg.get("sum", "") for pg in chunk_pages}, b_map, "gemma-4-26b-a4b-it", 0.01

        res_p11 = [
            (
                [
                    {"bubble_id": 1, "source_text": "シシシ…ッ", "translated_text": "ฮ C_...!", "_raw_translated_text": "ฮ C_...!", "speaker_or_note": "Jun"},
                    {"bubble_id": 2, "source_text": "ピュアシルバー", "translated_text": "Pure Silver", "_raw_translated_text": "Pure Silver", "speaker_or_note": "Narration"},
                ],
                "s1",
            ),
            (
                [{"bubble_id": 1, "source_text": "テスト", "translated_text": "ทดสอบ"}],
                "s2",
            ),
        ]
        with patch.object(mt, "_polish_single_chunk_gemma_async", side_effect=_fake_chunk_v43):
            asyncio.run(
                mt._polish_manga_translations_gemma_async(
                    res_p11,
                    "Thai",
                    req_id="req-v43-bpe",
                )
            )
        self.assertTrue(seen_ov)
        self.assertIn("ピュアシルバー=Pure Silver", seen_ov[0])
        self.assertNotIn("ฮ C_...!", seen_ov[0])
        self.assertNotIn("シシシ…ッ=", seen_ov[0])

        # 2) `PageRecovery` catches compact high-glyph omitted `is_halo_whisper` cloud (Page 31 `そんなの有りぃ!?`, area=0.88%, gly=18)
        cv_p31 = [
            [{"bubble_id": 1, "bbox_norm": [100, 100, 300, 300], "glyph_count": 12, "solidity": 0.92, "rect_fill": 0.85}],
            [
                {"bubble_id": 1, "bbox_norm": [556, 472, 706, 553], "glyph_count": 20, "solidity": 0.96, "rect_fill": 0.82},
                {"bubble_id": 2, "bbox_norm": [677, 367, 783, 450], "glyph_count": 18, "solidity": 0.96, "rect_fill": 0.92, "is_outlined_text": True, "is_halo_whisper": True},
            ],
        ]
        res_p31 = [
            ([{"bubble_id": 1, "source_text": "A", "translated_text": "เอ"}], "p1"),
            ([{"bubble_id": 1, "source_text": "そんなの有りぃ!?", "translated_text": "แบบนั้นก็ได้ด้วยเรอะ!?"}], "p31"),
        ]

        async def _fake_rec_p31(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [
                    {"bubble_id": 1, "source_text": "敵も驚き…?", "translated_text": "ศัตรูก็ตกใจ...?"},
                    {"bubble_id": 2, "source_text": "そんなの有りぃ!?", "translated_text": "แบบนั้นก็ได้ด้วยเรอะ!?"},
                ],
                "p31",
                cv_p31[1],
            )

        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_p31):
            out_p31, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p31.bin", "p31.jpg")],
                    res_p31,
                    cv_p31,
                    "Thai",
                    req_id="req-v43-p31",
                    accounted_bids_per_page=[{1}, {1}],
                )
            )
        self.assertEqual(len(out_p31[1][0]), 2)

        # 3) `PageRecovery` catches omitted `is_dark` bubble (`area=1.76%, gly=3`) merged into adjacent multi-clause dark box (Page 33 `アンタも!`)
        cv_p33 = [
            [{"bubble_id": 1, "bbox_norm": [100, 100, 300, 300], "glyph_count": 12, "solidity": 0.92, "rect_fill": 0.85}],
            [
                {"bubble_id": 1, "bbox_norm": [569, 417, 711, 706], "glyph_count": 30, "solidity": 0.80, "rect_fill": 0.66, "is_dark": True},
                {"bubble_id": 2, "bbox_norm": [569, 285, 711, 409], "glyph_count": 3, "solidity": 0.91, "rect_fill": 0.76, "is_dark": True},
            ],
        ]
        res_p33 = [
            ([{"bubble_id": 1, "source_text": "A", "translated_text": "เอ"}], "p1"),
            (
                [
                    {
                        "bubble_id": 1,
                        "source_text": "アタシは悪魔具神官の「ジェンダーレス」アンタも!",
                        "translated_text": "ฉันคือ Genderless บาทหลวงแห่งเครื่องมือปีศาจ แกเองก็ด้วย!",
                    }
                ],
                "p33",
            ),
        ]

        async def _fake_rec_p33(src, fn, lang, series_context_hint="", req_id=""):
            return (
                [
                    {"bubble_id": 1, "source_text": "アタシは悪魔具神官の「ジェンダーレス」", "translated_text": "ฉันคือ Genderless บาทหลวงแห่งเครื่องมือปีศาจ"},
                    {"bubble_id": 2, "source_text": "アンタも!", "translated_text": "แกเองก็ด้วย!"},
                ],
                "p33",
                cv_p33[1],
            )

        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_p33):
            out_p33, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p33.bin", "p33.jpg")],
                    res_p33,
                    cv_p33,
                    "Thai",
                    req_id="req-v43-p33",
                    accounted_bids_per_page=[{1}, {1}],
                )
            )
        self.assertEqual(len(out_p33[1][0]), 2)


    def test_v17_44_recovery_missing_dense_badge_dedupe_weak_speck_and_flash_lite_tier1(self):
        self.assertGreaterEqual(
            tuple(int(x) for x in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split(".")),
            (17, 44),
        )

        # 1) `PageRecovery` includes `missing_dense_badges` in `omitted` so same-count recoveries (Page 8) are ACCEPTED
        #    AND deduplicates recovered single pages (Page 36 `#3`/`#4` suffix duplicate trimmed)!
        cv_p8 = [
            [{"bubble_id": 1, "bbox_norm": [10, 10, 100, 100], "glyph_count": 8}],
            [
                {"bubble_id": 1, "bbox_norm": [25, 804, 242, 940], "glyph_count": 11, "rect_fill": 0.86, "solidity": 0.98},
                {"bubble_id": 2, "bbox_norm": [442, 30, 717, 213], "glyph_count": 33, "rect_fill": 0.71, "solidity": 0.86},  # dense >=22, area=5.03%
                {"bubble_id": 3, "bbox_norm": [792, 55, 961, 264], "glyph_count": 44, "rect_fill": 0.76, "solidity": 0.95},
            ],
        ]
        res_p8 = [
            ([{"bubble_id": 1, "source_text": "A", "translated_text": "เอ"}], "p1"),
            (
                [
                    {"bubble_id": 1, "source_text": "死んじまった", "translated_text": "ไม่รอดแล้ว"},
                    {"bubble_id": 3, "source_text": "ピュアシルバーの背中が現われたんだ", "translated_text": "แผ่นหลังของ Pure Silver ปรากฏขึ้น"},
                ],
                "p8",
            ),
        ]

        async def _fake_rec_p8(src, fn, lang, series_context_hint="", req_id=""):
            # Same count (2 -> 2) or improved, covering omitted dense badge #2 (`_covers_omitted=True`)!
            return (
                [
                    {"bubble_id": 1, "source_text": "死んじまった", "translated_text": "ไม่รอดแล้ว"},
                    {"bubble_id": 2, "source_text": "ピュアシルバーの背中が現われたんだ", "translated_text": "แผ่นหลังของ Pure Silver ปรากฏขึ้น"},
                ],
                "p8",
                cv_p8[1],
            )

        with patch.object(mt, "extract_and_translate_manga_bubbles", side_effect=_fake_rec_p8):
            out_p8, _ = asyncio.run(
                mt._recover_omitted_pages_async(
                    [("/tmp/p1.bin", "p1.jpg"), ("/tmp/p8.bin", "p8.jpg")],
                    res_p8,
                    cv_p8,
                    "Thai",
                    req_id="req-v44-p8",
                    accounted_bids_per_page=[{1}, {1, 2, 3}],  # badge #2 was marked empty_badge_ids -> still dense omitted!
                )
            )
        self.assertEqual([b["bubble_id"] for b in out_p8[1][0]], [1, 2])

        # 2) `MangaDedupe` keeps a high-glyph `is_halo_whisper` dark cloud (`gly=22`) over an adjacent tiny classic speck (`gly=2`) (Page 39)!
        cv_p39 = [
            [
                {"bubble_id": 1, "bbox_norm": [94, 490, 209, 550], "glyph_count": 22, "rect_fill": 0.92, "solidity": 0.96, "is_outlined_text": True, "is_halo_whisper": True},
                {"bubble_id": 2, "bbox_norm": [208, 498, 227, 532], "glyph_count": 2, "rect_fill": 0.93, "solidity": 0.94, "is_outlined_text": False},
            ]
        ]
        res_p39 = [
            (
                [
                    {"bubble_id": 1, "source_text": "一時撤退よっ!!!", "translated_text": "ถอยทัพชั่วคราวกันก่อน!!!"},
                    {"bubble_id": 2, "source_text": "一時撤退よっ!!!", "translated_text": "ถอยทัพชั่วคราวกันก่อน!!!"},
                ],
                "p39",
            )
        ]
        deduped_p39 = mt._dedupe_hallucinated_page_bubbles(res_p39, cv_p39, req_id="req-v44-p39")
        self.assertEqual([b["bubble_id"] for b in deduped_p39[0][0]], [1])


    def test_v17_45_dedupe_strong_flash_spiky_bubble_beats_dark_hair_false_positive(self):
        self.assertGreaterEqual(
            tuple(int(x) for x in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split(".")),
            (17, 45),
        )

        # Page 12 regression guard: a 33-glyph Pass A5 spiky shout bubble (`is_flash_or_open_text=True`) MUST beat
        # a low-glyph `is_dark=True` hair false positive (even when non-adjacent) and drop the hair duplicate!
        cv_p12 = [
            [
                {"bubble_id": 5, "bbox_norm": [720, 410, 845, 560], "glyph_count": 5, "rect_fill": 0.72, "solidity": 0.86, "is_dark": True, "is_outlined_text": False},
                {"bubble_id": 6, "bbox_norm": [796, 65, 967, 205], "glyph_count": 33, "rect_fill": 0.92, "solidity": 0.96, "is_dark": False, "is_outlined_text": True, "is_flash_or_open_text": True},
            ]
        ]
        res_p12 = [
            (
                [
                    {"bubble_id": 5, "source_text": "“ド饅頭”と“クソ眼鏡”っ！！！", "translated_text": '"ซาลาเปาทู่" กับ "ไอ้แว่นเฮงซวย"!!!'},
                    {"bubble_id": 6, "source_text": "“ド饅頭”と“クソ眼鏡”っ！！！", "translated_text": '"ซาลาเปาทู่" กับ "ไอ้แว่นเฮงซวย"!!!'},
                ],
                "p12",
            )
        ]
        deduped = mt._dedupe_hallucinated_page_bubbles(res_p12, cv_p12, req_id="req-v45-p12")
        self.assertEqual([b["bubble_id"] for b in deduped[0][0]], [6])


class ThaiSyllableWrapAndArtifactGuardTests(unittest.TestCase):
    def test_strip_stray_post_ellipsis_artifact_fixes_prompt_bleed_and_keeps_valid_particles(self):
        # Stray non-particle glued after trailing ellipsis (when src & draft end with ellipsis) -> stripped!
        self.assertEqual(
            mt._strip_stray_post_ellipsis_artifact("…母さん やっぱりブラジャー 買って…", "...แม่คะ ช่วยซื้อยกทรงให้หน่อย...", "...แม่คะ ช่วยซื้อยกทรงให้หน่อย...รูป", "Thai"),
            "...แม่คะ ช่วยซื้อยกทรงให้หน่อย...",
        )
        # Valid trailing Thai conversational particle is preserved
        self.assertEqual(
            mt._strip_stray_post_ellipsis_artifact("買って…", "ซื้อให้หน่อย...", "ซื้อให้หน่อย...นะ", "Thai"),
            "ซื้อให้หน่อย...นะ",
        )
        # Legitimate sentences not ending in ellipsis stay untouched
        self.assertEqual(
            mt._strip_stray_post_ellipsis_artifact("写真を撮って", "ช่วยถ่ายรูป", "ช่วยถ่าย...รูป", "Thai"),
            "ช่วยถ่าย...รูป",
        )

    def test_thai_syllable_tokenizer_prevents_bad_mid_syllable_splits(self):
        import manga_cv_render as mcr
        cases = [
            ("เดี๋ยวแม่ซื้อแบบน่ารักๆ", ["เดี๋ยว", "แม่", "ซื้อ", "แบบ", "น่า", "รักๆ"]),
            ("หรือเปล่า", ["หรือ", "เปล่า"]),
            ("อย่าตกใจ", ["อย่า", "ตก", "ใจ"]),
            ("น่าตกใจ", ["น่า", "ตก", "ใจ"]),
            ("มาตกลงกัน", ["มา", "ตก", "ลง", "กัน"]),
            ("บรรยาย", ["บรร", "ยาย"]),
            ("ธรรมชาติ", ["ธรรม", "ชาติ"]),
            ("ฉันเอง", ["ฉัน", "เอง"]),
            ("ต้นไม้", ["ต้น", "ไม้"]),
            ("ถล่มลงมา", ["ถล่ม", "ลง", "มา"]),
            ("ผจญภัย", ["ผจญ", "ภัย"]),
            ("เฉลียวฉลาด", ["เฉลียว", "ฉลาด"]),
            ("สาเหตุ", ["สา", "เหตุ"]),
            ("อยู่ตรงนี้", ["อยู่", "ตรง", "นี้"]),
            ("กินขนม", ["กิน", "ขนม"]),
            ("ประวัติศาสตร์", ["ประ", "วัติ", "ศาสตร์"]),
            ("ทั้งที่ก่อนหน้านี้ยังโกรธขนาดนั้นแท้ๆ", ["ทั้ง", "ที่", "ก่อน", "หน้า", "นี้", "ยัง", "โกรธ", "ขนาด", "นั้น", "แท้ๆ"]),
        ]
        for word, expected in cases:
            self.assertEqual(mcr._tokenize_thai_syllables(word), expected, f'Mismatch for {word}')

    def test_split_thai_word_keeps_syllables_whole_until_emergency_floor(self):
        import manga_cv_render as mcr
        # Mock narrow max_width (30px) where 1 char = 10px: `ฉัน...` (6 chars = 60px) stays intact when allow_midword_split=False!
        with patch.object(mcr, "_measure_text_width", side_effect=lambda d, t, f: len(t) * 10):
            lines_strict = mcr._split_thai_word_cleanly(None, "ฉัน...", None, 30, allow_midword_split=False)
            self.assertEqual(lines_strict, ["ฉัน..."])
            lines_phrase = mcr._split_thai_word_cleanly(None, "สาเหตุ", None, 40, allow_midword_split=False)
            self.assertEqual(lines_phrase, ["สา", "เหตุ"])
            lines_rohan = mcr._split_thai_word_cleanly(None, "บรรยาย", None, 40, allow_midword_split=False)
            self.assertEqual(lines_rohan, ["บรร", "ยาย"])


if __name__ == "__main__":
    unittest.main()
