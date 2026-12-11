import types
import unittest

import _support  # noqa: F401

import persona

OWNER = types.SimpleNamespace(id=111, display_name="Krint", name="krint")
MEMBER = types.SimpleNamespace(id=222, display_name="Mint", name="mint")


def clean(text, owner=False, name=""):
    return persona._sanitize_prose_segment(text, False, owner, name)


class ParticleRepair(unittest.TestCase):
    def test_statement_krub_becomes_kha(self):
        self.assertEqual(clean("เข้าใจแล้วครับ"), "เข้าใจแล้วค่ะ")

    def test_question_krub_becomes_kha_rising(self):
        self.assertEqual(clean("จริงเหรอครับ?"), "จริงเหรอคะ?")
        self.assertEqual(clean("ใช่ไหมครับ"), "ใช่ไหมคะ")

    def test_words_containing_particles_are_untouched(self):
        self.assertEqual(clean("ระบบบังคับ ให้ทำ"), "ระบบบังคับ ให้ทำ")
        self.assertEqual(clean("เจ้า แมวตัวนี้"), "เจ้า แมวตัวนี้")

    def test_casual_ja_becomes_kha(self):
        self.assertEqual(clean("ได้เลยจ้า"), "ได้เลยค่ะ")

    def test_okay_question_is_not_rewritten(self):
        self.assertEqual(clean("โอเคคะ?"), "โอเคคะ?")

    def test_krub_before_colon_comma_and_markdown_closers(self):
        self.assertEqual(clean("จะสรุปได้ดังนี้ครับ:"), "จะสรุปได้ดังนี้ค่ะ:")
        self.assertEqual(clean("ได้เลยนะครับ, ลองดูครับ…"), "ได้เลยนะคะ, ลองดูค่ะ…")
        self.assertEqual(clean("**เข้าใจแล้วครับ**"), "**เข้าใจแล้วค่ะ**")
        self.assertEqual(clean("**จริงเหรอครับ**?"), "**จริงเหรอคะ**?")
        self.assertEqual(clean("ใช่ไหมครับผม?"), "ใช่ไหมคะ?")
        self.assertEqual(clean("ลองดูครับนะ"), "ลองดูนะคะ")
        self.assertEqual(clean("ได้เลยจ้า:"), "ได้เลยค่ะ:")

    def test_thai_adjective_tight_is_not_corrupted(self):
        self.assertEqual(clean("ชุดนี้ค่อนข้างคับ มาก"), "ชุดนี้ค่อนข้างคับ มาก")
        self.assertEqual(clean("เสื้อตัวนี้คับ?"), "เสื้อตัวนี้คับ?")
        self.assertEqual(clean("ใช่ไหมคับ"), "ใช่ไหมคะ")
        self.assertEqual(clean("ได้เลยนะคับ"), "ได้เลยนะคะ")

    def test_inline_backticks_are_preserved_verbatim(self):
        self.assertEqual(clean("ตรวจคำว่า `ครับ` และ `อาร์ตเวิร์ก` ให้แล้วครับ:"), "ตรวจคำว่า `ครับ` และ `อาร์ตเวิร์ก` ให้แล้วค่ะ:")


class NameRules(unittest.TestCase):
    def test_owner_name_replaced_at_end_and_before_space(self):
        self.assertEqual(persona.sanitize_yukino_output("กรินทร์ ลองดูนะคะ", "", OWNER), "นาย ลองดูนะคะ")
        self.assertNotIn("กรินทร์", persona.sanitize_yukino_output("สวัสดีค่ะกรินทร์", "", OWNER))

    def test_khun_removed_before_member_name(self):
        out = persona.sanitize_yukino_output("คุณ Mint ลองดูนะคะ", "", MEMBER)
        self.assertNotIn("คุณ Mint", out)
        self.assertIn("Mint", out)


class ScriptAndFormat(unittest.TestCase):
    def test_code_fences_are_preserved_verbatim(self):
        text = "ลองแบบนี้ครับ\n```python\nprint('ครับ')\n```"
        out = persona.sanitize_yukino_output(text, "", OWNER)
        self.assertIn("print('ครับ')", out)
        self.assertTrue(out.startswith("ลองแบบนี้ค่ะ"))

    def test_glued_fence_is_split_onto_its_own_line(self):
        out = persona.normalize_markdown_code_fences("- **Fix** ```tsx\nconst a = 1;\n```")
        self.assertIn("\n```tsx\n", out)

    def test_transliteration_fix(self):
        self.assertEqual(clean("อาร์ตเวิร์กนี้สวย"), "งานวาดนี้สวย")

    def test_japanese_drift_detected_only_when_not_requested(self):
        jp = "これはとても長い日本語の文章です。" * 3
        self.assertTrue(persona.detect_unexpected_japanese_reply(jp, "ช่วยสรุปหน่อย", target_lang="th"))
        self.assertFalse(persona.detect_unexpected_japanese_reply(jp, "ตอบเป็นภาษาญี่ปุ่นหน่อย", target_lang="th"))
        self.assertFalse(persona.detect_unexpected_japanese_reply(jp, "say it in japanese", target_lang="en"))

    def test_mixed_script_corruption_detected(self):
        self.assertIn("โฮชิมachi", persona.detect_mixed_script_corruption("ตัวละคร โฮชิมachi น่ารัก"))
        self.assertEqual(persona.detect_mixed_script_corruption("เล่น hololive ทุกวัน"), [])


class InstantDatetime(unittest.TestCase):
    def test_pure_datetime_question_answered(self):
        self.assertIsNotNone(persona.try_instant_datetime_reply("ตอนนี้กี่โมง"))

    def test_datetime_with_other_topic_is_not_instant(self):
        self.assertIsNone(persona.try_instant_datetime_reply("ตอนนี้กี่โมงฝนจะตกไหม"))


class UniversalUnicodeScriptValidatorTests(unittest.TestCase):
    def test_catches_all_foreign_script_leaks_mid_word_and_standalone(self):
        # Real-world Arabic mid-word leak (`ในยاعاتนี้`), plus Cyrillic, Hangul, Devanagari, Khmer, Lao, Hebrew, Vietnamese LATIN_EXT
        cases = [
            ("สภาพความกดดันของมนุษย์เงินเดือนในยاعاتนี้ช่างน่าอนาถใจ", "", ""),
            ("ในยุค عات นี้ดูวุ่นวายมาก", "", ""),
            ("มันดูแปลกในความสвยจริงๆ", "", ""),
            ("วันนี้ไปเที่ยว Москва กันไหม", "", ""),
            ("ตัวละคร ส이เซ이 น่ารัก", "", ""),
            ("น่ารักมากเลย 정말", "", ""),
            ("ในวันหยุดนี้ नमस्ते สบายดี", "", ""),
            ("ความรู้สึกนี้ในยệนี้แปลกมาก", "", ""),
            ("เรื่องนี้มีตัวละคร កា น่ารัก", "", ""),
            ("วันนี้กินข้าว ສະບາຍດີ มาก", "", ""),
            ("ต้องรีบกลับ שלום แล้วนะ", "", ""),
            ("เรื่องนี้มันพูด才行จริงๆ", "", ""),
            ("ตัวละคร คิสาキ น่ารัก", "", ""),
            ("สะท้อนแนว slice-of-lifeผสมแฟนตาซีได้ดีค่ะ", "", ""),
        ]
        for txt, up, src in cases:
            got = persona.detect_mixed_script_corruption(txt, up, src)
            self.assertTrue(got, f"Expected corruption flag for: {txt}")

    def test_catches_ungrounded_chinese_even_on_japanese_manga_turn_without_wordlist(self):
        jp_src = "Author / Artist: KOTATSU ROOM@3日目(木)東1ウ11ab (@koyuki8612)\nEmbed Title: 『魔女とJK』"
        # Ungrounded Chinese leak `但是` is flagged even though Japanese Kanji exists in source metadata
        got_bad = persona.detect_mixed_script_corruption("แต่สุดท้าย 但是 เธอก็ยอม", "", jp_src)
        self.assertIn("但是", got_bad)
        # Verbatim Japanese artist name & corner-quoted title pass cleanly with zero false positives!
        got_ok = persona.detect_mixed_script_corruption(
            "ผลงานของ KOTATSU ROOM@3日目(木)東1ウ11ab (@koyuki8612) เรื่อง『魔女とJK』สนุกมากค่ะ",
            "",
            jp_src,
        )
        self.assertEqual(got_ok, [])

    def test_allows_math_greek_western_accents_emojis_baht_code_and_explicit_foreign_requests(self):
        clean_samples = [
            ("ราคา 500฿ หรือ ¥2,000 (€12) 😊✨❄️🐾 ค่า π ≈ 3.14 และ 10Ω ใน 5μs", "", "", False),
            ("ดื่ม café ที่ Tōkyō กับเพื่อนและเขียนโค้ด\n```python\ns = 'ในยاعاتนี้'\n```", "", "", False),
            ("안녕하세요 แปลว่าสวัสดีค่ะ", "안녕하세요 แปลว่าอะไร", "", False),
            ("คำว่าสวัสดีในภาษาอาหรับเขียนว่า مرحبا ค่ะ", "คำว่าสวัสดีในภาษาอาหรับเขียนยังไง", "", True),
            ("ฮิคิกายะ ฮาจิมัง (比企谷八幡) เป็นตัวเอกค่ะ", "เรื่อง OreGairu ใครเป็นตัวเอก", "", False),
        ]
        for txt, up, src, allow_f in clean_samples:
            got = persona.detect_mixed_script_corruption(txt, up, src, allow_foreign_output=allow_f)
            self.assertEqual(got, [], f"False positive on clean sample: {txt} -> {got}")

        # Even when allow_foreign_output=True, mid-word Thai+Arabic hybrids are STILL caught!
        self.assertTrue(
            persona.detect_mixed_script_corruption(
                "ในภาษาอาหรับคือ مرحبا แต่ในยاعاتนี้ผิดนะ",
                "คำว่าสวัสดีในภาษาอาหรับเขียนยังไง",
                "",
                allow_foreign_output=True,
            )
        )

    def test_universal_sanitizer_fallback_strips_unexpected_scripts_and_rtl_marks_preserving_symbols(self):
        out = persona.sanitize_yukino_output(
            "ในย\u200fَاعَاتนี้ ราคา 500฿ ค่า π=3.14 ❄️ และ Москва ดีค่ะ",
            "เล่าให้ฟังหน่อย",
            OWNER,
        )
        self.assertNotIn("ع", out)
        self.assertNotIn("\u200f", out)
        self.assertNotIn("Москва", out)
        self.assertIn("500฿", out)
        self.assertIn("π=3.14", out)
        self.assertIn("❄️", out)

    def test_removed_hardcoded_language_lists_and_decision_1_foreign_script_signal(self):
        import asyncio
        from unittest.mock import patch
        import decision_orchestrator as do

        for removed_name in (
            "_HANGUL_CHAR_REGEX",
            "_KOREAN_TOPIC_HINT_REGEX",
            "_SAFE_THAI_GLUED_LATIN_WORDS",
            "_CHINESE_ONLY_LEAK_REGEX",
        ):
            self.assertFalse(hasattr(persona, removed_name), f"{removed_name} should be removed")

        captured_q = []

        async def _fake_dec(shared_input, questions, timeout_sec=4.5, purpose="Route"):
            captured_q.append(questions)
            return {
                "route": {"choice": "chat", "confidence": 0.90},
                "needs_web_search": {"noul": 0.10, "confidence": 0.90},
                "search_domain": {"choice": "general_fact", "confidence": 0.80},
                "needs_tool_use": {"noul": 0.05, "confidence": 0.95},
                "complexity": {"score": 1.0, "confidence": 0.80},
                "is_prompt_injection": {"noul": 0.01},
                "is_user_correction": {"noul": 0.02, "confidence": 0.98},
                "wants_recheck_or_audit": {"noul": 0.02, "confidence": 0.98},
                "allows_foreign_script_output": {"noul": 0.93, "confidence": 0.93},
                "references_prior_conversation": {"noul": 0.10},
                "has_durable_user_fact": {"noul": 0.02},
                "has_interest_topic": {"noul": 0.02},
                "yukino_tone_cue": {"choice": "normal", "confidence": 0.90},
                "attach_buttons": {"noul": 0.10, "confidence": 0.90},
                "button_domain": {"choice": "general", "confidence": 0.85},
            }

        with patch.object(do, "call_gemini_decision_orchestrator", side_effect=_fake_dec):
            plan = asyncio.run(do.orchestrate_message_with_decision_1("คำว่าสวัสดีในภาษาอาหรับเขียนยังไง"))
        self.assertIn("allows_foreign_script_output", captured_q[0])
        self.assertTrue(plan["allows_foreign_script_output"])
        self.assertAlmostEqual(plan["foreign_script_prob"], 0.93)


    def test_single_letter_thai_latin_bpe_leak_detected_and_thai_spacing_normalized(self):
        # 1. Single lowercase Latin char glued inside/after Thai (e.g. `เสียงรบเรี้ยvขอ...`) MUST be flagged
        self.assertTrue(
            persona.detect_mixed_script_corruption("ทั้งเสียงทักเรื่องหน้าอก เสียงรบเรี้ยvขอคำแนะนำเรื่องลามก")
        )
        self.assertTrue(persona.detect_mixed_script_corruption("เสียงรบเรี้ยv"))

        # 2. Normal unspaced Thai+Uppercase/Digits/Brand words do NOT trigger LLM ScriptRepair...
        self.assertEqual(
            persona.detect_mixed_script_corruption("เกรดA, วิตามินC, ไซส์M, รุ่นX, 10เมตร, ใช้eSIMกับiPhone16Pro"),
            [],
        )

        # 3. ...and are deterministically spaced by sanitize_yukino_output() while preserving 500฿, URLs, backticks, @handles
        self.assertEqual(
            clean("เกรดA, วิตามินC, ไซส์M, รุ่นX, 10เมตร"),
            "เกรด A, วิตามิน C, ไซส์ M, รุ่น X, 10 เมตร",
        )
        self.assertEqual(
            clean("ใช้eSIMบนiOSกับiPhone16Pro ราคา500บาท หรือ 500฿ ใน 10Ω 5μs"),
            "ใช้ eSIM บน iOS กับ iPhone16Pro ราคา 500 บาท หรือ 500฿ ใน 10Ω 5μs",
        )
        self.assertEqual(
            clean("เช็ค `10เมตร` และ https://x.com/test/10เมตร กับ @ai_TSF_ui ค่ะ"),
            "เช็ค `10เมตร` และ https://x.com/test/10เมตร กับ @ai_TSF_ui ค่ะ",
        )


    def test_grounded_thai_cjk_spacing_fallback_fixes_glued_terms_without_hiding_ungrounded_cjk(self):
        import chat_pipeline as cp

        src_ctx = "Post Caption / Title Text: 魔物 魔力 魔法少女"
        glued = "สิ่งมีชีวิตที่เรียกว่า魔物 และแผ่พลังงาน魔力 รวมทั้ง `โค้ด魔物` และ https://x.com/u/1"
        fixed = cp._space_grounded_thai_cjk_boundaries(glued, source_context=src_ctx)
        self.assertIn("ที่เรียกว่า 魔物", fixed)
        self.assertIn("พลังงาน 魔力", fixed)
        # Inline backticks remain untouched verbatim
        self.assertIn("`โค้ด魔物`", fixed)
        # Grounded spaced text now passes mixed-script validation cleanly!
        self.assertEqual(
            persona.detect_mixed_script_corruption(fixed, "สรุปโพสต์นี้", source_context=src_ctx),
            [],
        )

        # Ungrounded Chinese BPE leak (`พูด才行`) is NOT silently spaced away — remains flagged!
        ungrounded = "เรื่องนี้มันพูด才行จริงๆ"
        untouched = cp._space_grounded_thai_cjk_boundaries(ungrounded, source_context=src_ctx)
        self.assertEqual(untouched, ungrounded)
        self.assertTrue(persona.detect_mixed_script_corruption(untouched, "สรุป", source_context=src_ctx))


    def test_strips_ungrounded_stray_hiragana_chuckle_and_preserves_nested_japanese_brackets(self):
        src_ctx = (
            '<untrusted_web_search_results query="Game Update เดือนนี้" as_of_date="2026-12-11">\n'
            '[1] Title: 【Game】4月8日のアプデ内容\n'
            'Snippet: 常設高難度クエスト「顕現せし偽りの覇者【敗者】」 リファインドフォーム\n'
            '</untrusted_web_search_results>'
        )
        raw_reply = (
            "...ふふ、การหยิบยกเรื่องนี้ขึ้นมาพูดเนี่ย น่าสนใจดีนะคะ "
            "มีเควสต์ 「顕現せし偽りの覇者【敗者】」 และตู้ リファインドフォーム เข้ามาค่ะ"
        )
        out = persona.sanitize_yukino_output(
            raw_reply,
            "Game Update เดือนนี้มีอะไรใหม่บ้าง",
            OWNER,
            allow_cjk_override=False,
            source_context=src_ctx,
            allow_foreign_output=False,
        )
        # 1) Ungrounded stray Hiragana chuckle `...ふふ、` is stripped cleanly
        self.assertNotIn("ふふ", out)
        self.assertNotIn("、", out)
        self.assertTrue(out.startswith("การหยิบยกเรื่องนี้"))
        # 2) Nested CJK inside 「...【敗者】」 is preserved (NEVER hollowed out to `【】`!)
        self.assertIn("「顕現せし偽りの覇者【敗者】」", out)
        # 3) Grounded Katakana term from search results stays intact
        self.assertIn("リファインドフォーム", out)

        # 4) Explicit Japanese prompt still keeps Hiragana untouched
        jp_ok = persona.sanitize_yukino_output(
            "ふふ、こんにちは แปลว่าสวัสดีค่ะ",
            "こんにちは แปลว่าอะไร",
            OWNER,
            allow_cjk_override=False,
            source_context="",
            allow_foreign_output=False,
        )
        self.assertIn("こんにちは", jp_ok)

        # 5) Standalone unquoted Chinese leak (`但是`) is still stripped cleanly!
        cn_clean = persona.sanitize_yukino_output(
            "เรื่องนี้ 但是 น่าสนใจมากค่ะ",
            "เล่าให้ฟังหน่อย",
            OWNER,
            allow_cjk_override=False,
            source_context="",
            allow_foreign_output=False,
        )
        self.assertNotIn("但是", cn_clean)


if __name__ == "__main__":
    unittest.main()
