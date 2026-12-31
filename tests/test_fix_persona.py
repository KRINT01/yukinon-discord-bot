"""Regression tests for the persona sanitizer and prompt fixes."""
import types
import unittest

import _support  # noqa: F401

import persona
import persona_rules as pr

MEMBER = types.SimpleNamespace(id=222, display_name="Mint")
PROMPTS = (
    persona.FAST_SYSTEM_PROMPT,
    persona.YUKIPEDIA_SYSTEM_PROMPT,
    persona.VOICE_SYSTEM_PROMPT,
    persona.CODE_SYSTEM_PROMPT,
)


def clean(text, prompt="x", user=MEMBER, **kwargs):
    return persona.sanitize_yukino_output(text, prompt, user, **kwargs)


class ParticleSafety(unittest.TestCase):
    def test_words_containing_particle_letters_survive(self):
        for text in ("แสงจ้า", "แสงแดดจ้า มากเลยค่ะ", "ทีมนี้ชนะสินะ", "ผู้ชนะจ้า"):
            out = clean(text)
            self.assertNotIn("ชนะคะ", out, text)
            self.assertNotIn("แสงค่ะ", out, text)
            self.assertNotIn("แดดค่ะ", out, text)

    def test_quoted_text_is_verbatim_and_prose_is_still_fixed(self):
        self.assertEqual(clean('ผู้ชายพูดว่า "สวัสดีครับ" ครับ'), 'ผู้ชายพูดว่า "สวัสดีครับ" ค่ะ')

    def test_bored_is_not_rewritten_to_annoyed(self):
        self.assertIn("เบื่ออ่ะ", clean("วันนี้เบื่ออ่ะ"))

    def test_status_marks_survive(self):
        self.assertIn("✅", clean("สถานะ ✅ ผ่าน ❌ ไม่ผ่าน"))
        self.assertIn("❌", clean("สถานะ ✅ ผ่าน ❌ ไม่ผ่าน"))


class Fences(unittest.TestCase):
    def test_literal_backticks_in_a_sentence_do_not_open_a_block(self):
        text = "Use ``` to open a code block.\nDone."
        self.assertEqual(clean(text, "how?"), text)

    def test_real_mid_line_fence_is_still_healed(self):
        self.assertIn("\n```python\n", persona.normalize_markdown_code_fences("Fix: ```python\nx = 1\n```"))

    def test_four_backtick_block_is_verbatim(self):
        text = "````md\n```py\nx = 'ครับ'\n```\n````"
        self.assertEqual(clean(text), text)


class RequestedScripts(unittest.TestCase):
    def test_requested_chinese_and_kanji_survive(self):
        self.assertIn("猫", clean("แมวภาษาจีนคือ 猫 ค่ะ", "แมวภาษาจีนเขียนยังไง"))
        self.assertIn("猫", clean("คันจิคือ 猫 ค่ะ", "คันจิของคำว่าแมว", source_context="web text"))
        self.assertIn("ありがとう", clean("พูดว่า ありがとう ค่ะ", "ขอบคุณภาษาญี่ปุ่นพูดว่ายังไง"))

    def test_unrequested_chinese_is_still_stripped(self):
        self.assertNotIn("才行", clean("ได้ค่ะ 才行", "ทำได้ไหม"))


class OwnerName(unittest.TestCase):
    def test_member_reply_hides_owner_name(self):
        out = clean("เจ้าของชื่อกรินทร์ค่ะ")
        self.assertNotIn("กรินทร์", out)
        self.assertIn("คู่หูของฉัน", out)

    def test_identifiers_are_kept(self):
        self.assertIn("krint.dev", clean("ดูที่ krint.dev ค่ะ"))
        self.assertIn("github.com/krint", clean("repo: github.com/krint ค่ะ", user=None))

    def test_preserve_flag_keeps_name(self):
        self.assertIn("กรินทร์", clean("กรินทร์พูดค่ะ", user=None, preserve_owner_name=True))

    def test_name_only_caller_is_a_member(self):
        self.assertEqual(clean("ฉันชอบค่ะ คุณ Ken", user=None, speaker_name="Ken"), "ฉันชอบค่ะ Ken")


class Speaker(unittest.TestCase):
    def test_symbol_only_name_keeps_member_rules_and_memory_rule(self):
        user = types.SimpleNamespace(id=333, display_name="✨🌸")
        ctx = persona.get_speaker_identity_context(user, include_volatile_memory=False)
        self.assertIn("SERVER MEMBER", ctx)
        self.assertIn(pr.memory_tool_rule(), ctx)
        self.assertNotIn('""', ctx)


class DateTimeAndTopics(unittest.TestCase):
    def test_other_places_go_to_the_model(self):
        for q in ("what time is it in Tokyo?", "ตอนนี้กี่โมงที่ญี่ปุ่น", "what day is it today in the story?"):
            self.assertIsNone(persona.try_instant_datetime_reply(q), q)

    def test_local_questions_still_instant(self):
        for q in ("ตอนนี้กี่โมง", "วันนี้วันที่เท่าไหร่", "what time is it in Thailand?"):
            self.assertIsNotNone(persona.try_instant_datetime_reply(q), q)

    def test_pandas_library_is_not_a_panda(self):
        self.assertIsNone(persona.PANDA_TOPIC_REGEX.search("pandas dataframe"))
        self.assertIsNotNone(persona.PANDA_TOPIC_REGEX.search("a panda"))


class Prompts(unittest.TestCase):
    def test_every_prompt_has_shared_safety_and_japanese_rules(self):
        for prompt in PROMPTS:
            for block in (pr.japanese_register_rule(), pr.tool_honesty_rule(), pr.untrusted_data_rule()):
                self.assertIn(block, prompt)

    def test_only_voice_prompt_triggers_voice_mode(self):
        # chat_pipeline detects voice mode from this word
        for prompt in (persona.FAST_SYSTEM_PROMPT, persona.YUKIPEDIA_SYSTEM_PROMPT, persona.CODE_SYSTEM_PROMPT):
            self.assertNotIn("ห้องเสียง", prompt)
        self.assertIn("ห้องเสียง", persona.VOICE_SYSTEM_PROMPT)

    def test_bare_khun_sarcasm_is_not_offered_to_code(self):
        self.assertNotIn("ประชดประชัน", pr.compact_style_rule(include_english=True))
        self.assertIn("ประชดประชัน", pr.compact_style_rule(voice=True))


if __name__ == "__main__":
    unittest.main()
