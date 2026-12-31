"""Regressions found by the independent check of the chat core and persona fixes."""
import unittest

import _support  # noqa: F401

import chat_pipeline as cp
import persona


def small_talk(text):
    return bool(
        cp._SELF_CHATTER_REGEX.search(text)
        and not cp._LOOKUP_TOPIC_REGEX.search(text)
        and not cp._REQUEST_OR_QUESTION.search(text)
    )


class Lookups(unittest.TestCase):
    def test_news_and_price_messages_are_not_small_talk(self):
        for q in ("ราคาทองวันนี้", "หวยงวดล่าสุด", "latest iPhone news", "ดอลลาร์วันนี้"):
            self.assertFalse(small_talk(q), q)

    def test_chatter_about_oneself_is(self):
        for q in ("วันนี้เหนื่อยจัง", "I am so tired today"):
            self.assertTrue(small_talk(q), q)


class Japanese(unittest.TestCase):
    def test_mentioning_japan_does_not_force_japanese(self):
        for q in ("พูดถึงเกมญี่ปุ่นหน่อย", "คุยเรื่องอนิเมะญี่ปุ่นกัน", "เขาเป็นคนญี่ปุ่นใช่ไหม", "เพลงนี้เป็นภาษาญี่ปุ่นไหม"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "th", q)

    def test_asking_for_japanese_still_works(self):
        for q in ("ตอบเป็นภาษาญี่ปุ่นนะ", "พูดญี่ปุ่นหน่อย", "แปลประโยคนี้เป็นญี่ปุ่นให้ที", "ขอเป็นภาษาญี่ปุ่น",
                  "ตอบคำถามนี้ด้วยภาษาญี่ปุ่น"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "ja", q)


class SelfQuestion(unittest.TestCase):
    def test_food_and_problem_words_are_not_a_search_request(self):
        for q in ("เธอชอบอาหารอะไร", "เธอเกลียดปัญหาแบบไหน"):
            self.assertTrue(cp._is_self_question(q), q)

    def test_requests_and_other_subjects_keep_tools(self):
        for q in ("เธอชอบแมวไหม หาข้อมูลแมวให้หน่อย", "เธอชอบแมวไหม เตือนฉันตอน 9 โมง",
                  "do you like the latest Genshin patch?", "do you like cats? then find me a cat cafe"):
            self.assertFalse(cp._is_self_question(q), q)


class Evidence(unittest.TestCase):
    def test_empty_search_is_not_evidence(self):
        empty = '<untrusted_web_search_results query="x" as_of_date="d" status="no_results">\nnone\n</untrusted_web_search_results>'
        real = '<untrusted_web_search_results query="x" as_of_date="d">\nfact\n</untrusted_web_search_results>'
        self.assertIsNone(cp._SEARCH_EVIDENCE_REGEX.search(empty))
        self.assertEqual(cp._SEARCH_EVIDENCE_REGEX.search(empty + real).group(1).strip(), "fact")


class Persona(unittest.TestCase):
    def test_more_places_skip_the_thai_clock(self):
        for q in ("ตอนนี้กี่โมงที่เกียวโต", "what time is it Singapore", "ไต้หวันตอนนี้กี่โมง"):
            self.assertIsNone(persona.try_instant_datetime_reply(q), q)

    def test_every_prompt_knows_the_birthday(self):
        for prompt in (persona.FAST_SYSTEM_PROMPT, persona.YUKIPEDIA_SYSTEM_PROMPT, persona.VOICE_SYSTEM_PROMPT):
            self.assertIn("3 มกราคม", prompt)


if __name__ == "__main__":
    unittest.main()
