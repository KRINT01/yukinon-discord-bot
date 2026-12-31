import unittest

import _support  # noqa: F401

import chat_pipeline as cp
import search_engine as se


class SelfQuestionWithLookup(unittest.TestCase):
    def test_lookup_keeps_search_and_tools(self):
        for q in (
            "เธอชอบเกมอะไร กับ Genshin เวอร์ชั่นใหม่ออกเมื่อไหร่",
            "do you like Genshin? who is the newest character",
        ):
            self.assertFalse(cp._is_self_question(q), q)

    def test_plain_self_question_still_self(self):
        for q in ("เธอชอบแมวไหม", "do you like cats?"):
            self.assertTrue(cp._is_self_question(q), q)


class PlaceFirstThaiWeather(unittest.TestCase):
    def test_foreign_place_is_unsupported(self):
        for q in ("พรุ่งนี้โตเกียวฝนตกไหม", "โตเกียวร้อนไหม"):
            self.assertEqual(se._find_unsupported_weather_place(q), "โตเกียว", q)

    def test_no_place_is_not_flagged(self):
        for q in ("พรุ่งนี้ฝนตกไหม", "วันนี้ร้อนไหม", "แดดแรง โซลาร์จะดีไหม"):
            self.assertEqual(se._find_unsupported_weather_place(q), "", q)


class ReplyLanguage(unittest.TestCase):
    def test_chinese_only_is_not_japanese(self):
        self.assertEqual(cp._infer_target_output_language("请问你好吗", {}), "th")

    def test_thai_requests_for_japanese_text(self):
        for q in ("บอกรักเป็นภาษาญี่ปุ่นหน่อย", "ช่วยพิมพ์เป็นภาษาญี่ปุ่น"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "ja", q)


if __name__ == "__main__":
    unittest.main()
