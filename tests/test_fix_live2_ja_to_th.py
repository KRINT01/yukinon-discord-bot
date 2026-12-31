import unittest

import _support  # noqa: F401

import chat_pipeline as cp


class TranslateFromJapanese(unittest.TestCase):
    def test_japanese_source_wants_thai(self):
        for q in ("แปลญี่ปุ่นอันนี้ให้หน่อย 今日はいい天気ですね", "แปลญี่ปุ่นนี้หน่อย", "แปลญี่ปุ่นเป็นไทยให้หน่อย",
                  "แปลญี่ปุ่น ありがとう"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "th", q)

    def test_into_japanese_still_japanese(self):
        for q in ("แปลญี่ปุ่นให้หน่อย ฉันรักแมว", "แปลเป็นญี่ปุ่นหน่อย ขอบคุณ"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "ja", q)

    def test_thai_source_text_wants_japanese(self):
        for q in ("แปลญี่ปุ่นอันนี้ให้หน่อย ฉันรักแมว", "แปลญี่ปุ่นประโยคนี้: ฉันหิว",
                  "แปลญี่ปุ่นให้หน่อย ฉันชอบดู アニメ"):
            self.assertEqual(cp._infer_target_output_language(q, {}), "ja", q)


if __name__ == "__main__":
    unittest.main()
