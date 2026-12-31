import unittest

import _support  # noqa: F401

import search_engine as se


class ForeignWeather(unittest.TestCase):
    def test_country_before_the_weather_word(self):
        for q, name in (("สเปนฝนตกไหม", "สเปน"), ("อิตาลีอากาศเป็นไง", "อิตาลี"), ("พรุ่งนี้แคนาดาฝนตกไหม", "แคนาดา"), ("สเปน ฝนตกไหม", "สเปน")):
            self.assertEqual(se._find_unsupported_weather_place(q), name, q)

    def test_thai_questions_keep_the_default_place(self):
        for q in ("พรุ่งนี้ฝนจะตกไหม", "วันนี้อากาศดีจัง"):
            self.assertEqual(se._find_unsupported_weather_place(q), "", q)

    def test_country_words_in_ordinary_chat_are_not_a_place(self):
        for q in ("วันนี้ฝนตกไหม อยากกินอเมริกาโน่", "พรุ่งนี้ฝนตกไหม มีสอบอังกฤษ", "อากาศร้อนจัง ขออเมริกาโน่สักแก้ว",
                  "วันนี้อากาศดีไหม จะพาหมาเยอรมันไปเดิน", "ฝนตกไหม จะไปกินอาหารอินเดีย",
                  "อากาศวันนี้เป็นไง จะทำสลัดรัสเซีย", "ฝนจะตกไหม ดูบอลสเปนคืนนี้", "ดูบอลสเปน ฝนจะตกไหม",
                  "ฝนตก อเมริกาโน่สักแก้วดีไหม"):
            self.assertEqual(se._find_unsupported_weather_place(q), "", q)


if __name__ == "__main__":
    unittest.main()
