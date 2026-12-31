import unittest

import _support  # noqa: F401

import search_engine as se


class BangkokAreas(unittest.TestCase):
    def test_bangkok_area_is_a_listed_place(self):
        for q in ("อากาศแถวสยามเป็นไง", "ฝนตกแถวสีลมไหม", "อากาศสุขุมวิทวันนี้", "อากาศลาดพร้าวเป็นไง"):
            place = se._find_listed_weather_place(q)
            self.assertIsNotNone(place, q)
            self.assertIn("กรุงเทพ", place[2], q)


if __name__ == "__main__":
    unittest.main()
