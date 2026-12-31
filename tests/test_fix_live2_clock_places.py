import unittest

import _support  # noqa: F401

import persona


class ForeignClock(unittest.TestCase):
    def test_foreign_country_goes_to_the_model(self):
        for q in ("ตอนนี้กี่โมงที่สเปน", "ตอนนี้กี่โมงที่อิตาลี", "แคนาดาตอนนี้กี่โมง", "ตอนนี้กี่โมงที่บราซิล"):
            self.assertIsNone(persona.try_instant_datetime_reply(q), q)


if __name__ == "__main__":
    unittest.main()
