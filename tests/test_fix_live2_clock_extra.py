import unittest

import _support  # noqa: F401

import persona


class ClockOnlyQuestions(unittest.TestCase):
    def test_extra_question_goes_to_the_model(self):
        for q in ("วันนี้วันอะไร พรุ่งนี้หยุดไหม", "ร้านปิดกี่โมงแล้ว"):
            self.assertIsNone(persona.try_instant_datetime_reply(q), q)

    def test_plain_clock_questions_stay_instant(self):
        for q in ("ตอนนี้กี่โมง", "ตอนนี้กี่โมงแล้วคะ", "วันนี้วันอะไร", "ยูกิโนะ วันนี้วันที่เท่าไหร่",
                  "วันนี้วันอะไร ตอนนี้กี่โมงแล้ว", "what time is it now?", "Yukino, what's the date today?",
                  "ตอนนี้กี่โมงที่ไทย"):
            self.assertIsNotNone(persona.try_instant_datetime_reply(q), q)


if __name__ == "__main__":
    unittest.main()
