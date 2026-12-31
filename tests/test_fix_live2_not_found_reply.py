"""Live-test regression: a 'no information' reply still showed the follow-up buttons."""
import unittest

import _support  # noqa: F401

import ui_interactions as ui

QUESTION = "เกมชื่อ Qelvarion มีคลาสอะไรบ้าง"
# Word for word from the live reply on 1f8c04c
LIVE_REPLY = (
    "ดูเหมือนว่าผลการค้นหาจะไม่ปรากฏข้อมูลเกี่ยวกับคลาสในเกม Qelvarion ที่นายถามมาเลยค่ะ\n\n"
    "หากไม่ใช่ชื่อเกมที่เพิ่งเปิดตัวหรือค่อนข้างเฉพาะกลุ่มจนหาข้อมูลในฐานข้อมูลทั่วไปได้ยาก "
    "ถ้ามีรายละเอียดเพิ่มเติมเกี่ยวกับตัวเกมล่ะก็ บอกให้ฉันฟังหน่อยสิคะ เผื่อจะช่วยค้นหาให้ได้มากกว่านี้"
)
ANSWER = "เกมนี้มีสามคลาสค่ะ ได้แก่ นักรบ นักเวท และนักธนู แต่ละคลาสใช้อาวุธต่างกันและเล่นคนละแบบเลยนะคะ "


def _buttons(answer):
    return ui.should_attach_interactive_view(QUESTION, answer, did_search=True, decision_plan={})


class NotFoundReplyButtons(unittest.TestCase):
    def test_live_reply_has_no_buttons(self):
        self.assertFalse(_buttons(LIVE_REPLY))

    def test_real_answers_keep_buttons(self):
        side_note = "ผลการค้นหาไม่ปรากฏข้อมูลเรื่องราคาค่ะ"
        self.assertTrue(_buttons(ANSWER))
        self.assertTrue(_buttons(ANSWER * 3 + side_note))
        self.assertTrue(_buttons(side_note + " " + ANSWER * 8))


if __name__ == "__main__":
    unittest.main()
