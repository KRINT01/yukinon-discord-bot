import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import _support  # noqa: F401

import chat_pipeline as cp
import ui_interactions as ui

NOT_FOUND = "ฉันหาไม่เจอว่ามีเกมชื่อ Qelvarion อยู่จริงค่ะ นายพิมพ์ชื่อถูกหรือเปล่าคะ ลองส่งลิงก์ร้านค้ามาให้ดูได้นะคะ"
NEUTRAL = "ยังไม่มีอะไรยืนยันเรื่องนี้ได้เลยค่ะ นายพิมพ์ชื่อถูกหรือเปล่าคะ ลองส่งลิงก์ร้านค้ามาให้ดูได้นะคะ ฉันจะดูให้"
EMPTY = '<untrusted_web_search_results query="Qelvarion" status="no_results">\n</untrusted_web_search_results>'
QUESTION = "เกมชื่อ Qelvarion มีคลาสอะไรบ้าง"


class NoResultButtons(unittest.TestCase):
    def test_not_found_wording_has_no_buttons(self):
        self.assertFalse(ui.should_attach_interactive_view(QUESTION, NOT_FOUND, did_search=True))

    def test_empty_search_has_no_buttons_whatever_the_wording(self):
        plan = {"needs_web_search": True, "search_confidence": 0.99}
        answer = AsyncMock(return_value=NEUTRAL)
        with patch.object(cp, "run_safe_web_search_async", AsyncMock(return_value=EMPTY)), \
                patch.object(cp, "_call_cf_gemma_hedged_with_groq", answer), \
                patch.object(cp, "call_gemini_chat_messages", answer), \
                patch.object(cp, "call_gemini_hydrogen_chat", answer):
            text, did_search = asyncio.run(cp.query_ai_chat(QUESTION, "system", decision_plan=plan))
        self.assertTrue(did_search)
        self.assertFalse(
            ui.should_attach_interactive_view(QUESTION, text, did_search=did_search, decision_plan=plan)
        )

    def test_code_reply_about_no_problem_keeps_buttons(self):
        answer = "หาไม่เจอว่ามีปัญหาตรงไหนค่ะ โค้ดดูถูกต้องแล้ว ลองส่งข้อความ error ที่ได้มาให้ดูอีกทีนะคะ จะได้ไล่ต่อให้"
        self.assertTrue(ui.should_attach_interactive_view("ช่วยดูโค้ดนี้หน่อย", answer, did_search=True))

    def test_found_search_keeps_buttons(self):
        self.assertTrue(ui.should_attach_interactive_view(QUESTION, NEUTRAL, did_search=True, decision_plan={}))


if __name__ == "__main__":
    unittest.main()
