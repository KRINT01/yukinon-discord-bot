"""Regression tests for the failures seen in the live Discord run."""
import types
import unittest
from unittest import mock

import _support  # noqa: F401

import chat_pipeline
import persona
import persona_rules as pr
import tools

MEMBER = types.SimpleNamespace(id=222, display_name="Mint")


class DeployedVoice(unittest.TestCase):
    def test_no_length_limit_and_deployed_teasing_and_stutter_lines(self):
        lock = pr.oss_persona_lock("general", is_english=False, is_member=False, strict_no_tables=False)
        for text in (persona.FAST_SYSTEM_PROMPT, lock):
            self.assertNotIn("1-3 ประโยค", text)
        self.assertIn("บ่นขี้เกียจ ให้ตอกกลับ", persona.FAST_SYSTEM_PROMPT)
        self.assertIn("ม-ไม่ได้ชอบอะไรขนาดนั้น", persona.FAST_SYSTEM_PROMPT)

    def test_stutters_are_not_stripped(self):
        text = "ก-ก็ไม่ได้ชอบค่ะ ม-ไม่ได้หมายความแบบนั้นนะคะ"
        self.assertEqual(persona.sanitize_yukino_output(text, "x", MEMBER), text)


class SelfQuestion(unittest.TestCase):
    def test_questions_about_yukino_skip_search(self):
        for q in ("ยูกิโนะชิตะ เกิดวันอะไร", "เธอชอบแมวไหม", "วันเกิดของยูกิโนะคือวันไหน", "when were you born?"):
            self.assertTrue(chat_pipeline._is_self_question(q), q)

    def test_requests_to_do_something_keep_tools(self):
        for q in ("เธอชอบแมวไหม เตือนฉันพรุ่งนี้ 9 โมงด้วย", "do you like cats? remind me at 9",
                  "เธอชอบอากาศแบบนี้ไหม", "ยูกิโนะ ชอบกาแฟ ช่วยจำไว้ด้วย", "เธอเกิดวันไหน แล้วตอนนี้กี่โมง"):
            self.assertFalse(chat_pipeline._is_self_question(q), q)

    def test_other_lookups_still_search(self):
        for q in ('เกมที่ชื่อ "Zorvath Chronicle 9" มีคลาสอะไรบ้าง', "ฟิกเกอร์ยูกิโนะชอบรุ่นไหน ราคาเท่าไหร่",
                  "เธอรู้ไหมว่า Miku เกิดวันไหน", "ข่าว OreGairu ล่าสุด"):
            self.assertFalse(chat_pipeline._is_self_question(q), q)


class UnsupportedWeather(unittest.IsolatedAsyncioTestCase):
    async def test_unsupported_place_does_not_count_as_weather(self):
        async def fake(location, channel_id=None):
            return f'<live_weather_report location="{location}" status="unsupported">x</live_weather_report>'

        ctx = tools.ToolExecutionContext(channel_id=1)
        with mock.patch.object(tools, "fetch_live_weather_context", fake):
            out = await tools.execute_tool_call("get_weather", {"location": "Tokyo"}, ctx)
        self.assertIn('status="unsupported"', out)
        self.assertFalse(ctx.did_weather)


class SearchNote(unittest.TestCase):
    def test_rule_covers_missing_results(self):
        self.assertIn("หาข้อมูลเรื่องนั้นไม่พบ", pr.search_result_rule())


if __name__ == "__main__":
    unittest.main()
