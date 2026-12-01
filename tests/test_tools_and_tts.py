import asyncio
import unittest

import _support

import chat_pipeline
import tools
import tts_engine
import ui_interactions


def run_tool(name, args):
    return asyncio.run(tools.execute_tool_call(name, args, tools.ToolExecutionContext()))


class CalculateTool(unittest.TestCase):
    def test_rejects_letters_instead_of_silently_dropping_them(self):
        self.assertTrue(run_tool("calculate", {"expression": "1e10"}).startswith("[Tool Error"))
        self.assertTrue(run_tool("calculate", {"expression": "100 USD * 36"}).startswith("[Tool Error"))

    def test_rejects_overlong_expression_and_sets_max_power(self):
        self.assertEqual(tools.simpleeval.MAX_POWER, 1000)
        self.assertTrue(run_tool("calculate", {"expression": "1+" * 110 + "1"}).startswith("[Tool Error"))

    @unittest.skipIf(_support.is_stubbed("simpleeval"), "simpleeval is not installed")
    def test_normalizes_common_notation(self):
        self.assertEqual(run_tool("calculate", {"expression": "2x3"}), "Calculation Result: 2*3 = 6")
        self.assertEqual(run_tool("calculate", {"expression": "1,250*2"}), "Calculation Result: 1250*2 = 2500")
        self.assertEqual(run_tool("calculate", {"expression": "2^10"}), "Calculation Result: 2**10 = 1024")


class OtherTools(unittest.TestCase):
    def test_whitespace_reaction_does_not_crash(self):
        self.assertTrue(run_tool("add_reaction", {"emoji": "  "}).startswith("[Reaction skipped"))

    def test_reminder_tool_registered_for_text_and_voice(self):
        for mode in ("general", "voice"):
            names = [t["function"]["name"] for t in tools.OPENAI_TOOLS_BY_MODE[mode]]
            self.assertIn("manage_reminder", names)


class TtsText(unittest.TestCase):
    def setUp(self):
        self.n = tts_engine._normalize_thai_dates_and_times_for_tts

    def test_time_range(self):
        self.assertEqual(self.n("18.00 - 20.00 น."), "หกโมงเย็น - สองทุ่ม")

    def test_decimals_stay_numbers(self):
        self.assertEqual(self.n("รวม 2.50 ชั่วโมง"), "รวม 2.50 ชั่วโมง")
        self.assertEqual(self.n("ลดลง -1.50%"), "ลดลง -1.50%")

    def test_colon_and_dotted_times(self):
        self.assertEqual(self.n("เวลา 09:30"), "เวลา เก้าโมงเช้าครึ่ง")
        self.assertEqual(self.n("นัด 13.15 น."), "นัด บ่ายโมง 15 นาที")

    def test_clean_text_for_speech_preserves_non_owner_pronouns(self):
        out = tts_engine.clean_text_for_speech("ถ้าคุณชอบกาแฟของคุณเองก็เลือกได้เลยค่ะ")
        self.assertIn("ถ้าคุณชอบ", out)
        self.assertNotIn("ถ้านายชอบ", out)


class ChatPipelineHelpers(unittest.TestCase):
    def test_outage_reply_suppresses_buttons(self):
        for lang in ("th", "en"):
            self.assertTrue(ui_interactions.is_failure_or_refusal_reply(chat_pipeline._build_outage_reply(lang)))

    def test_target_language_inference(self):
        infer = chat_pipeline._infer_target_output_language
        self.assertEqual(infer("ช่วยสรุปหน่อย", {}), "th")
        self.assertEqual(infer("please summarize this", {}), "en")
        self.assertEqual(infer("日本語で答えて", {}), "ja")
        self.assertEqual(infer("ตอบเป็นภาษาญี่ปุ่นหน่อย", {}), "ja")
        self.assertEqual(infer("anything", {"target_language": "en"}), "en")

    def test_cf_hedge_state_stays_false_when_gemma_returns_fast(self):
        import llm_providers as lp
        from unittest.mock import patch

        async def _fast_fail(*args, **kwargs):
            return ""

        h_state = {}
        with (
            patch.object(lp, "CF_ACCOUNT_ID", "acc"),
            patch.object(lp, "CF_API_TOKEN", "tok"),
            patch.object(lp, "_CF_GEMMA_COOLDOWN_UNTIL", 0.0),
            patch.object(lp, "call_cloudflare_gemma_chat", side_effect=_fast_fail),
        ):
            res = asyncio.run(lp._call_cf_gemma_hedged_with_groq([{"role": "user", "content": "hi"}], hedge_state=h_state))
        self.assertEqual(res, "")
        self.assertFalse(h_state.get("ran_cf_fast"))


if __name__ == "__main__":
    unittest.main()
