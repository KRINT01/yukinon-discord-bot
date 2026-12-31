import asyncio
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import tools
import user_memory as um


class OtSummaryRouting(unittest.TestCase):
    def test_log_command_mentioning_ot_month_is_not_a_summary(self):
        for text in (
            "จด OT 18.00-20.00 ทำรายงาน OT เดือนนี้",
            "ลง OT 2 ชั่วโมง แก้หน้า OT เดือน",
            "บันทึก เวลา โอที ถึง 20.00 สรุปโอทีเดือนก่อน",
        ):
            self.assertIsNone(um.OT_SUMMARY_REGEX.search(text), text)

    def test_month_questions_are_still_summaries(self):
        for text in ("OT เดือนนี้", "ขอดู OT เดือนนี้", "โอทีเดือน 5", "บันทึก OT เดือนนี้", "สรุป OT"):
            self.assertIsNotNone(um.OT_SUMMARY_REGEX.search(text), text)


class OtFooterDetail(unittest.TestCase):
    def test_bracket_in_detail_is_not_cut(self):
        reply = (
            "ok\n-# [OT_RECORD: uid=1 | date=05/03/2569 | slot=18.00-20.00 | hours=2.00 | "
            "detail=fix [prod] bug]"
        )

        async def fake_ot(message, text):
            return reply

        ctx = tools.ToolExecutionContext(speaker_user=object(), channel_id=1)
        with patch.object(um, "process_ot_request", fake_ot):
            asyncio.run(tools.execute_tool_call("manage_overtime", {"command": "x"}, ctx))
        self.assertEqual(ctx.ot_reply_meta, ("05/03/2569", "18.00-20.00", "fix [prod] bug"))


if __name__ == "__main__":
    unittest.main()
