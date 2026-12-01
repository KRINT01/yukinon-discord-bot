import unittest
from datetime import datetime

import _support  # noqa: F401

import config
import user_memory as um


class ThaiCommandBoundaries(unittest.TestCase):
    """`\\b` never matches after Thai combining marks; these commands used to fail silently."""

    def test_ot_triggers(self):
        for text in ("จด OT 18.00-20.00", "จด โอที 18.00-20.00", "จดโอที 18.00-20.00", "สรุปโอที", "ลบโอที"):
            self.assertTrue(um.OT_TRIGGER_REGEX.search(text), text)
        self.assertFalse(um.OT_TRIGGER_REGEX.search("จดotherwise"))

    def test_memory_commands(self):
        for text in ("ดูความจำ", "ดูโปรไฟล์", "ดูโปรไฟล์ หน่อย", "ความจำของฉัน"):
            self.assertTrue(um.is_memory_command_text(text), text)
        self.assertFalse(um.is_memory_command_text("ลบบันทึกการประชุม"))

    def test_yesterday_with_nii(self):
        dt, rest = um._extract_custom_date_from_text("เมื่อวานนี้ 18.00-20.00", datetime(2026, 3, 10))
        self.assertEqual((dt.day, rest), (9, "18.00-20.00"))

    def test_owner_name_regex(self):
        self.assertTrue(config.OWNER_NAME_STRIP_REGEX.search("สวัสดีกรินทร์"))
        self.assertTrue(config.OWNER_NAME_STRIP_REGEX.search("กรินทร์ วันนี้"))
        self.assertFalse(config.OWNER_NAME_STRIP_REGEX.search("krinty"))


class OtTimeParsing(unittest.TestCase):
    def test_colloquial_thai_times(self):
        norm = um._normalize_colloquial_thai_times_in_ot_text
        self.assertEqual(norm("6 โมงถึงทุ่มนึง"), "18.00 ถึง 19.00")
        self.assertEqual(norm("บ่ายโมงถึงสี่โมงเย็น"), "13.00 ถึง 16.00")
        self.assertEqual(norm("หกโมงเย็นถึงสองทุ่มครึ่ง"), "18.00 ถึง 20.30")


if __name__ == "__main__":
    unittest.main()
